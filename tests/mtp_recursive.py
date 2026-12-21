"""Exercise Nano's own three-step feedback and replay each branch on the target."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from PIL import Image

from fp8_weights import scaled
from mtp_attention import NAMES, WIDTHS, reference
from mtp_input import reader
from mtp_moe import ROW, changed, verify_block
from mtp_target import GREEDY, PROPOSALS
from prefix import rms, unpack
from shared_fp8 import activation
from text_logits import output_weights
from vision_answer import run, verify
from vision_history import COLORS, audit as histories
from vision_history_rows import audit as projections
from vision_project import digest


ANCHORS = [18, 21, 22, 23]
RECORD = np.dtype([('block', ROW), ('output', '<f4', 262144)])


def check_reference(root, tokens, states, windows):
    """Feed only CPU predictions and CPU-normalized states back into the oracle."""
    read = reader(root)
    weights = output_weights(root)
    proj = scaled(read('mtp_linear.weight'), read('mtp_linear.qscale_weight')).astype(np.float64)

    def fuse(ids, hidden):
        embed = unpack(weights['tok_embeddings.weight'][ids])
        x = np.hstack([rms(embed, 1e-5) * read('mtp_norm_e.weight'),
                       rms(hidden.astype(np.float64), 1e-5) * read('mtp_norm_h.weight')])
        return (activation(x) @ proj.T).astype('<f4')

    base = fuse(tokens, states)
    history = [list(base[:p]) for p in ANCHORS]
    fused = base[ANCHORS]
    for step in range(3):
        # Rebuild all keys and values from the start of each causal history.
        current = windows[:, step]
        refs = []
        for path, row in zip(history, fused):
            path.append(row)
            result = reference(read, [(None, None, f) for f in path], len(path))
            refs.append([part[-1] for part in result])
        expected = [np.stack(rows) for rows in zip(*refs)]
        parts = np.split(current['block']['attention'], np.cumsum(WIDTHS)[:-1], axis=1)
        for name, actual, ref in zip(NAMES, parts, expected):
            np.testing.assert_allclose(actual, ref, atol=2e-4, rtol=2e-4, equal_nan=False,
                                       err_msg=f'step {step+1} {name}')
        hidden = verify_block(root, read, current['block'], expected)
        scores = np.empty_like(current['output'])
        maximum = 0.
        for start in range(0, 262144, 4096):
            block = slice(start, start + 4096)
            ref = hidden @ unpack(weights['output.weight'][block]).T
            actual = current['output'][:, block]
            assert not changed(actual, ref).any(), (step, start)
            maximum = max(maximum, np.abs(actual - ref).max())
            scores[:, block] = ref
        ids = scores.argmax(axis=1)
        np.testing.assert_array_equal(current['output'].argmax(axis=1), ids)
        print('PASS recursive step', step+1, 'values', scores.size, 'max_abs', maximum,
              'top1', ids.tolist(), flush=True)
        if step < 2:
            fused = fuse(ids, hidden.astype('<f4'))


def drafts(exe, root, clean):
    seq, ids, trace = clean
    tokens = seq[1:] + [ids[-1]]
    states = trace[:, 247*3072:248*3072]
    assert tokens[18:] == ids

    def row(p, token=None, hidden=None):
        return (struct.pack('<II', p, tokens[p] if token is None else token)
                + (states[p] if hidden is None else hidden).tobytes())

    def seed(p, steps=1):
        return row(p) + struct.pack('<I', steps)

    def native(payload, count, mode='--mtp-recursive'):
        raw = subprocess.check_output([exe, mode, root], input=payload, timeout=180)
        result = np.frombuffer(raw, RECORD)
        assert len(result) == count and np.isfinite(result['output']).all()
        return result

    for bad in (b'', row(0), seed(0, 0), seed(0, 2049), seed(0, 2048) + seed(0),
                seed(0, 3) + seed(4), seed(0, 3) + seed(0) + seed(2)):
        p = subprocess.run([exe, '--mtp-recursive', root], input=bad, capture_output=True)
        assert p.returncode == 1 and not p.stdout
    n = len(seq)
    fixed = [seed(p) for p in range(n)]
    baseline = native(b''.join(map(row, range(n))), n, '--mtp-logits')
    assert baseline['output'][18:29].argmax(axis=1).tolist() == PROPOSALS
    windows = []
    for p in ANCHORS:
        # Only the first row sees a target state. Replace *both* recursive
        # rows afterwards, even if their token IDs happened to match.
        payload = b''.join(fixed[:p] + [seed(p, 3)] + fixed[p+1:])
        records = native(payload * 2, 2 * (n+2)).reshape(2, n+2)
        assert records[0].tobytes() == records[1].tobytes()
        first = records[0]
        assert first[:p+1].tobytes() == baseline[:p+1].tobytes()
        assert first[p+3:].tobytes() == baseline[p+1:].tobytes()
        window = first[p:p+3]
        windows.append(window)
        proposed = window['output'].argmax(axis=1).tolist()
        h = window['block']['hidden'][0]
        # Keep every earlier KV entry. Change just one input to step two.
        variants = [row(p+1, proposed[0], h), row(p+1, proposed[0], states[p+1]),
                    row(p+1, proposed[0] ^ 1, h)]
        controls = native(b''.join(map(row, range(p+1))) + b''.join(variants),
                          p+4, '--mtp-logits')[-3:]
        assert controls[0].tobytes() == window[1].tobytes()
        for field in (controls['block']['attention'][:, :3072], controls['output']):
            assert changed(field[1:], field[:1]).all()
        print('PASS draft anchor', p, 'recursive', proposed, 'single', PROPOSALS[p-18:p-15],
              'step2 normal/target_hidden/other_token', controls['output'].argmax(axis=1).tolist(),
              'repaired=bitwise', n-p-1, 'reset=bitwise', flush=True)
    windows = np.stack(windows)
    check_reference(root, tokens, states, windows)
    return windows['output'].argmax(axis=2).tolist()


def target(exe, root, tmp, parts, clean, proposals):
    seq, ids, trace = clean
    runs = [(clean, 'A')]
    command = [exe, '--image-policy', str(len(ids)), root]
    for offset, depth in [('at=', '3'), ('at=8', '3'), ('at=1', '2')]:
        bad = subprocess.run([*command, offset, depth, '1000,1001,1002', *parts],
                             capture_output=True)
        assert bad.returncode == 1 and not bad.stdout

    for p, draft in zip(ANCHORS, proposals):
        index = p - 18
        start = p + 2  # target has also consumed the seed
        assert seq[start-1] == ids[index]
        keep = next((i for i, t in enumerate(draft) if t != seq[start+i]), len(draft))
        path = tmp / f'target-{p}'
        args = [*command, f'at={index}', '3', ','.join(map(str, draft))]
        process = subprocess.run([*args, *parts, 'reset', *parts], check=True, text=True,
                                 capture_output=True, env=dict(os.environ, KESTREL_STEP_TRACE=str(path)))
        assert [list(map(int, line.split())) for line in process.stdout.splitlines()] == [ids] * 2
        assert process.stderr.count(f'proposed=3 accepted={keep} ') == 2
        size = len(seq) + (3 if keep < 3 else 0)
        rows = np.memmap(path, '<f4', 'r').reshape(2, size, trace.shape[1])
        assert np.isfinite(rows).all()
        np.testing.assert_array_equal(rows[0].view('<u4'), rows[1].view('<u4'))
        branch = rows[0, :start+3]
        np.testing.assert_array_equal(branch[:start+keep].view('<u4'), trace[:start+keep].view('<u4'))
        if keep < 3:
            assert changed(branch[start+keep:start+keep+1, -262144:],
                           trace[start+keep:start+keep+1, -262144:]).all()
            best = int(branch[-1, -262144:].argmax())
            runs.append(((seq[:start] + draft, [best], branch), 'A'))
        committed = rows[0, size-len(seq)+start:]
        np.testing.assert_array_equal(committed.view('<u4'), trace[start:].view('<u4'))
        print('PASS target anchor', p, 'accepted', keep, 'discarded', 3-keep,
              'committed=bitwise', len(seq), 'reset=bitwise', flush=True)
    return runs


def audit(exe, pixels, root, tmp):
    path = tmp / 'image.png'
    Image.new('RGB', (28, 28), COLORS['A']).save(path)
    parts = ['text:aab', 'png:' + str(path)]
    prompt = histories(root)['A', None][:19]
    clean = run(exe, root, tmp / 'clean', parts, prompt, len(GREEDY))
    assert clean[1] == GREEDY
    assert digest(clean[2]) == '866b775f64b72dc1a213c6b349e23e5c638b26c31da8e8c6c8e2a9f2e3371008'
    proposals = drafts(exe, root, clean)
    runs = target(exe, root, tmp, parts, clean, proposals)
    verify(root, projections(pixels, root), runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix')
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        audit(args.prefix, args.pixels, args.checkpoint, Path(tmp))
