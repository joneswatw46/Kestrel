"""Exercise Nano's own three-step feedback and replay each branch on the target."""
import argparse
from itertools import permutations
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from PIL import Image

from fp8_weights import scaled
from mtp_attention import NAMES, WIDTHS, reference
from mtp_input import PINS, audit as inputs, reader
from mtp_moe import ROW, changed, verify_block
from mtp_target import GREEDY, PROPOSALS
from prefix import rms, unpack
from recursive_paths import (IMAGE_RESETS, capture_policy, check_interrupted, check_reset_pair,
                             check_switched)
from shared_fp8 import activation
from text_logits import output_weights
from vision_answer import run, verify
from vision_history import COLORS, audit as histories
from vision_history_rows import audit as projections
from vision_project import digest


ANCHORS = [18, 21, 22, 23]
RECORD = np.dtype([('block', ROW), ('output', '<f4', 262144)])


def check_reference(root, tokens, states, windows, anchors=ANCHORS):
    """Feed only CPU predictions and CPU-normalized states back into the oracle."""
    from mtp_eos import check_draft_scores

    if windows['output'].shape != (len(anchors), 3, 262144):
        raise AssertionError(('recursive score layout', windows['output'].shape, anchors))
    read = reader(root)
    weights = output_weights(root)
    proj = scaled(read('mtp_linear.weight'), read('mtp_linear.qscale_weight')).astype(np.float64)

    def fuse(ids, hidden):
        embed = unpack(weights['tok_embeddings.weight'][ids])
        x = np.hstack([rms(embed, 1e-5) * read('mtp_norm_e.weight'),
                       rms(hidden.astype(np.float64), 1e-5) * read('mtp_norm_h.weight')])
        return (activation(x) @ proj.T).astype('<f4')

    base = fuse(tokens, states)
    history = [list(base[:p]) for p in anchors]
    fused = base[anchors]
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
        # A later anchor's first tile must not mask an earlier anchor's
        # last token or a top-1 change within the score tolerance.
        def score_tile(block):
            return hidden @ unpack(weights['output.weight'][block]).T

        try:
            ids, maximum = check_draft_scores(current['output'], score_tile)
        except AssertionError as error:
            raise AssertionError(('recursive step', step + 1, 'anchors', anchors, *error.args)) from error
        print('PASS recursive step', step+1, 'values', current['output'].size, 'max_abs', maximum,
              'top1', ids.tolist(), flush=True)
        if step < 2:
            fused = fuse(ids, hidden.astype('<f4'))


def recursive_rows(exe, root, payload, count, mode='--mtp-recursive'):
    from mtp_eos import check_draft_values

    raw = subprocess.check_output([exe, mode, root], input=payload, timeout=180)
    result = np.frombuffer(raw, RECORD)
    assert len(result) == count
    # A reset can reproduce an invalid route bit for bit. Check every
    # intermediate row, including discarded proposals outside the oracle windows.
    check_draft_values(result, mode, 0)
    return result


def paired_drafts(exe, root, images, fresh):
    """Interleave two draft caches in one process, then cancel just one."""
    def op(n):
        return struct.pack('<I', n)

    def seed(lane, tag, pos, depth=1):
        token, h, _ = images[tag][pos]
        return op(lane) + op(pos) + op(token) + h.tobytes() + op(depth)

    first = seed(0, 'A', 0)
    invalid = [op(4), op(0)[:2], first[:-1], op(2), first + op(3),
               first + op(2) + op(2), first + seed(1, 'B', 1),
               first + op(2) + seed(0, 'A', 1), seed(1, 'B', 0, 0),
               first + seed(1, 'B', 0, 2048)]
    for payload in invalid:
        bad = subprocess.run([exe, '--mtp-pair', root], input=payload, capture_output=True,
                             timeout=30)
        assert bad.returncode == 1 and not bad.stdout
    print('PASS invalid paired draft streams', len(invalid), flush=True)

    for cancelled in (0, 1):
        other = 1 - cancelled
        commands, expected = [], []

        def append(lane, tag, pos, depth=1):
            commands.append(seed(lane, tag, pos, depth))
            # Single-step history is identical up to and including seed 20.
            ref = fresh[pos if depth > 1 else 20, tag]
            expected.extend(ref[pos:pos+depth])

        for i in range(18):
            append(0, 'A', i)
            append(1, 'B', i)
        append(0, 'A', 18, 3)
        append(1, 'B', 18, 3)
        commands.append(op(2 + cancelled))
        # Reuse the cancelled lane with a different image. The survivor
        # rewrites the speculative suffix with the correct target history.
        tag = 'AB'[other]
        for i in range(20):
            append(cancelled, tag, i)
            if i == 14:
                append(other, tag, 19)
        append(other, tag, 20, 3)
        append(cancelled, tag, 20, 3)
        rows = recursive_rows(exe, root, b''.join(commands), len(expected), '--mtp-pair')
        for i, ref in enumerate(expected):
            assert rows[i].tobytes() == ref.tobytes(), (cancelled, i)
        print('PASS paired draft cancelled', cancelled, 'survivor', other,
              'rewind=19 reused=0 bitwise', len(rows), flush=True)


def swap_images(exe, fp8, root, tmp):
    """Keep the same IDs, change only the image, and replay both suffixes."""
    _, samples = inputs(exe, fp8, root, tmp, with_history=True)
    assert len(samples) == 46
    images = {'A': samples[:23], 'B': samples[23:]}
    assert [s[0] for s in images['A']] == [s[0] for s in images['B']]
    anchors = [17, 18, 19, 20]

    def branch(tag, p, start=0):
        return b''.join(struct.pack('<II', i, token) + h.tobytes()
                        + struct.pack('<I', 3 if i == p else 1)
                        for i, (token, h, _) in enumerate(images[tag][start:p+1], start))

    first = next(i for i, (a, b) in enumerate(zip(*images.values()))
                 if a[1].tobytes() != b[1].tobytes())
    assert first == 14
    stale = first + 1
    windows = {tag: [] for tag in images}
    single = {}
    for p in anchors:
        n = p + 3
        fresh = {tag: recursive_rows(exe, root, branch(tag, p), n) for tag in images}
        if p in (18, 20):
            for tag in images:
                single[p, tag] = fresh[tag]
        for old, new in [('A', 'B'), ('B', 'A')]:
            payload = (branch(old, p) + branch(new, p, stale)
                       + branch(new, p, first) + branch(old, p))
            rows = recursive_rows(exe, root, payload, 4*n - stale - first)
            assert rows[:n].tobytes() == rows[-n:].tobytes() == fresh[old].tobytes()
            wrong = rows[n:2*n-stale]
            repaired = rows[2*n-stale:-n]
            clean = fresh[new]
            assert repaired.tobytes() == clean[first:].tobytes()
            # Same fusion and Q/K/V before recursive feedback. A stale KV
            # row can change scores without changing the winning token.
            local = sum(WIDTHS[:4])
            assert (wrong['block']['attention'][:p+1-stale, :local].tobytes()
                    == clean['block']['attention'][stale:p+1, :local].tobytes())
            bad, good = wrong['output'][-3:], clean['output'][-3:]
            assert changed(wrong['output'][:1], clean['output'][stale:stale+1]).all()
            assert changed(bad, good).all()
            print('PASS swap', old, new, 'seed', p, 'stale top1 same',
                  (bad.argmax(1) == good.argmax(1)).sum(), 'max_abs', np.max(abs(bad-good)),
                  'repaired', len(repaired), 'reset', n, flush=True)
            windows[new].append(clean[-3:].copy())
    for tag, group in images.items():
        print('independent image', tag, 'anchors', anchors, flush=True)
        check_reference(root, [s[0] for s in group], np.stack([s[1] for s in group]),
                        np.stack(windows[tag]), anchors)
    paired_drafts(exe, root, images, single)
    live_image_reset(exe, root, tmp, windows, anchors, first)


def live_image_reset(exe, root, tmp, windows, anchors, first):
    """Reuse the pinned ordinary targets and independently checked MTP windows."""
    ids = GREEDY[:5]
    parts, traces = {}, {}
    for tag in ('A', 'B'):
        # inputs() saved two ordinary passes, including reset, for each PNG.
        parts[tag] = ['text:aab', 'png:' + str(tmp / (tag + '.png'))]
        rows = np.memmap(tmp / tag, '<f4', 'r').reshape(2, 23, 248*3072+262144)[0]
        assert digest(rows) == PINS[tag]
        assert rows[18:, -262144:].argmax(1).tolist() == ids
        traces[tag] = rows
    assert next(i for i, (a, b) in enumerate(zip(traces['A'], traces['B']))
                if a.tobytes() != b.tobytes()) == first == 14

    def reference(tag, offset, depth):
        scores = windows[tag][anchors.index(18 + offset)]['output'][:depth]
        assert scores.argmax(1).tolist() == ids[offset+1:offset+1+depth]
        return offset, depth, 20 + offset, traces[tag], scores

    command = [exe, '--image-policy', str(len(ids)), root]
    for old, new in [('A', 'B'), ('B', 'A')]:
        for a, b, depth in IMAGE_RESETS:
            left, right = reference(old, a, depth), reference(new, b, depth)
            stale = reference(old, b, depth)[-1]
            assert all(x.tobytes() != y.tobytes() for x, y in zip(stale, right[-1]))
            switched_run(command, parts[old], parts[new], tmp, ids, left, right,
                         depth=depth, cancel=a != b)
            print('PASS live image reset', old, new, 'anchors', a, b, 'depth', depth,
                  'first', first, 'target and draft bitwise', flush=True)


def consecutive(native, seed, fixed, tokens, baseline, windows):
    """Exercise two draft rounds against an independently verified target history."""
    first = 18
    for depth, pos in [(2, 21), (3, 22), (3, 23)]:
        # At 18 every proposal matches. The target also commits a bonus.
        # The last case adds one ordinary step before requesting drafts again.
        one = windows[first][:depth]
        assert one['output'].argmax(axis=1).tolist() == tokens[first+1:first+1+depth]
        ordinary = pos - (first + depth + 1)
        assert ordinary in (0, 1)
        two = windows[pos]
        proposed = two['output'].argmax(axis=1).tolist()
        keep = next(i for i, token in enumerate(proposed) if token != tokens[pos+1+i])
        resume = pos + keep + 1
        assert resume == 24
        start = fixed[:first] + [seed(first, depth)]

        # Negative control: keep the draft hidden states for matching IDs.
        # Fill all missing positions with correct target inputs before round two.
        end = first + depth
        stale = native(b''.join(start + fixed[end:pos] + [seed(pos, 3)]), pos+3)
        assert stale[first:end].tobytes() == one.tobytes()
        wrong, ref = stale['output'][-3:], two['output']
        assert changed(wrong[:1], ref[:1]).all()

        # Only the seed used the target hidden state. Rewrite even matching
        # successors. After the second round overwrite through the correction.
        stream = start + fixed[first+1:pos] + [seed(pos, 3)] + fixed[pos+1:resume+1]
        expected = np.concatenate([baseline[:first], one, baseline[first+1:pos],
                                   two, baseline[pos+1:resume+1]])
        rows = native(b''.join(stream) * 2, 2*len(expected)).reshape(2, -1)
        for replay in rows:
            assert replay.tobytes() == expected.tobytes()
        print('PASS consecutive depth', depth, 'ordinary', ordinary, 'next', pos,
              'accepted', keep, 'resume', resume, 'bitwise', len(expected),
              'stale_top1_equal', int((wrong.argmax(1) == ref.argmax(1)).sum()),
              'stale_first_max_abs', np.abs(wrong[0] - ref[0]).max(), flush=True)


def drafts(exe, root, clean, *, return_scores=False):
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
        return recursive_rows(exe, root, payload, count, mode)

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
    consecutive(native, seed, fixed, tokens, baseline, dict(zip(ANCHORS, windows)))
    if return_scores:
        return windows['output']
    return windows['output'].argmax(axis=2).tolist()


def interrupted(args, parts, path, ids, start, keep, reference, *, anchor, scores):
    """Compare every aborted write to the independently checked normal trace."""
    writes = 3 + (keep if keep < 3 else 0) + 1
    env = dict(os.environ, KESTREL_STEP_TRACE=str(path), KESTREL_INTERRUPT_TRIALS='indexed')
    env.pop('KESTREL_DRAFT_TRACE', None)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        score_path = Path(directory) / 'scores'
        if scores is not None:
            env['KESTREL_DRAFT_TRACE'] = str(score_path)
        result = capture_policy([*args, *parts, 'reset', *parts], env)
        if scores is not None:
            from mtp_eos import check_live_retry_scores
            with score_path.open('rb') as src:
                check_live_retry_scores(src, scores, 3, writes)
    assert result.stdout == (' '.join(map(str, ids)) + '\n') * 2
    # The last ID is returned unconsumed. This branch writes the prefix
    # through the seed, then the accepted proposals and one ordinary ID.
    trailing = len(ids) - 1 - (anchor + 1) - (keep + 1)
    check_interrupted(result.stderr, anchor, 3, keep, writes, live=scores is not None, trailing=trailing)
    expected = reference.view('<u4')
    size = len(expected) + 3 + sum(range(1, writes+1))
    rows = np.memmap(path, '<u4', 'r').reshape(2, size, expected.shape[1])
    for replay in rows:
        np.testing.assert_array_equal(replay[:start], expected[:start])
        offset = start
        for n in [3, *range(1, writes+1)]:
            np.testing.assert_array_equal(replay[offset:offset+n], expected[start:start+n])
            offset += n
        np.testing.assert_array_equal(replay[offset:], expected[start:])
    print('PASS interruption accepted', keep, 'discard=1 writes', writes,
          'rows', size, 'retry=bitwise reset=bitwise', flush=True)


def switched(command, parts, tmp, ids, references):
    """Reset before the interrupted request can finish, then change its seed."""
    for first, second in permutations(references, 2):
        offsets = switched_run(command, parts, parts, tmp, ids, first, second)
        print('PASS interrupted switch', offsets, 'target and draft bitwise', flush=True)


def switched_run(command, left, right, tmp, ids, first, second, *, depth=3, cancel=True,
                 proposals=None):
    from mtp_eos import check_live_switch_reference

    count = int(command[2])
    for request, reference in enumerate((first, second)):
        check_live_switch_reference(ids, count, depth, reference,
                                    None if proposals is None else proposals[request])
    offsets = f'at={first[0]},{second[0]}' if cancel else f'at={first[0]}'
    with tempfile.TemporaryDirectory(dir=tmp) as directory:
        target = Path(directory) / 'target'
        draft = Path(directory) / 'draft'
        env = dict(os.environ, KESTREL_INTERRUPT_TRIALS='indexed',
                   KESTREL_STEP_TRACE=str(target), KESTREL_DRAFT_TRACE=str(draft))
        result = capture_policy([*command, offsets, str(depth), 'live', *left, 'reset', *right], env)
        with target.open('rb') as rows, draft.open('rb') as scores:
            check_switched(result, ids, rows, scores, first, second, count=count,
                           depth=depth, cancel=cancel, proposals=proposals)
    return offsets


def target(exe, root, tmp, parts, clean, proposals, *, live_scores=None):
    from mtp_eos import check_live_reset_scores

    seq, ids, trace = clean
    runs = [(clean, 'A')]
    references = []
    command = [exe, '--image-policy', str(len(ids)), root]
    for offset, depth in [('at=', '3'), ('at=8', '3'), ('at=1', '2')]:
        bad = subprocess.run([*command, offset, depth, '1000,1001,1002', *parts],
                             capture_output=True)
        assert bad.returncode == 1 and not bad.stdout

    assert len(ANCHORS) == len(proposals)
    for j, (p, draft) in enumerate(zip(ANCHORS, proposals)):
        index = p - 18
        start = p + 2  # target has also consumed the seed
        assert seq[start-1] == ids[index]
        keep = next((i for i, t in enumerate(draft) if t != seq[start+i]), len(draft))
        path = tmp / f'target-{p}'
        args = [*command, f'at={index}', '3', ','.join(map(str, draft))]
        env = dict(os.environ, KESTREL_STEP_TRACE=str(path))
        if live_scores is not None:
            args[-1] = 'live'
            env['KESTREL_DRAFT_TRACE'] = str(tmp / f'draft-{p}')
        process = capture_policy([*args, *parts, 'reset', *parts], env)
        if live_scores is not None and p == 18:
            # A skipped dense activation in the second row can still accept
            # both proposals. Locate the first differing stage before argmax.
            first = np.memmap(path, '<u4', 'r', shape=(start+3, trace.shape[1]))
            for i in range(start, start+3):
                diff = np.flatnonzero(first[i] != trace[i].view('<u4'))
                assert not len(diff), ('batch row', i, 'first differing float', int(diff[0]))
        check_reset_pair(process, ids, index, 3, keep, live_scores is not None)
        if live_scores is not None:
            check_live_reset_scores(Path(env['KESTREL_DRAFT_TRACE']).read_bytes(), live_scores[j], 3)
            print('PASS live draft', p, 'bitwise scores', live_scores[j].size,
                  'reset=bitwise', digest(live_scores[j]), flush=True)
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
        if live_scores is not None:
            # The first prediction belongs to the seed, the final one to the
            # last proposed row. Even a discarded suffix must be causal.
            predicted = branch[start-1:, -262144:].argmax(1).tolist()
            assert len(predicted) == 4 and predicted[:keep+1] == ids[index+1:index+keep+2]
            print('PASS batch anchor', p, 'K+1', predicted, 'rows', digest(branch), flush=True)
            if p in (18, 22):
                # Shorten the same branch, retaining exactly the same prefix.
                short = tmp / f'short-{p}'
                cmd = [*command, f'at={index}', '2', 'live', *parts, 'reset', *parts]
                short_scores = tmp / f'short-draft-{p}'
                retry = capture_policy(cmd, dict(os.environ, KESTREL_STEP_TRACE=str(short),
                                                 KESTREL_DRAFT_TRACE=str(short_scores)))
                hits = min(keep, 2)
                check_reset_pair(retry, ids, index, 2, hits, True)
                check_live_reset_scores(short_scores.read_bytes(), live_scores[j, :2], 2)
                expected = trace if hits == 2 else np.vstack([branch[:start+2], trace[start:]])
                actual = np.memmap(short, '<u4', 'r').reshape(2, *expected.shape)
                for request in actual:
                    np.testing.assert_array_equal(request, expected.view('<u4'))
                print('PASS short batch', p, 'accepted', hits, 'rows', len(expected),
                      'reset=bitwise', digest(expected), flush=True)
        print('PASS target anchor', p, 'accepted', keep, 'discarded', 3-keep,
              'committed=bitwise', len(seq), 'reset=bitwise', flush=True)
        interrupted(args, parts, tmp / f'interrupted-{p}', ids, start, keep, rows[0],
                    anchor=index, scores=None if live_scores is None else live_scores[j])
        if live_scores is not None:
            references.append((index, keep, start, rows[0], live_scores[j]))
    if live_scores is not None:
        assert [r[1] for r in references] == [3, 2, 1, 0]
        switched(command, parts, tmp, ids, references)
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
    from mtp_eos import clear_replay_traces

    parser = argparse.ArgumentParser()
    parser.add_argument('prefix')
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--swap-fp8', help='also test adjacent image seeds using kestrel-fp8')
    args = parser.parse_args()
    clear_replay_traces()
    with tempfile.TemporaryDirectory() as tmp:
        if args.swap_fp8:
            swap_images(args.prefix, args.swap_fp8, args.checkpoint, Path(tmp))
        audit(args.prefix, args.pixels, args.checkpoint, Path(tmp))
