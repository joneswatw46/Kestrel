"""Compare the short draft operator to a dense causal reference on pinned target rows."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from fp8_weights import scaled
from mtp_input import audit as fusion
from prefix import rms
from shared_fp8 import activation
from vision_project import digest


WIDTHS = (3072, 4096, 256, 256, 4096, 3072)
NAMES = ('fusion', 'q', 'k', 'v', 'context', 'wo')


def attend(q, k, v):
    # Recompute every prefix as a masked matrix. No incremental cache or cursor.
    scores = q.astype(np.float64).reshape(-1, 16, 256) @ k.astype(np.float64).T / 16
    future = np.triu(np.ones((len(q), len(q)), dtype=bool), 1)
    scores = np.where(future[:, None, :], -np.inf, scores)
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return ((p / p.sum(axis=-1, keepdims=True)) @ v).reshape(len(q), -1).astype('<f4')


def reference(read, samples):
    prefix = 'mtp_layers.0.attention'
    norm = read(prefix + '_norm.weight')
    fused = np.stack([f for _, _, f in samples])
    x = activation(rms(fused.astype(np.float64), 1e-5) * norm)

    def matrix(part, scale=None):
        raw = read(prefix + '.w' + part + '.weight')
        s = read(prefix + '.w' + (scale or part) + '.qscale_weight')
        return scaled(raw, s).astype(np.float64)

    q, k, v = [(x @ matrix(name).T).astype('<f4') for name in 'qkv']
    wrong = [(x @ matrix(a, b).T).astype('<f4') for a, b in ('kv', 'vk')]

    def changed(left, right):
        assert np.isfinite(right).all()
        return int(np.any(~np.isclose(left, right, atol=2e-4, rtol=2e-4), axis=1).sum())

    # Compare K only. Swap its weight, scale, or the whole projection in turn.
    swaps = [changed(k, other) for other in (wrong[1], wrong[0], v)]
    assert min(swaps) > 0, swaps
    context = np.vstack([attend(q[s], k[s], v[s]) for s in (slice(5), slice(5, 10))])
    lost = changed(context, np.tile(v, (1, 16)))
    assert lost == 8, lost  # Both first rows are insensitive to history loss.
    stale = []
    for i in range(10):
        start = 5 if i >= 5 else 0
        other = 5 - start
        indices = [*range(other, other + i - start), i]
        stale.append(attend(q[indices], k[indices], v[indices])[-1])
    cross = changed(context, np.stack(stale))
    assert cross == 8, cross
    out = (activation(context) @ matrix('o').T).astype('<f4')
    print('controls K weight/scale/both', swaps, 'lost', lost, 'cross', cross, flush=True)
    return fused, q, k, v, context, out


def audit(exe, binary, root, tmp):
    read, samples = fusion(exe, binary, root, tmp)
    assert len(samples) == 10
    expected = reference(read, samples)
    cmd = [exe, '--mtp-attention', root]

    def row(pos, index):
        token, hidden, _ = samples[index]
        return struct.pack('<II', pos, token) + hidden.tobytes()

    def run(records):
        payload = b''.join(row(*r) for r in records)
        data = subprocess.check_output(cmd, input=payload, timeout=120)
        values = np.frombuffer(data, '<f4').reshape(len(records), sum(WIDTHS))
        assert np.isfinite(values).all()
        return values

    first = row(0, 0)
    bad = [b'', first[:-1], first + b'!', row(1, 0), first + row(2, 1),
           first + row(1, 1) + first + row(2, 2), first * 2049,
           first[:4] + struct.pack('<I', 262144) + first[8:],
           first[:-4] + struct.pack('<f', np.nan)]
    for payload in bad:
        result = subprocess.run(cmd, input=payload, capture_output=True, timeout=30)
        assert result.returncode == 1 and not result.stdout

    a, b = [[(i, i + base) for i in range(5)] for base in (0, 5)]
    baseline = np.vstack([run(a), run(b)])
    columns = np.split(baseline, np.cumsum(WIDTHS)[:-1], axis=1)
    for name, actual, ref in zip(NAMES, columns, expected):
        assert np.isfinite(ref).all()
        diff = np.abs(actual.astype(np.float64) - ref)
        relative = np.divide(diff, np.abs(ref), out=np.zeros_like(diff), where=ref != 0)
        print(name, 'max_abs', diff.max(), 'max_rel_nonzero', relative.max(), flush=True)
        np.testing.assert_allclose(actual, ref, atol=2e-4, rtol=2e-4)
    assert digest(columns[0]) == '895dd3a2d9cd0a33c4b91759e6dfa046064c67ec7b207059d3cc8260433729f6'

    # Overwrite a different suffix before rewinding. Recomputing identical
    # values over stale KV would not exercise cursor invalidation.
    records, indices = [], []
    for keep, other in ((a, b), (b, a)):
        for cut in range(5):
            records.extend(keep[:cut] + other[cut:] + keep[cut:])
            indices.extend(range(len(records) - (5 - cut), len(records)))
    replay = run(records)
    wanted = np.vstack([baseline[start+cut:start+5] for start in (0, 5) for cut in range(5)])
    np.testing.assert_array_equal(replay[indices].view('<u4'), wanted.view('<u4'))
    print('PASS draft attention rows', len(samples), 'values', baseline.size, 'invalid', len(bad),
          'rewound=bitwise', len(indices), 'no_draft_generation', digest(baseline))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix')
    parser.add_argument('fp8')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        audit(args.prefix, args.fp8, args.checkpoint, Path(tmp))
