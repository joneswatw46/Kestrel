"""Conditional BF16 projection sensitivity, not an official execution oracle.

Only projection output storage changes. FP64 arithmetic, reader, convolution
and recurrent state are retained, so this does not emulate a complete backend.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from mixer_storage import step
from prefix import tensors, unpack, sigmoid, rms, mixer


def bf16(value):
    # Finite FP32 to BF16 round-to-nearest, ties-to-even, then widen to FP64.
    value = np.asarray(value, dtype='<f4')
    assert np.isfinite(value).all()
    bits = value.view('<u4')
    rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view('<f4').astype(np.float64)


def audit(exe, checkpoint):
    # Independent implementation check includes all finite BF16 midpoints,
    # their adjacent FP32 values, both signs, and deterministic random values.
    upper = np.arange(0x7f7f, dtype='<u4') << 16
    middle = upper + np.uint32(0x8000)
    positive = np.concatenate([middle-1, middle, middle+1])
    bits = np.concatenate([positive, positive | np.uint32(0x80000000),
                           np.array([0, 0x80000000], dtype='<u4')])
    values = bits.view('<f4')
    random = np.random.default_rng(37).standard_normal(10000).astype('<f4')
    values = np.concatenate([values, random])
    # Independent nearest-neighbour lookup in the complete finite positive
    # BF16 grid. Distances use FP64; exact midpoint ties choose the even index.
    grid = (np.arange(0x7f80, dtype='<u4') << 16).view('<f4').astype(np.float64)
    magnitude = np.abs(values.astype(np.float64))
    high = np.clip(np.searchsorted(grid, magnitude), 1, len(grid)-1)
    low = high-1
    dl, dh = magnitude-grid[low], grid[high]-magnitude
    index = np.where((dl < dh) | ((dl == dh) & ((low & 1) == 0)), low, high)
    expected = np.copysign(grid[index], values).astype('<f4')
    assert bf16(values).astype('<f4').tobytes() == expected.tobytes()
    print(f'PASS BF16 independent nearest-grid values={len(values)}', flush=True)

    seqs = [[1, 42, 42, 1001, 262143, 0, 17], [0, 42], [137, 8191, 65537]]
    args = []
    for seq in seqs + seqs[:1]:
        if args:
            args.append('reset')
        args.extend(map(str, seq))
    env = {k: v for k, v in os.environ.items() if k not in
           ('KESTREL_MIXER_TRACE', 'KESTREL_CONV_TRACE')}
    raw = subprocess.check_output([exe, '--attention12', checkpoint, *args], env=env)
    trace = np.frombuffer(raw, '<f4').reshape(19, 15, 3, 3072)
    assert trace[:7].tobytes() == trace[-7:].tobytes(), 'device reset'
    w = tensors(Path(checkpoint))
    p = 'layers.0.attention'
    block = {k[len(p)+1:]: v for k, v in w.items() if k.startswith(p + '.')}
    read = sigmoid(w[p + '_connection.reader.read_logit'])
    retain = 1 - .1 * sigmoid(-w[p + '_connection.writer.discount.retention_logit'])
    write = 2 * sigmoid(w[p + '_connection.writer.write_logit'])
    variants = [(), ('q', 'k', 'v'), ('o_gate',), ('_decay', '_beta'),
                ('q', 'k', 'v', 'o_gate', '_decay', '_beta')]
    results = [[] for _ in variants]
    position = 0
    for seq in seqs + seqs[:1]:
        caches = [{} for _ in variants]
        baseline_cache = {}
        for token in seq:
            residual = np.tile(unpack(w['tok_embeddings.weight'][token]), (3, 1))
            x = rms(read @ residual) * w[p + '_norm.weight']
            baseline = mixer(block, x, baseline_cache)
            for i, variant in enumerate(variants):
                y = step(block, x, caches[i], (),
                         lambda name, value: bf16(value) if name in variant else value)
                if not variant:
                    assert y.tobytes() == baseline.tobytes(), 'FP64 baseline'
                expected = retain[:, None] * residual + write[:, None] * y
                actual = trace[position, 1]
                assert np.isfinite(expected).all() and np.isfinite(actual).all()
                results[i].append(expected)
                if not variant:
                    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)
                if position < 12:
                    print('PROJECTION_DTYPE ' + json.dumps(dict(
                        position=position, variant='+'.join(variant) or 'fp64',
                        outside_original_tolerance=int(np.count_nonzero(
                            np.abs(actual-expected) > 2e-4 + 2e-4*np.abs(expected))),
                        max_abs=float(np.max(np.abs(expected-actual))))), flush=True)
            position += 1
    for variant, rows in zip(variants, results):
        assert np.asarray(rows[:7]).tobytes() == np.asarray(rows[-7:]).tobytes(), variant
    assert all(np.asarray(rows).tobytes() != np.asarray(results[0]).tobytes()
               for rows in results[1:]), 'intervention has no effect'
    print('PASS sensitivity variants=5 positions=12 baseline=exact reset=exact '
          'official_backend=not_emulated acceptance=not_proven', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint')
    args = parser.parse_args()
    audit(args.exe, args.checkpoint)
