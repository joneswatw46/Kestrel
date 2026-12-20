"""Independent first-mixer storage interventions; never an acceptance oracle.

All arithmetic remains FP64 except the named FP32 storage interventions.
This isolates storage from native reduction order and nonlinear intrinsics.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from prefix import tensors, unpack, sigmoid, rms, unit, mixer


def step(w, x, cache, boundaries, projection_store=None):
    def store(name, value):
        return value.astype(np.float32).astype(np.float64) if name in boundaries else value

    def proj(name):
        value = store('projection', w['w' + name + '.weight'] @ x)
        return projection_store(name, value) if projection_store else value

    def causal(name):
        row = proj(name)
        history = cache.setdefault(name, np.zeros((len(row), 4)))
        history[:, :-1] = history[:, 1:].copy()
        history[:, -1] = row
        z = (history * w[name + '_conv1d.weight']).sum(axis=1)
        return store('convolve', z * sigmoid(z))

    q = store('convolve', unit(causal('q').reshape(24, 128)))
    k = store('convolve', unit(causal('k').reshape(24, 3, 128)))
    v = causal('v').reshape(24, 3, 64)
    beta = sigmoid(proj('_beta')).reshape(24, 3)
    t = np.logaddexp(0, proj('_decay') + w['decay.dt_bias'])
    decay = np.exp(-np.exp(w['decay.A_log']) * t)
    state = cache.setdefault('state', np.zeros((24, 128, 64)))
    state[:] = store('state', state * decay[:, None, None])
    for j in range(3):
        key = k[:, j]
        error = v[:, j] - np.einsum('hi,hij->hj', key, state)
        state[:] = store('state', state + np.einsum('h,hi,hj->hij', beta[:, j], key, error))
    y = store('delta', np.einsum('hi,hij->hj', q, state) / np.sqrt(128))
    gate = proj('o_gate').reshape(24, 64)
    z = store('gate_norm', rms(y * gate * sigmoid(gate)).ravel() * w['o_norm.weight'])
    return store('output', w['wo.weight'] @ z)


def audit(exe, checkpoint):
    seqs = [[1, 42, 42, 1001, 262143, 0, 17], [0, 42], [137, 8191, 65537]]
    args = []
    for seq in seqs + seqs[:1]:
        if args:
            args.append('reset')
        args.extend(map(str, seq))
    command = [exe, '--attention12', checkpoint, *args]
    # Only stdout is needed. Explicitly remove inherited diagnostic outputs.
    env = {k: v for k, v in os.environ.items() if k not in
           ('KESTREL_MIXER_TRACE', 'KESTREL_CONV_TRACE')}
    raw = subprocess.check_output(command, env=env)
    trace = np.frombuffer(raw, '<f4').reshape(19, 15, 3, 3072)
    assert trace[:7].tobytes() == trace[-7:].tobytes(), 'device reset'
    w = tensors(Path(checkpoint))
    p = 'layers.0.attention'
    block = {k[len(p)+1:]: v for k, v in w.items() if k.startswith(p + '.')}
    read = sigmoid(w[p + '_connection.reader.read_logit'])
    retain = 1 - .1 * sigmoid(-w[p + '_connection.writer.discount.retention_logit'])
    write = 2 * sigmoid(w[p + '_connection.writer.write_logit'])
    variants = [(), ('projection',), ('convolve',), ('state',), ('output',),
                ('projection', 'convolve', 'state', 'delta', 'gate_norm', 'output')]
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
                y = step(block, x, caches[i], variant)
                if not variant:
                    assert y.tobytes() == baseline.tobytes(), 'FP64 baseline changed'
                expected = retain[:, None] * residual + write[:, None] * y
                actual = trace[position, 1]
                assert np.isfinite(expected).all() and np.isfinite(actual).all()
                # Local first-mixer check retains the existing mixed tolerance.
                np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)
                results[i].append(expected)
                if position < 12:
                    print('STORAGE_INTERVENTION ' + json.dumps(dict(
                        position=position, variant='+'.join(variant) or 'fp64',
                        different_fp32_values=int(np.count_nonzero(
                            expected.astype('<f4').view('<u4') != actual.view('<u4'))),
                        max_abs=float(np.max(np.abs(expected-actual))))), flush=True)
            position += 1
    for variant, rows in zip(variants, results):
        assert np.asarray(rows[:7]).tobytes() == np.asarray(rows[-7:]).tobytes(), \
            f'CPU reset {variant}'
    assert any(not np.array_equal(results[0][:12], rows[:12]) for rows in results[1:])
    print('PASS storage interventions positions=12 variants=6 baseline=exact reset=exact '
          'native_arithmetic=not_modeled cumulative=not_proven', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint')
    args = parser.parse_args()
    audit(args.exe, args.checkpoint)
