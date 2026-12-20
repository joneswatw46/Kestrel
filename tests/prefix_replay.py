"""Counterfactual suffix replays for the pinned attention12 failure.

Captured residuals are interventions, never acceptance inputs. Recompute every
downstream token (including history), retaining the pre-mixer MoE shortcut.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from attention12_ref import Attention12
from delta7_ref import layer_weights, step
from dense_cuda import make_dense
from experts import load
from moe7_ref import MoE7
from prefix import rms, sigmoid, tensors, unpack
from shared_fp8 import activation


# Row offsets in the binary protocol. Rows 21, 28 and 35 are shared outputs.
STAGES = (('embed', 0, 0), ('delta', 0, 3), ('dense', 1, 6), ('delta', 2, 9),
          ('dense', 3, 12), ('delta', 4, 15), ('attention', 5, 18), ('moe', 5, 22),
          ('delta', 7, 25), ('moe', 7, 29), ('delta', 9, 32), ('moe', 9, 36),
          ('delta', 11, 39))


def dense_step(w, dense, layer, state):
    p = f'layers.{layer}.ffn'
    read = sigmoid(w[p + '_connection.reader.read_logit'])
    x = rms(read @ state) * w[p + '_norm.weight']
    retain = 1 - .1 * sigmoid(-w[p + '_connection.writer.discount.retention_logit'])
    write = 2 * sigmoid(w[p + '_connection.writer.write_logit'])
    return retain[:, None] * state + write[:, None] * dense(w, x, layer)


def shared_failure(moe, pos, reference, captured, actual):
    """Distinguish reader rounding from changes within the two projections."""
    p = f'layers.{moe.layer}.'
    gates = sigmoid(unpack(load(moe.data, p + 'ffn_connection.reader.read_logit')))
    norm = unpack(load(moe.data, p + 'ffn_norm.weight'))
    inputs = [(rms(gates @ state) * norm).astype(np.float32) for state in (reference, captured)]
    changed = np.flatnonzero(activation(inputs[0]) != activation(inputs[1]))
    local = moe.shared(captured, moe.quant)
    assert np.isfinite(local).all()
    print('SHARED', json.dumps(dict(layer=moe.layer, position=pos,
          changes=changed.tolist(), inputs=[x[changed].tolist() for x in inputs],
          same_input_exceeded=int(np.count_nonzero(np.abs(actual-local) >
                                                    2e-4 + 2e-4*np.abs(local))))), flush=True)


def make_replay(root, w):
    dense = make_dense(root)
    delta = {i: {k[len(f'layers.{i}.'):]: v for k, v in w.items()
                 if k.startswith(f'layers.{i}.attention')} for i in (0, 2, 4)}
    delta.update({i: layer_weights(root, i) for i in (7, 9, 11)})
    moe = {i: MoE7(root, i) for i in (5, 7, 9)}
    att5, att12 = Attention12(root, 5), Attention12(root)

    def reader(state):
        return (rms(att12.reader @ state) * att12.norm).astype(np.float32)

    def run(tokens, trace, cut=0, first=None, check=False):
        assert len(tokens) == len(trace) and np.isfinite(trace).all()
        assert not check or (cut == 0 and first is None), 'no interventions in validation'
        native = np.stack([trace[:, i:i+3] for _, _, i in STAGES], axis=1).astype(np.float64)
        keys, values, keys12, values12 = [], [], [], []
        caches = {i: {} for i in delta}
        rows = []
        for pos, token in enumerate(tokens):
            residual = np.tile(unpack(w['tok_embeddings.weight'][token]), (3, 1))
            np.testing.assert_array_equal(residual, native[pos, 0])
            shortcut = None
            for stage, (kind, i, _) in enumerate(STAGES[1:], 1):
                if kind in ('attention', 'delta') and i in moe:
                    shortcut = residual
                if stage <= cut:
                    residual = native[pos, stage]
                elif stage == 1 and first is not None:
                    residual = first[pos].astype(np.float64)
                elif kind == 'delta':
                    residual = step(delta[i], residual, caches[i])
                elif kind == 'dense':
                    residual = dense_step(w, dense, i, residual)
                elif kind == 'attention':
                    residual = att5.step(residual, keys, values)
                else:
                    assert kind == 'moe' and shortcut is not None
                    after = residual
                    shared, residual = moe[i].step(shortcut, after)
                    if check:
                        actual = trace[pos, STAGES[stage][2]-1]
                        if not np.allclose(actual, shared, atol=2e-4, rtol=2e-4):
                            shared_failure(moe[i], pos, after, native[pos, stage-1], actual)
                        np.testing.assert_allclose(actual, shared, atol=2e-4, rtol=2e-4,
                                                   err_msg=f'shared{i} position={pos}')
                assert np.isfinite(residual).all(), (kind, i, pos)
                if check:
                    np.testing.assert_allclose(native[pos, stage], residual, atol=2e-4, rtol=2e-4,
                                               err_msg=f'{kind}{i} position={pos}')
            x = reader(residual)
            changed = np.flatnonzero(activation(x) != activation(reader(native[pos, -1])))
            expected = att12.step(residual, keys12, values12)
            assert np.isfinite(expected).all()
            diff = np.abs(trace[pos, 42:45] - expected)
            rows.append(dict(position=pos, changes=changed.tolist(),
                inputs=x[[558, 716]].tolist(),
                exceeded=int(np.count_nonzero(diff > 2e-4 + 2e-4*np.abs(expected))),
                max_abs=float(diff.max())))
        kind, layer, _ = STAGES[cut]
        label = kind if cut == 0 else f'{kind}{layer}'
        print('REPLAY', json.dumps(dict(through=label if first is None else 'hybrid0',
                                        rows=rows)), flush=True)
        if check:
            assert all(not r['exceeded'] for r in rows), 'attention12 cumulative mismatch'
        return rows
    return run


def replay(root, w, trace, hybrid):
    tokens = [1, 42, 42, 1001]
    trace = trace[:len(tokens)]
    run = make_replay(root, w)

    baseline = run(tokens, trace)
    assert [r['changes'] for r in baseline] == [[], [], [], [558, 716]]
    assert [r['exceeded'] for r in baseline] == [0, 0, 0, 4430], 'failure fixture changed'
    run(tokens, trace, first=hybrid)
    for cut in range(1, len(STAGES)):
        captured = run(tokens, trace, cut)
    assert all(not r['changes'] and not r['exceeded'] for r in captured)
    print('REPLAY diagnostics complete; original cumulative failure reproduced', flush=True)


def validate(root, exe):
    run = make_replay(root, tensors(root))
    for tokens in ([91, 17, 91, 4095], [8123, 1001, 0, 42, 17777, 1]):
        ids = list(map(str, tokens))
        raw = subprocess.check_output([exe, '--attention12', str(root), *ids, 'reset', *ids])
        trace = np.frombuffer(raw, '<f4').reshape(2, len(tokens), 45, 3072)
        assert trace[0].tobytes() == trace[1].tobytes(), 'holdout reset'
        run(tokens, trace[0], check=True)
        print('PASS independent prefix', tokens, 'reset=bitwise', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    validate(args.checkpoint, args.exe)
