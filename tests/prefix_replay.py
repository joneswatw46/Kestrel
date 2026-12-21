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


def dense_step(w, dense, layer, state, eps=1e-6):
    p = f'layers.{layer}.ffn'
    read = sigmoid(w[p + '_connection.reader.read_logit'])
    x = rms(read @ state, eps) * w[p + '_norm.weight']
    retain = 1 - .1 * sigmoid(-w[p + '_connection.writer.discount.retention_logit'])
    write = 2 * sigmoid(w[p + '_connection.writer.write_logit'])
    return retain[:, None] * state + write[:, None] * dense(w, x, layer)


def shared_failure(moe, pos, reference, captured, actual):
    """Distinguish reader rounding from changes within the two projections."""
    p = f'layers.{moe.layer}.'
    gates = sigmoid(unpack(load(moe.data, p + 'ffn_connection.reader.read_logit')))
    norm = unpack(load(moe.data, p + 'ffn_norm.weight'))
    inputs = [(rms(gates @ state, moe.eps) * norm).astype(np.float32) for state in (reference, captured)]
    changed = np.flatnonzero(activation(inputs[0]) != activation(inputs[1]))
    local = moe.shared(captured, moe.quant)
    assert np.isfinite(local).all()
    print('SHARED', json.dumps(dict(layer=moe.layer, position=pos,
          changes=changed.tolist(), inputs=[x[changed].tolist() for x in inputs],
          same_input_exceeded=int(np.count_nonzero(np.abs(actual-local) >
                                                    2e-4 + 2e-4*np.abs(local))))), flush=True)


def make_replay(root, w, block12=False, eps=1e-6):
    dense = make_dense(root)
    delta = {i: {k[len(f'layers.{i}.'):]: v for k, v in w.items()
                 if k.startswith(f'layers.{i}.attention')} for i in (0, 2, 4)}
    delta.update({i: layer_weights(root, i) for i in (7, 9, 11)})
    moe = {i: MoE7(root, i, eps) for i in (5, 7, 9)}
    att5, att12 = Attention12(root, 5, eps), Attention12(root, 12, eps)
    moe12 = MoE7(root, 12, eps) if block12 else None

    def reader(state):
        return (rms(att12.reader @ state, eps) * att12.norm).astype(np.float32)

    def run(tokens, trace, cut=0, first=None, check=False, reference_out=None, diagnostic_out=None,
            image_rows=None):
        assert len(tokens) == len(trace) and np.isfinite(trace).all()
        assert not check or (cut == 0 and first is None), 'no interventions in validation'
        assert reference_out is None or (block12 and check)
        assert diagnostic_out is None or not check
        if image_rows is not None:
            assert check and set(image_rows) == {i for i, token in enumerate(tokens) if token == 10}
        if block12:
            assert check and trace.shape == (len(tokens), 49, 3072)
            moe12.controls = [0, 0, 0]
            shared_error = block_error = 0.
        native = np.stack([trace[:, i:i+3] for _, _, i in STAGES], axis=1).astype(np.float64)
        keys, values, keys12, values12 = [], [], [], []
        caches = {i: {} for i in delta}
        rows = []
        for pos, token in enumerate(tokens):
            row = (image_rows[pos] if image_rows is not None and token == 10
                   else unpack(w['tok_embeddings.weight'][token]))
            residual = np.tile(row, (3, 1))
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
                    residual = step(delta[i], residual, caches[i], eps)
                elif kind == 'dense':
                    residual = dense_step(w, dense, i, residual, eps)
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
            if diagnostic_out is not None:
                diagnostic_out.append((residual, expected))
            diff = np.abs(trace[pos, 42:45] - expected)
            rows.append(dict(position=pos, changes=changed.tolist(),
                inputs=x[[558, 716]].tolist(),
                exceeded=int(np.count_nonzero(diff > 2e-4 + 2e-4*np.abs(expected))),
                max_abs=float(diff.max())))
            if block12:
                np.testing.assert_allclose(trace[pos, 42:45], expected, atol=2e-4, rtol=2e-4,
                                           err_msg=f'attention12 position={pos}')
                shared, final = moe12.step(residual, expected)
                assert np.isfinite(shared).all() and np.isfinite(final).all()
                actual = trace[pos, 45]
                if not np.allclose(actual, shared, atol=2e-4, rtol=2e-4):
                    shared_failure(moe12, pos, expected, trace[pos, 42:45].astype(np.float64), actual)
                np.testing.assert_allclose(actual, shared, atol=2e-4, rtol=2e-4,
                                           err_msg=f'shared12 position={pos}')
                np.testing.assert_allclose(trace[pos, 46:49], final, atol=2e-4, rtol=2e-4,
                                           err_msg=f'block12 position={pos}')
                shared_error = max(shared_error, float(np.max(np.abs(actual - shared))))
                block_error = max(block_error, float(np.max(np.abs(trace[pos, 46:49] - final))))
                if reference_out is not None:
                    reference_out.append(final)
        kind, layer, _ = STAGES[cut]
        label = kind if cut == 0 else f'{kind}{layer}'
        print('REPLAY', json.dumps(dict(through=label if first is None else 'hybrid0',
                                        rows=rows)), flush=True)
        if check:
            assert all(not r['exceeded'] for r in rows), 'attention12 cumulative mismatch'
        if block12:
            assert all(moe12.controls), moe12.controls
            print(f'PASS block12 tokens={len(tokens)} controls={moe12.controls} '
                  f'max_abs={block_error:.9g} shared_max_abs={shared_error:.9g}', flush=True)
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


def validate(root, exe, block12=False):
    command = [exe, '--block12' if block12 else '--attention12', str(root)]
    sequences = [[91, 17, 91, 4095], [8123, 1001, 0, 42, 17777, 1]]
    if block12:
        for args in [[], ['-1'], ['262144'], ['1a'], ['reset', '1'], ['1', 'reset'], ['1']*2049]:
            bad = subprocess.run(command + args, capture_output=True)
            assert bad.returncode == 1 and not bad.stdout, args[:3]
        sequences = [[1, 42, 42, 1001, 262143, 0, 17], [0, 42], [137, 8191, 65537],
                     *sequences, [4096, 2047, 65535, 2047]]
    run = make_replay(root, tensors(root), block12)
    for tokens in sequences:
        ids = list(map(str, tokens))
        raw = subprocess.check_output([*command, *ids, 'reset', *ids])
        trace = np.frombuffer(raw, '<f4').reshape(2, len(tokens), 49 if block12 else 45, 3072)
        assert trace[0].tobytes() == trace[1].tobytes(), 'holdout reset'
        run(tokens, trace[0], check=True)
        print('PASS independent prefix', tokens, 'reset=bitwise', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--block12', action='store_true')
    args = parser.parse_args()
    validate(args.checkpoint, args.exe, args.block12)
