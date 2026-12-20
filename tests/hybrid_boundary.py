"""Diagnose the pinned stage-19 divergence. Never supply captured inputs for acceptance."""
import argparse
import json
from pathlib import Path

import numpy as np
from delta7_ref import layer_weights, step
from experts import load
from hybrid_forward import native
from moe7_ref import MoE7
from prefix import rms, sigmoid, tensors, unpack
from prefix_replay import make_replay, STAGES
from shared_fp8 import activation


def shared16_boundary(moe, state, captured, actual):
    """Measure both quantization sites with the same source matrices."""
    gates = sigmoid(unpack(load(moe.data, 'layers.16.ffn_connection.reader.read_logit')))
    norm = unpack(load(moe.data, 'layers.16.ffn_norm.weight'))
    w1, w2 = moe.quant
    inputs = [(rms(gates @ x) * norm).astype(np.float32) for x in (state, captured)]
    rounded = [activation(x) for x in inputs]
    coords = np.flatnonzero(rounded[0] != rounded[1])
    print('READER16', json.dumps(dict(coords=coords.tolist(),
          inputs=[x[coords].tolist() for x in inputs])), flush=True)
    baseline = None
    for label, x in zip(('cpu', 'captured'), rounded):
        dot = w1 @ x
        for projection, z in [('wide', dot), ('stored', dot.astype(np.float32).astype(np.float64)),
                              ('single', dot.astype(np.float32))]:
            hidden = (np.maximum(16 * np.tanh(z / 16), 0)**2).astype(np.float32)
            codes = activation(hidden)
            if baseline is None:
                baseline = codes
            diff = np.flatnonzero(codes != baseline)
            out = w2 @ codes
            print('HIDDEN16', json.dumps(dict(reader=label, projection=projection,
                  changed=diff.tolist(), values=hidden[diff].tolist(),
                  max_abs=float(np.max(np.abs(out-actual))),
                  unequal_fp32=int(np.count_nonzero(out.astype(np.float32) != actual)))), flush=True)


def first_token(root, trace, origin, delta, moe):
    """Keep token 42 independent. Only token 0's source-16 shared changes."""
    prefix = make_replay(root, tensors(root))
    block12 = MoE7(root, 12)
    m = moe[16]
    gates = sigmoid(unpack(load(m.data, 'layers.16.ffn_connection.reader.read_logit')))
    norm = unpack(load(m.data, 'layers.16.ffn_norm.weight'))
    def reader(s):
        return (rms(gates @ s) * norm).astype(np.float32)

    def inputs(s, cache14, cache16):
        a = step(delta[14], s, cache14)
        _, b = moe[14].step(s, a)
        return b, step(delta[16], b, cache16)

    def hidden(x):
        z = m.quant[0] @ activation(x)
        return activation((np.maximum(16 * np.tanh(z/16), 0)**2).astype(np.float32))

    # Hold all other inputs to the two-token suffix at their CPU values.
    cache14, cache16 = {}, {}
    before, after = inputs(origin[0], cache14, cache16)
    initial, base = m.step(before, after)
    target = reader(trace[0, 56:59].astype(np.float64))
    target_hidden = hidden(target)
    second = m.step(*inputs(origin[1], cache14, cache16))[1]
    def measure(label, state):
        _, raw = inputs(state, {}, {})
        x = reader(raw)
        codes = hidden(x)
        diff = np.flatnonzero(activation(x) != activation(target)).tolist()
        hdiff = np.flatnonzero(codes != target_hidden).tolist()
        shared = m.quant[1] @ codes
        cache = {}
        step(delta[18], base + m.write[:, None] * (shared - initial), cache)
        final = step(delta[18], second, cache)
        ref = moe[18].shared(final, moe[18].quant)
        assert np.isfinite(ref).all()
        count = int(np.count_nonzero(np.abs(trace[1, 66] - ref) > 2e-4 + 2e-4*np.abs(ref)))
        print('CUT', json.dumps(dict(through=label, x2491=float(x[2491]), reader=diff,
                                     hidden=hdiff, exceeded=count)), flush=True)
        return diff, hdiff, count

    for cut, (kind, source, _) in enumerate(STAGES):
        pair = []
        prefix([0], trace[:1, :45], cut=cut, diagnostic_out=pair)
        _, end = block12.step(*pair[0])
        result = measure(f'{kind}{source}', end)
        if cut == 0:
            np.testing.assert_array_equal(end, origin[0])
            assert result == ([2491], [3745], 2717)
    _, end = block12.step(trace[0, 39:42].astype(np.float64), trace[0, 42:45].astype(np.float64))
    measure('attention12', end)
    assert measure('moe12', trace[0, 46:49].astype(np.float64)) == ([], [], 0)


def replay(exe, root, prefix_cuts=False):
    seq = [0, 42]
    _, trace = native(exe, root, 19, [seq])
    origin = []
    make_replay(root, tensors(root), True)(seq, trace[:, :49], check=True, reference_out=origin)
    stages = {13: 46, 14: 49, 15: 53, 16: 56, 17: 60, 18: 63}
    delta = {i: layer_weights(root, i) for i in (14, 16, 18)}
    moe = {i: MoE7(root, i) for i in (14, 16, 18)}
    if prefix_cuts:
        first_token(root, trace, origin, delta, moe)
    m = moe[18]
    gates = sigmoid(unpack(load(m.data, 'layers.18.ffn_connection.reader.read_logit')))
    norm = unpack(load(m.data, 'layers.18.ffn_norm.weight'))

    def read(state):
        return (rms(gates @ state) * norm).astype(np.float32)

    actual = trace[1, 66]
    target = read(trace[1, 63:66].astype(np.float64))

    def run(intervention, at, only=None):
        caches = {i: {} for i in delta}
        for pos, start in enumerate(origin):
            state = start
            for stage, row in stages.items():
                if stage in delta:
                    shortcut = state
                    state = step(delta[stage], shortcut, caches[stage])
                elif stage != 13:
                    ffn = moe[stage-1]
                    if intervention == 'baseline' and stage == 17:
                        print('SOURCE16 position', pos, flush=True)
                        shared16_boundary(ffn, state, trace[pos, 56:59].astype(np.float64), trace[pos, 59])
                    shared, state = ffn.step(shortcut, state)
                    if stage == at and intervention == 'shared' and only in (None, pos):
                        state += ffn.write[:, None] * (trace[pos, row-1] - shared)
                    if stage == at and intervention == 'shared_storage' and only in (None, pos):
                        state += ffn.write[:, None] * (shared.astype(np.float32) - shared)
                if at == stage or at == 'all':
                    if intervention == 'native':
                        state = trace[pos, row:row+3].astype(np.float64)
                    if intervention == 'round':
                        state = state.astype(np.float32).astype(np.float64)
                assert np.isfinite(state).all()
                if intervention == 'baseline':
                    np.testing.assert_allclose(trace[pos, row:row+3], state, atol=2e-4, rtol=2e-4)
        x = read(state)
        reference = m.shared(state, m.quant)
        assert np.isfinite(reference).all()
        diff = np.abs(actual - reference)
        result = dict(change=intervention, stage=at, only=only, values=x[[314, 2865]].tolist(),
                      different=np.flatnonzero(activation(x) != activation(target)).tolist(),
                      exceeded=int(np.count_nonzero(diff > 2e-4 + 2e-4*np.abs(reference))))
        print('BOUNDARY', json.dumps(result), flush=True)
        return result

    original = run('baseline', None)
    assert original['different'] == [314, 2865] and original['exceeded'] == 2717
    assert run('native', 18)['exceeded'] == 0
    for pos in (0, 1):
        run('shared', 17, pos)
        run('shared_storage', 17, pos)
    run('round', 'all')
    for stage in stages:
        run('round', stage)
        if stage < 18:
            run('native', stage)
        if stage in (15, 17):
            run('shared', stage)
    print('PASS diagnostic reproduced the original failure')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--prefix-cuts', action='store_true')
    args = parser.parse_args()
    replay(args.exe, args.checkpoint, args.prefix_cuts)
