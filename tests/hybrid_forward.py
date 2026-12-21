"""Compare SM120 traces stage by stage. Only CPU outputs feed the next oracle."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from attention12_ref import Attention12
from delta7_ref import layer_weights, step
from dense_cuda import make_dense
from experts import index, load, matrix
from hybrid_map import stages
from moe7_ref import MoE7
from prefix import tensors, unpack
from prefix_replay import dense_step, make_replay, shared_failure

SEQUENCES = [[1, 42, 42, 1001, 262143, 0, 17], [0, 42], [137, 8191, 65537],
             [91, 17, 91, 4095], [8123, 1001, 0, 42, 17777, 1], [4096, 2047, 65535, 2047],
             [259, 42], [262142, 42]]


def native(exe, root, last, sequences):
    command = [exe, '--through-stage', str(last), str(root)]
    for arg in ['-1', '13', '72', '14a']:
        bad = subprocess.run([exe, '--through-stage', arg, str(root), '1'], capture_output=True)
        assert bad.returncode == 1 and not bad.stdout, arg
    for args in [[], ['-1'], ['262144'], ['reset', '1'], ['1', 'reset'], ['1']*2049]:
        bad = subprocess.run(command + args, capture_output=True)
        assert bad.returncode == 1 and not bad.stdout, args[:3]
    pattern = json.loads((root/'params.json').read_text())['hybrid_layer_pattern'][:last+1]
    rows = 3 * (last+2) + pattern.count('E')
    ids = []
    for seq in sequences:
        if ids:
            ids.append('reset')
        ids.extend(map(str, seq))
    raw = subprocess.check_output([*command, *ids, 'reset', *ids])
    trace = np.frombuffer(raw, '<f4').reshape(2, sum(map(len, sequences)), rows, 3072)
    assert np.isfinite(trace).all() and trace[0].tobytes() == trace[1].tobytes()
    print(f'PASS native through={last} rows={rows} positions={trace.shape[1]} reset=bitwise', flush=True)
    return stages(pattern), trace[0]


def compare(actual, expected, name):
    assert np.isfinite(expected).all(), name
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4, err_msg=name)
    return float(np.max(np.abs(actual - expected)))


def suffix(root, plan, trace, states, starts, eps=1e-6, *, cache_experts=False):
    offset = 49
    shortcut = None
    for stage, kind, layer, slot in plan[14:]:
        if kind == 'M':
            weights = layer_weights(root, layer)
            shortcut = states
        elif kind == '*':
            attention = Attention12(root, layer, eps)
            shortcut = states
        elif kind == 'E':
            assert shortcut is not None and plan[stage-1][2] == layer
            moe = MoE7(root, layer, eps, cache_experts=cache_experts)
        else:
            assert kind == '-'
            data = index(root, layer)
            conn = {k: unpack(load(data, k)) for k in data
                    if '.ffn_connection.' in k or '.ffn_norm.' in k}
            dense = make_dense(root, (layer,))
        error = shared_error = 0.
        fresh = 0
        outputs = []
        for pos, state in enumerate(states):
            if pos in starts:
                cache, keys, values = {}, [], []
            name = f'stage={stage} source={layer} kind={kind} position={pos}'
            if kind == 'M':
                result = step(weights, state, cache, eps)
                if pos not in starts:
                    fresh += not np.allclose(result, step(weights, state, {}, eps), atol=2e-4, rtol=2e-4)
            elif kind == '*':
                result = attention.step(state, keys, values)
                if pos not in starts:
                    fresh += not np.allclose(result, attention.step(state, [], []), atol=2e-4, rtol=2e-4)
            elif kind == 'E':
                shared, result = moe.step(shortcut[pos], state)
                actual = trace[pos, offset]
                if not np.allclose(actual, shared, atol=2e-4, rtol=2e-4):
                    shared_failure(moe, pos, state, trace[pos, offset-3:offset].astype(np.float64), actual)
                shared_error = max(shared_error, compare(actual, shared, 'shared ' + name))
            else:
                result = dense_step(conn, dense, layer, state, eps)
            row = offset + int(kind == 'E')
            error = max(error, compare(trace[pos, row:row+3], result, name))
            outputs.append(result)
        if kind in 'M*':
            assert fresh > 0, (stage, fresh)
        elif kind == 'E':
            assert all(moe.controls), (stage, moe.controls)
            shortcut = None
        print(f'PASS stage={stage} source={layer} kind={kind} slot={slot} max_abs={error:.9g} '
              f'shared_max_abs={shared_error:.9g} controls={moe.controls if kind == "E" else fresh}', flush=True)
        if kind == 'E' and cache_experts:
            # Bound the long replay to one layer (512 pairs, 24 GiB).
            # Cross-check the first expert against a fresh source decode.
            assert 0 < len(moe.decoded) <= 1024
            for name in list(moe.decoded)[:2]:
                assert np.array_equal(moe.weight(name), matrix(moe.data, name))
            print('PASS decoded layer', layer, 'matrices', len(moe.decoded), flush=True)
            del moe
        states = outputs
        offset += 3 + int(kind == 'E')
    assert offset == trace.shape[1]
    return states


def compare_prefix(root, plan, trace, sequences, eps, image_rows=None, *, cache_experts=False):
    run = make_replay(root, tensors(root), block12=True, eps=eps)
    states, starts = [], set()
    if image_rows is not None:
        assert len(image_rows) == len(sequences)
    for index, seq in enumerate(sequences):
        begin = len(states)
        starts.add(begin)
        run(seq, trace[begin:begin+len(seq), :49], check=True, reference_out=states,
            image_rows=None if image_rows is None else image_rows[index])
    assert len(states) == len(trace)
    return suffix(root, plan, trace, states, starts, eps, cache_experts=cache_experts)


def validate(exe, root, last):
    plan, trace = native(exe, root, last, SEQUENCES)
    compare_prefix(root, plan, trace, SEQUENCES, 1e-6)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('last', type=int, choices=range(14, 72))
    args = parser.parse_args()
    validate(args.exe, args.checkpoint, args.last)
