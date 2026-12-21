"""Validate full SM120 text traces, logits and fixed-length feedback against CPU."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from delta7_ref import layer_weights, step
from hybrid_forward import SEQUENCES, compare, compare_prefix
from hybrid_map import stages
from prefix import rms, sigmoid, unpack


def output_weights(root):
    names = {'wide_residual_readout.read_logit': (3,), 'norm.weight': (3072,),
             'output.weight': (262144, 3072), 'tok_embeddings.weight': (262144, 3072)}
    weights = {}
    for path in sorted(root.glob('consolidated-*.safetensors')):
        with path.open('rb') as f:
            size = int.from_bytes(f.read(8), 'little')
            header = json.loads(f.read(size))
        for name in names.keys() & header.keys():
            t = header[name]
            assert name not in weights and t['dtype'] == 'BF16' and tuple(t['shape']) == names[name]
            weights[name] = np.memmap(path, '<u2', 'r', 8 + size + t['data_offsets'][0], names[name])
    assert weights.keys() == names.keys()
    return weights


def arguments(sequences):
    return ' reset '.join(' '.join(map(str, seq)) for seq in sequences).split()


def check(exe, root):
    for flags, ids in [(['--greedy', '0'], ['1']), (['--greedy', '1a'], ['1']),
                       (['--greedy', '2048'], ['1', '2']), (['--greedy', '2'], ['1', 'reset']),
                       (['--logits'], ['262144']), (['--logits'], ['reset', '1']),
                       (['--logits'], []), (['--logits'], ['1'] * 2049)]:
        bad = subprocess.run([exe, *flags, root, *ids], capture_output=True)
        assert bad.returncode == 1 and not bad.stdout, flags

    prompts = [[1, 42], [0, 42]]
    count = 3
    generated = subprocess.check_output([exe, '--greedy', str(count), root,
                                         *arguments(prompts + prompts[:1])], text=True)
    ids = [list(map(int, line.split())) for line in generated.splitlines()]
    assert len(ids) == 3 and ids[0] == ids[2]
    assert all(len(row) == count and all(0 <= x < 262144 for x in row) for row in ids)
    print('PASS invalid=8 greedy_reset=exact', flush=True)
    check_sequences(exe, root, SEQUENCES, prompts, ids[:2])


def check_sequences(exe, root, baseline, prompts, ids):
    params = json.loads((root/'params.json').read_text())
    eps = params['norm_eps']
    assert eps == 1e-5 and params['dsa']['norm_eps'] == 1e-6
    assert params['unemb_logits_in_fp32'] and not params['tied_embeddings']
    assert params['softmax_tanh_gating'] is None
    plan = stages(params['hybrid_layer_pattern'])
    assert len(plan) == 72
    assert prompts and len(prompts) == len(ids)
    count = len(ids[0])
    assert count and all(len(row) == count for row in ids)
    # Teacher-force the candidate history and verify every choice independently,
    # starting with the final prompt position. Any incorrect first choice fails.
    extended = [prompt + row[:-1] for prompt, row in zip(prompts, ids)]
    sequences = baseline + extended
    positions = sum(map(len, sequences))
    raw = subprocess.check_output([exe, '--logits', root, *arguments(sequences * 2)])
    rows = np.frombuffer(raw, '<f4').reshape(2, positions, 248 * 3072 + 262144)
    assert np.isfinite(rows).all() and rows[0].tobytes() == rows[1].tobytes()
    print(f'PASS native logits positions={positions} reset=bitwise', flush=True)
    trace = rows[0, :, :247*3072].reshape(positions, 247, 3072)
    weights = output_weights(root)
    w0 = layer_weights(root, 0)
    first = np.tile(unpack(weights['tok_embeddings.weight'][sequences[0][0]]), (3, 1))
    wrong_eps = step(w0, first, {}, params['dsa']['norm_eps'])
    assert not np.allclose(trace[0, 3:6], wrong_eps, atol=2e-4, rtol=2e-4)
    states = compare_prefix(root, plan, trace, sequences, eps)

    best = compare_readout(rows[0], weights, states, eps)
    start = sum(map(len, baseline))
    for i, seq in enumerate(extended):
        end = start + len(seq)
        np.testing.assert_array_equal(ids[i], best[end-count:end])
        start = end
    assert start == positions
    print(f'PASS greedy={ids}')


def compare_readout(rows, weights, states, eps):
    positions = len(states)
    gates = sigmoid(unpack(weights['wide_residual_readout.read_logit']))
    norm = unpack(weights['norm.weight'])
    hidden = np.stack([rms(gates @ s, eps) * norm for s in states])
    hidden_error = compare(rows[:, 247*3072:248*3072], hidden, 'final RMSNorm')
    # Bound memory use when expanding the BF16 output projection.
    expected = np.empty((positions, 262144), dtype=np.float64)
    for begin in range(0, expected.shape[1], 4096):
        block = slice(begin, begin + 4096)
        expected[:, block] = hidden @ unpack(weights['output.weight'][block]).T
    tied = hidden @ unpack(weights['tok_embeddings.weight'][:128]).T
    assert not np.allclose(expected[:, :128], tied, atol=2e-4, rtol=2e-4)
    actual = rows[:, -262144:]
    error = compare(actual, expected, 'all logits')
    best = np.argmax(expected.astype(np.float32), axis=1)
    np.testing.assert_array_equal(np.argmax(actual, axis=1), best)
    print(f'PASS logits positions={positions} values={actual.size} top1={positions} '
          f'hidden_max={hidden_error:.9g} logits_max={error:.9g} tied_control=1')
    return best


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    check(args.exe, args.checkpoint)
