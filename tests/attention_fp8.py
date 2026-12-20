"""Independent stateful FP64 oracle for layer-5 attention FP8 integration."""
import argparse
from pathlib import Path
import subprocess
import numpy as np
from prefix import tensors, reference, rms, sigmoid, unpack
from experts import index, load
from fp8_weights import scaled
from shared_fp8 import activation


def audit(binary, checkpoint):
    seqs = [[1,42,42,1001,262143,0,17], [0,42], [137,8191,65537], [1,42], [17,42]]
    command = [binary, '--attention-fp8', checkpoint]
    for args in ([], ['-1'], ['262144'], ['1a'], ['reset','1'], ['1','reset'], ['1']*2049):
        p = subprocess.run(command + args, capture_output=True, timeout=15)
        assert p.returncode == 1 and not p.stdout
    args = []
    for seq in seqs + seqs[:1]:
        if args:
            args.append('reset')
        args.extend(map(str, seq))
    rows = np.frombuffer(subprocess.check_output(command + args), '<f4').reshape(-1, 7, 3, 3072)
    assert len(rows) == sum(map(len, seqs)) + 7 and rows[:7].tobytes() == rows[-7:].tobytes()
    w, data = tensors(Path(checkpoint)), index(Path(checkpoint))
    prefix = 'layers.5.attention'
    raw, quant = {}, {}
    for part in ('q', 'k', 'v', 'o'):
        name = prefix + '.w' + part
        raw[part] = unpack(load(data, name + '.weight'))
        quant[part] = scaled(raw[part], load(data, name + '.qscale_weight')).astype(np.float64)
    reader = sigmoid(w[prefix + '_connection.reader.read_logit'])
    norm = w[prefix + '_norm.weight']
    retain = 1 - .1 * sigmoid(-w[prefix + '_connection.writer.discount.retention_logit'])
    write = 2 * sigmoid(w[prefix + '_connection.writer.write_logit'])

    def step(state, keys, values, weights=quant, rounding=True, forget=False):
        x = (rms(reader @ state) * norm).astype(np.float32).astype(np.float64)
        if rounding:
            x = activation(x)
        q, k, v = [(weights[p] @ x).astype(np.float32).astype(np.float64) for p in ('q','k','v')]
        if forget:
            keys.clear()
            values.clear()
        keys.append(k)
        values.append(v)
        scores = q.reshape(16,256) @ np.stack(keys).T / 16
        prob = np.exp(scores - scores.max(axis=1, keepdims=True))
        ctx = ((prob / prob.sum(axis=1, keepdims=True)) @ np.stack(values)).ravel().astype(np.float32).astype(np.float64)
        if rounding:
            ctx = activation(ctx)
        y = (weights['o'] @ ctx).astype(np.float32).astype(np.float64)
        return retain[:,None] * state + write[:,None] * y

    position, maximum, controls = 0, 0., np.zeros(3, dtype=int)
    for seq in seqs:
        states = np.stack(list(reference(w, seq, 5))).reshape(len(seq), 6, 3, 3072)
        history = [([], []) for _ in range(4)]
        for state in states:
            expected = step(state[-1], *history[0])
            wrong = (step(state[-1], *history[1], weights=raw),
                     step(state[-1], *history[2], rounding=False),
                     step(state[-1], *history[3], forget=True))
            np.testing.assert_allclose(rows[position,:6], state, atol=2e-4, rtol=2e-4)
            np.testing.assert_allclose(rows[position,6], expected, atol=2e-4, rtol=2e-4)
            assert np.isfinite(rows[position]).all() and np.isfinite(expected).all()
            for i, value in enumerate(wrong):
                controls[i] += not np.allclose(expected, value, atol=2e-4, rtol=2e-4)
            maximum = max(maximum, float(np.max(np.abs(rows[position,6] - expected))))
            position += 1
    assert np.all(controls > 0), controls
    # Equal length and equal last token, different prefix: detects state bypass.
    assert not np.allclose(rows[13,6], rows[15,6], atol=2e-4, rtol=2e-4)
    print(f'PASS attention FP8 tokens={position} values={position*7*3*3072} max_abs={maximum:.9g} reset=exact controls={controls.tolist()} invalid=7')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('binary')
    p.add_argument('checkpoint')
    a = p.parse_args()
    audit(a.binary, a.checkpoint)
