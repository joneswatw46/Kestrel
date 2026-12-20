"""Same-input FP64 diagnostics for mixer zero; no cumulative acceptance claim."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from prefix import tensors, unpack, sigmoid, rms, unit


FIELDS = [('reader', 3072), ('projection', 16896), ('gate', 1536),
          ('ab', 96), ('convolve', 16896), ('state_before', 196608),
          ('state_after', 196608), ('delta', 1536), ('gate_norm', 1536),
          ('output', 3072)]


def report(position, stage, expected, actual):
    expected = np.asarray(expected).reshape(actual.shape)
    assert np.isfinite(expected).all() and np.isfinite(actual).all()
    stored = expected.astype('<f4')
    print('MIXER ' + json.dumps(dict(position=position, stage=stage,
          different_fp32_values=int(np.count_nonzero(stored.view('<u4') != actual.view('<u4'))),
          max_abs=float(np.max(np.abs(expected - actual))))), flush=True)
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4,
                               err_msg=f'same-input {stage} position={position}')


def audit(exe, checkpoint):
    seqs = [[1, 42, 42, 1001, 262143, 0, 17], [0, 42], [137, 8191, 65537]]
    all_seqs = seqs + seqs[:1]
    args = []
    for seq in all_seqs:
        if args:
            args.append('reset')
        args.extend(map(str, seq))
    with tempfile.TemporaryDirectory() as folder:
        target = str(Path(folder) / 'mixer.f32')
        env = dict(os.environ, KESTREL_MIXER_TRACE=target)
        stdout = subprocess.check_output([exe, '--attention12', checkpoint, *args], env=env)
        records = np.fromfile(target, '<f4').reshape(19, sum(n for _, n in FIELDS))
    trace = np.frombuffer(stdout, '<f4').reshape(19, 15, 3, 3072)
    assert trace[:7].tobytes() == trace[-7:].tobytes(), 'stdout reset'
    assert records[:7].tobytes() == records[-7:].tobytes(), 'mixer reset'
    w = tensors(Path(checkpoint))
    p = 'layers.0.attention'
    b = {k[len(p)+1:]: v for k, v in w.items() if k.startswith(p + '.')}
    read = sigmoid(w[p + '_connection.reader.read_logit'])
    norm = w[p + '_norm.weight']
    retain = 1 - .1 * sigmoid(-w[p + '_connection.writer.discount.retention_logit'])
    write = 2 * sigmoid(w[p + '_connection.writer.write_logit'])
    pos = 0
    for seq in seqs:
        histories = {}
        for token in seq:
            offset, d = 0, {}
            for name, count in FIELDS:
                d[name] = records[pos, offset:offset+count]
                offset += count
            # Embedding is exact, so this first boundary has independent input.
            residual = np.tile(unpack(w['tok_embeddings.weight'][token]), (3, 1))
            report(pos, 'reader', rms(read @ residual) * norm, d['reader'])
            x = d['reader'].astype(np.float64)
            projected = np.concatenate([b['w'+n+'.weight'] @ x for n in ('q', 'k', 'v')])
            report(pos, 'projection', projected, d['projection'])
            report(pos, 'gate', b['wo_gate.weight'] @ x, d['gate'])
            report(pos, 'ab', np.concatenate([b['w_decay.weight'] @ x,
                                              b['w_beta.weight'] @ x]), d['ab'])
            parts = np.split(d['projection'].astype(np.float64), [3072, 12288])
            conv = []
            for name, row in zip(('q', 'k', 'v'), parts):
                h = histories.setdefault(name, np.zeros((len(row), 4)))
                h[:, :-1] = h[:, 1:].copy()
                h[:, -1] = row
                z = (h * b[name+'_conv1d.weight']).sum(axis=1)
                z *= sigmoid(z)
                conv.append(unit(z.reshape(-1, 128)).ravel() if name != 'v' else z)
            report(pos, 'convolve', np.concatenate(conv), d['convolve'])
            q, k, v = np.split(d['convolve'].astype(np.float64), [3072, 12288])
            q, k, v = q.reshape(24, 128), k.reshape(24, 3, 128), v.reshape(24, 3, 64)
            ab = d['ab'].astype(np.float64)
            t = np.logaddexp(0, ab[:24] + b['decay.dt_bias'])
            decay = np.exp(-np.exp(b['decay.A_log']) * t)
            s = d['state_before'].astype(np.float64).reshape(24, 64, 128).transpose(0, 2, 1)
            s *= decay[:, None, None]
            beta = sigmoid(ab[24:]).reshape(24, 3)
            for j in range(3):
                error = v[:, j] - np.einsum('hi,hij->hj', k[:, j], s)
                s += np.einsum('h,hi,hj->hij', beta[:, j], k[:, j], error)
            report(pos, 'state_after', s.transpose(0, 2, 1).ravel(), d['state_after'])
            # Separate state-update error from final state-to-query reduction.
            actual_state = d['state_after'].astype(np.float64).reshape(24, 64, 128)
            y = np.einsum('hi,hji->hj', q, actual_state) / np.sqrt(128)
            report(pos, 'delta', y.ravel(), d['delta'])
            gate = d['gate'].astype(np.float64).reshape(24, 64)
            z = d['delta'].astype(np.float64).reshape(24, 64) * gate * sigmoid(gate)
            report(pos, 'gate_norm', rms(z).ravel() * b['o_norm.weight'], d['gate_norm'])
            report(pos, 'output', b['wo.weight'] @ d['gate_norm'].astype(np.float64), d['output'])
            result = retain[:, None] * residual + write[:, None] * d['output'].astype(np.float64)
            report(pos, 'writer', result, trace[pos, 1])
            pos += 1
    print(f'PASS mixer same_input_positions={pos} reset=exact cumulative=not_proven', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint')
    args = parser.parse_args()
    audit(args.exe, args.checkpoint)
