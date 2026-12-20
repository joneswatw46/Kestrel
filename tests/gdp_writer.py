"""Independent embedding → first mixer → next FP8 reader, on the pinned SM120 path.

Only convolution and recurrence run the upstream kernels. FP64 host projections
with explicit FP32 stores model the wide native path, not resolved model dtype.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from gdp_cumulative import official_sequence
from mixer_boundary import FIELDS
from prefix import tensors, unpack, rms, sigmoid, mixer
from shared_fp8 import activation


SEQUENCES = [[1, 42, 42, 1001, 262143, 0, 17], [0, 42], [137, 8191, 65537],
             [91, 17, 91, 4095]]


def capture(exe, checkpoint, sequences):
    args = []
    for seq in sequences:
        if args:
            args.append('reset')
        args.extend(map(str, seq))
    n = sum(map(len, sequences))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'first'
        command = [exe, '--attention12', checkpoint, *args]
        env = {k: v for k, v in os.environ.items()
               if k not in ('KESTREL_MIXER_TRACE', 'KESTREL_CONV_TRACE')}
        raw = subprocess.check_output(command, env=env)
        observed = subprocess.check_output(command, env=dict(env, KESTREL_MIXER_TRACE=str(path)))
        assert raw == observed, 'capture changes stdout'
        dtype = np.dtype([(name, '<f4', (count,)) for name, count in FIELDS])
        assert path.stat().st_size == n * dtype.itemsize
        records = np.fromfile(path, dtype)
    trace = np.frombuffer(raw, '<f4').reshape(n, 45, 3072)
    for data in (trace, records):
        assert np.isfinite(data.view('<f4')).all()
        size = len(sequences[0])
        assert data[:size].tobytes() == data[-size:].tobytes(), 'native reset'
    return trace, records


def first_mixer(w, start, tokens):
    p = 'layers.0.attention'
    b = {k[len(p)+1:]: v for k, v in w.items() if k.startswith(p + '.')}
    taps = np.concatenate([b[n+'_conv1d.weight'] for n in 'qkv']).astype(np.float32)
    step = start(taps)
    read = sigmoid(w[p + '_connection.reader.read_logit'])
    retain = 1 - .1 * sigmoid(-w[p + '_connection.writer.discount.retention_logit'])
    write = 2 * sigmoid(w[p + '_connection.writer.write_logit'])
    history = np.zeros((16896, 3), dtype=np.float32)
    cpu_cache = {}
    for token in tokens:
        residual = np.tile(unpack(w['tok_embeddings.weight'][token]), (3, 1))
        x = rms(read @ residual) * w[p + '_norm.weight']
        cpu = retain[:, None] * residual + write[:, None] * mixer(b, x, cpu_cache)
        reader = x.astype(np.float32)
        projection = np.concatenate([b['w'+n+'.weight'] @ reader for n in 'qkv']).astype(np.float32)
        gate = (b['wo_gate.weight'] @ reader).astype(np.float32)
        ab = np.concatenate([b['w_decay.weight'] @ reader,
                             b['w_beta.weight'] @ reader]).astype(np.float32)
        g = (-np.exp(b['decay.A_log']) *
             np.logaddexp(0, ab[:24] + b['decay.dt_bias'])).astype(np.float32)
        beta = sigmoid(ab[24:].astype(np.float64)).astype(np.float32).reshape(24, 3)
        conv, state, delta, shifted = step(projection, g, beta)
        history = np.column_stack((history[:, 1:], projection))
        np.testing.assert_array_equal(shifted, history)
        assert np.isfinite(conv).all()
        h = gate.astype(np.float64).reshape(24, 64)
        z = rms(delta * h * sigmoid(h)).ravel() * b['o_norm.weight']
        gated = z.astype(np.float32)
        output = (b['wo.weight'] @ gated).astype(np.float32)
        update = write[:, None] * output
        writer = (retain[:, None] * residual + update).astype(np.float32)
        norm_only = rms(delta.astype(np.float64)).ravel() * b['o_norm.weight']
        wrong = retain[:, None] * residual + write[:, None] * (b['wo.weight'] @ norm_only)
        yield dict(reader=reader, projection=projection, gate=gate, ab=ab,
                   state_after=state.ravel(), delta=delta.ravel(), gate_norm=gated,
                   output=output, writer=writer), cpu, wrong, update


def audit(paths, conv_source, exe, checkpoint):
    start = official_sequence(paths, conv_source)
    seqs = SEQUENCES + SEQUENCES[:1]
    trace, records = capture(exe, checkpoint, seqs)
    w = tensors(Path(checkpoint))
    read = sigmoid(w['layers.1.ffn_connection.reader.read_logit'])
    norm = w['layers.1.ffn_norm.weight']

    def rounded(residual):
        return activation(rms(read @ residual) * norm)

    pos = 0
    stats, saved, controls = {}, [], [0, 0]
    first = []
    for tokens in seqs:
        for values, cpu, no_gate, no_skip in first_mixer(w, start, tokens):
            for name, value in values.items():
                native = trace[pos, 3:6] if name == 'writer' else records[pos][name]
                assert value.shape == native.shape and np.isfinite(value).all()
                np.testing.assert_allclose(value, native, atol=2e-4, rtol=2e-4,
                                           err_msg=f'{name} position={pos}')
                row = stats.setdefault(name, dict(values=0, different=0, max_abs=0.))
                row['values'] += value.size
                row['different'] += int(np.count_nonzero(value.view('<u4') != native.view('<u4')))
                row['max_abs'] = max(row['max_abs'], float(np.abs(value.astype(np.float64)-native).max()))
            writer = values['writer']
            assert np.isfinite(cpu).all()
            np.testing.assert_allclose(writer, cpu, atol=2e-4, rtol=2e-4)
            for i, wrong in enumerate((no_gate, no_skip)):
                assert np.isfinite(wrong).all()
                controls[i] += not np.allclose(writer, wrong, atol=2e-4, rtol=2e-4)
            native_fp8 = rounded(trace[pos, 3:6])
            print('DENSE1', json.dumps(dict(position=pos,
                  host_changes=int(np.count_nonzero(rounded(cpu) != native_fp8)),
                  hybrid_changes=int(np.count_nonzero(rounded(writer) != native_fp8)))), flush=True)
            if pos < len(seqs[0]):
                first.append(writer)
            saved.append(tuple(v.tobytes() for v in values.values()))
            pos += 1
    size = len(seqs[0])
    assert saved[:size] == saved[-size:], 'independent mixer reset'
    assert pos == len(trace) and all(controls)
    print('WRITER', json.dumps(dict(positions=pos, stats=stats, controls=controls,
          reset='bitwise', full_prefix_acceptance=False)), flush=True)
    return w, trace, np.stack(first)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('gdp', 'recurrent', 'op', 'conv', 'exe', 'checkpoint'):
        parser.add_argument(name)
    parser.add_argument('--replay', action='store_true')
    a = parser.parse_args()
    result = audit((a.gdp, a.recurrent, a.op), a.conv, a.exe, a.checkpoint)
    if a.replay:
        from prefix_replay import replay
        replay(Path(a.checkpoint), *result)
