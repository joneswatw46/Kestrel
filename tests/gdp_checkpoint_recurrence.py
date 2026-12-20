"""Same-input first-mixer GDP recurrence; never a full-prefix oracle."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from gdp_recurrence import checked, load_decode, RECURRENT_SHA256, OP_SHA256
from gdp_dispatch import SHA256
from mixer_boundary import FIELDS
from prefix import tensors


def audit(paths, exe, checkpoint):
    for path, digest in zip(paths, (SHA256, RECURRENT_SHA256, OP_SHA256)):
        checked(path, digest)
    import torch
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    decode = load_decode(paths, torch)
    seqs = [[1, 42, 42, 1001, 262143, 0, 17], [0, 42], [137, 8191, 65537]]
    args = []
    for seq in seqs + seqs[:1]:
        if args:
            args.append('reset')
        args.extend(map(str, seq))
    with tempfile.TemporaryDirectory() as folder:
        mixer, conv = [str(Path(folder) / n) for n in ('mixer', 'conv')]
        command = [exe, '--attention12', checkpoint, *args]
        env = {k: v for k, v in os.environ.items()
               if k not in ('KESTREL_MIXER_TRACE', 'KESTREL_CONV_TRACE')}
        plain = subprocess.check_output(command, env=env)
        observed = subprocess.check_output(command, env=dict(
            env, KESTREL_MIXER_TRACE=mixer, KESTREL_CONV_TRACE=conv))
        assert plain == observed, 'capture changes stdout'
        records = np.fromfile(mixer, '<f4').reshape(19, sum(n for _, n in FIELDS))
        probes = np.fromfile(conv, '<f4').reshape(19, 4, 16896)
    assert records[:7].tobytes() == records[-7:].tobytes(), 'native reset'
    assert probes[:7].tobytes() == probes[-7:].tobytes(), 'probe reset'
    weights = tensors(Path(checkpoint))
    bias = weights['layers.0.attention.decay.dt_bias']
    alog = weights['layers.0.attention.decay.A_log']
    saved = []
    values = exceeded = different = 0
    max_reference = max_native = 0.0
    for pos in range(19):
        offset, fields = 0, {}
        for name, count in FIELDS:
            fields[name] = records[pos, offset:offset+count]
            offset += count
        # Use the observed pre-normalization SiLU, not the already-normalized
        # native Q/K; the official wrapper always normalizes inside its kernel.
        q, k, v = np.split(probes[pos, 1].copy(), [3072, 12288])
        q, k, v = q.reshape(24, 128), k.reshape(24, 3, 128), v.reshape(24, 3, 64)
        ab = fields['ab'].astype(np.float64)
        g = (-np.exp(alog) * np.logaddexp(0, ab[:24] + bias)).astype(np.float32)
        beta = (1 / (1 + np.exp(-ab[24:]))).astype(np.float32).reshape(24, 3)
        initial = fields['state_before'].reshape(24, 64, 128).copy()
        state = initial.astype(np.float64)
        query = q.astype(np.float64)
        query /= np.sqrt(np.sum(query * query, axis=-1, keepdims=True) + 1e-6)
        keys = k.astype(np.float64)
        keys /= np.sqrt(np.sum(keys * keys, axis=-1, keepdims=True) + 1e-6)
        state *= np.exp(g.astype(np.float64))[:, None, None]
        for u in range(3):
            prediction = np.sum(state * keys[:, u, None, :], axis=-1)
            error = (v[:, u].astype(np.float64) - prediction) * beta[:, u, None]
            state += error[:, :, None] * keys[:, u, None, :]
        expected = np.sum(state * query[:, None, :], axis=-1) / np.sqrt(128)
        args_gpu = [torch.from_numpy(a.copy()).unsqueeze(0).cuda()
                    for a in (q, k, v, g, beta)]
        slots = torch.tensor([[1]], dtype=torch.int32, device='cuda')
        lengths = torch.tensor([0, 1], dtype=torch.int32, device='cuda')
        pool = torch.zeros((2, 24, 64, 128), dtype=torch.float32, device='cuda')
        pool[1] = torch.from_numpy(initial).cuda()
        out = decode(*args_gpu, pool, slots, lengths).cpu().numpy().reshape(24, 64)
        actual_state = pool[1].cpu().numpy()
        assert torch.count_nonzero(pool[0]).item() == 0, 'sentinel overwritten'
        for name, actual, reference, native in (
                ('state', actual_state, state, fields['state_after'].reshape(24, 64, 128)),
                ('delta', out, expected, fields['delta'].reshape(24, 64))):
            assert np.isfinite(native).all(), 'native trace contains non-finite values'
            np.testing.assert_allclose(actual, reference, atol=2e-4, rtol=2e-4)
            diff = np.abs(actual.astype(np.float64) - native)
            count = int(np.count_nonzero(diff > 2e-4 + 2e-4*np.abs(native)))
            exceeded += count
            different += int(np.count_nonzero(actual.view('<u4') != native.view('<u4')))
            max_reference = max(max_reference, float(np.max(np.abs(actual-reference))))
            max_native = max(max_native, float(diff.max()))
            values += actual.size
            print(json.dumps(dict(position=pos, boundary=name, native_exceeded=count,
                                  max_native_abs=float(diff.max()))), flush=True)
        saved.append((out.tobytes(), actual_state.tobytes()))
    assert saved[:7] == saved[-7:], 'official same-input reset not bitwise'
    print(json.dumps(dict(positions=19, compared_values=values,
                          native_exceeded=exceeded, native_different=different,
                          max_reference_abs=max_reference, max_native_abs=max_native,
                          reset='bitwise', input_state_dtype='float32',
                          cumulative=False, resolved_config=False)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('gdp', 'recurrent', 'op', 'exe', 'checkpoint'):
        parser.add_argument(name)
    a = parser.parse_args()
    audit((a.gdp, a.recurrent, a.op), a.exe, a.checkpoint)
