"""Independent official convolution/GDP state, driven by captured projections.

This isolates first-mixer state accumulation, not projection accuracy, later
layers, resolved runtime configuration, or full-model acceptance.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from gdp_convolve import load_update
from gdp_recurrence import checked, load_decode, RECURRENT_SHA256, OP_SHA256
from gdp_dispatch import SHA256
from mixer_boundary import FIELDS
from prefix import tensors


def recurrence(state, convolved, g, beta):
    q, k, v = np.split(convolved.astype(np.float64), [3072, 12288])
    q, k, v = q.reshape(24, 128), k.reshape(24, 3, 128), v.reshape(24, 3, 64)
    q /= np.sqrt(np.sum(q*q, axis=-1, keepdims=True) + 1e-6)
    k /= np.sqrt(np.sum(k*k, axis=-1, keepdims=True) + 1e-6)
    state = state * np.exp(g.astype(np.float64))[:, None, None]
    for u in range(3):
        prediction = np.sum(state * k[:, u, None, :], axis=-1)
        error = (v[:, u] - prediction) * beta[:, u, None]
        state += error[:, :, None] * k[:, u, None, :]
    return state, np.sum(state * q[:, None, :], axis=-1) / np.sqrt(128)


def official_sequence(paths, conv_source):
    """Load the pinned kernels once, with a fresh pair of state buffers per sequence."""
    for path, digest in zip(paths, (SHA256, RECURRENT_SHA256, OP_SHA256)):
        checked(path, digest)
    import torch
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    update, decode = load_update(conv_source, torch), load_decode(paths, torch)
    slots = torch.tensor([[1]], dtype=torch.int32, device='cuda')
    lengths = torch.tensor([0, 1], dtype=torch.int32, device='cuda')
    conv_slots = torch.zeros(1, dtype=torch.int32, device='cuda')

    def start(taps):
        wt = torch.from_numpy(taps).cuda()
        cache = torch.zeros((1, 16896, 3), dtype=torch.float32, device='cuda')
        pool = torch.zeros((2, 24, 64, 128), dtype=torch.float32, device='cuda')

        def step(x, g, beta):
            inp = torch.from_numpy(x).reshape(1, -1, 1).cuda()
            convolved = update(inp, cache, wt, activation=True,
                conv_state_indices=conv_slots, null_block_id=None,
                out=torch.empty_like(inp), enable_pdl=False)
            actual_conv = convolved.cpu().numpy().reshape(-1)
            assert np.array_equal(inp.cpu().numpy().reshape(-1), x)
            q, k, v = np.split(actual_conv, [3072, 12288])
            arrays = (q.reshape(24, 128), k.reshape(24, 3, 128),
                      v.reshape(24, 3, 64), g, beta)
            args_gpu = [torch.from_numpy(a.copy()).unsqueeze(0).cuda() for a in arrays]
            out = decode(*args_gpu, pool, slots, lengths).cpu().numpy().reshape(24, 64)
            assert torch.count_nonzero(pool[0]).item() == 0, 'sentinel overwritten'
            return (actual_conv, pool[1].cpu().numpy(), out,
                    cache.cpu().numpy().reshape(16896, 3))

        return step

    return start


def audit(paths, conv_source, exe, checkpoint):
    start = official_sequence(paths, conv_source)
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
    assert np.isfinite(records).all() and np.isfinite(probes).all()
    assert records[:7].tobytes() == records[-7:].tobytes(), 'native reset'
    weights = tensors(Path(checkpoint))
    taps = np.concatenate([weights['layers.0.attention.' + n + '_conv1d.weight']
                           for n in ('q', 'k', 'v')]).astype(np.float32)
    bias = weights['layers.0.attention.decay.dt_bias']
    alog = weights['layers.0.attention.decay.A_log']
    saved, rows = [], []
    pos = negatives = conv_negatives = values = 0
    negative_rows = []
    for seq in seqs + seqs[:1]:
        step = start(taps)
        history = np.zeros((16896, 3), dtype=np.float64)
        reference_state = np.zeros((24, 64, 128), dtype=np.float64)
        for token_pos, _ in enumerate(seq):
            fields, offset = {}, 0
            for name, count in FIELDS:
                fields[name] = records[pos, offset:offset+count]
                offset += count
            x = fields['projection'].copy()
            joined = np.column_stack((history, x.astype(np.float64)))
            total = np.sum(joined * taps.astype(np.float64), axis=-1)
            expected_conv = total / (1 + np.exp(-total))
            history = joined[:, 1:].copy()
            ab = fields['ab'].astype(np.float64)
            g = (-np.exp(alog) * np.logaddexp(0, ab[:24] + bias)).astype(np.float32)
            beta = (1 / (1 + np.exp(-ab[24:]))).astype(np.float32).reshape(24, 3)
            reference_state, expected = recurrence(reference_state, expected_conv, g, beta)
            actual_conv, actual_state, out, shifted = step(x, g, beta)
            assert np.array_equal(shifted, history)
            for name, actual, reference, native in (
                    ('convolve', actual_conv, expected_conv, probes[pos, 1]),
                    ('state', actual_state, reference_state, fields['state_after'].reshape(24, 64, 128)),
                    ('delta', out, expected, fields['delta'].reshape(24, 64))):
                assert np.isfinite(actual).all() and np.isfinite(reference).all()
                np.testing.assert_allclose(actual, reference, atol=2e-4, rtol=2e-4,
                                           err_msg=f'{name} position={pos}')
                diff = np.abs(actual.astype(np.float64) - native)
                rows.append(dict(position=pos, boundary=name, values=actual.size,
                    native_exceeded=int(np.count_nonzero(diff > 2e-4 + 2e-4*np.abs(native))),
                    native_different=int(np.count_nonzero(actual.view('<u4') != native.view('<u4'))),
                    max_reference_abs=float(np.max(np.abs(actual-reference))),
                    max_native_abs=float(diff.max())))
                values += actual.size
            if token_pos:
                _, wrong = recurrence(np.zeros_like(reference_state), expected_conv, g, beta)
                state_count = int(np.count_nonzero(
                    np.abs(expected-wrong) > 2e-4 + 2e-4*np.abs(expected)))
                negatives += bool(state_count)
                no_history = x.astype(np.float64) * taps[:, -1]
                no_history /= 1 + np.exp(-no_history)
                conv_count = int(np.count_nonzero(np.abs(expected_conv-no_history)
                    > 2e-4 + 2e-4*np.abs(expected_conv)))
                assert conv_count > 0, 'convolution history negative indistinguishable'
                conv_negatives += 1
                negative_rows.append(dict(position=pos, state_exceeded=state_count,
                    max_state_effect=float(np.max(np.abs(expected-wrong))),
                    convolution_exceeded=conv_count))
            saved.append((actual_conv.tobytes(), out.tobytes(), actual_state.tobytes()))
            pos += 1
    assert saved[:7] == saved[-7:], 'independent official reset not bitwise'
    print(json.dumps(dict(positions=pos, compared_values=values, rows=rows,
        state_negatives=negatives, convolution_negatives=conv_negatives,
        negative_rows=negative_rows, reset='bitwise', cache='exact',
        independent_conv_and_gdp_state=True, captured_projection_and_ab=True,
        full_prefix_acceptance=False, resolved_config=False)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('gdp', 'recurrent', 'op', 'conv', 'exe', 'checkpoint'):
        parser.add_argument(name)
    a = parser.parse_args()
    audit((a.gdp, a.recurrent, a.op), a.conv, a.exe, a.checkpoint)
