"""Same-input checkpoint convolution audit; dtype variants are measurements only.

Captured native projections isolate convolution from projection/recurrent errors.
They cannot serve as an independent full-prefix acceptance oracle.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from gdp_convolve import load_update
from prefix import tensors


FIELDS = [('reader', 3072), ('projection', 16896), ('gate', 1536),
          ('ab', 96), ('convolve', 16896), ('state_before', 196608),
          ('state_after', 196608), ('delta', 1536), ('gate_norm', 1536),
          ('output', 3072)]


def audit(source, exe, checkpoint):
    import torch
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    update = load_update(source, torch)
    seqs = [[1, 42, 42, 1001, 262143, 0, 17], [0, 42], [137, 8191, 65537]]
    args = []
    for seq in seqs + seqs[:1]:
        if args:
            args.append('reset')
        args.extend(map(str, seq))
    with tempfile.TemporaryDirectory() as folder:
        mixer, conv = (str(Path(folder) / n) for n in ('mixer', 'conv'))
        command = [exe, '--attention12', checkpoint, *args]
        clean_env = {k: v for k, v in os.environ.items()
                     if k not in ('KESTREL_MIXER_TRACE', 'KESTREL_CONV_TRACE')}
        normal = subprocess.check_output(command, env=clean_env)
        observed = subprocess.check_output(command, env=dict(clean_env,
            KESTREL_MIXER_TRACE=mixer, KESTREL_CONV_TRACE=conv))
        assert normal == observed, 'capture changes stdout'
        records = np.fromfile(mixer, '<f4').reshape(19, sum(n for _, n in FIELDS))
        probes = np.fromfile(conv, '<f4').reshape(19, 4, 16896)
    assert records[:7].tobytes() == records[-7:].tobytes(), 'native reset'
    assert probes[:7].tobytes() == probes[-7:].tobytes(), 'probe reset'
    projection = records[:, 3072:3072+16896].copy()
    weights = tensors(Path(checkpoint))
    taps = np.concatenate([weights['layers.0.attention.' + n + '_conv1d.weight']
                           for n in ('q', 'k', 'v')]).astype(np.float32)
    rows = []
    for input_dtype in (torch.float32, torch.bfloat16):
        for cache_dtype in (torch.float32, torch.bfloat16):
            for silu in (False, True):
                stats = dict(input_dtype=str(input_dtype), cache_dtype=str(cache_dtype),
                             silu=silu, values=0, reference_exceeded=0,
                             native_exceeded=0, native_different=0,
                             missing_wrapper_cast_exceeded=0,
                             max_reference_abs=0.0, max_native_abs=0.0,
                             negative_controls=0)
                saved = []
                pos = 0
                for seq in seqs + seqs[:1]:
                    state = torch.zeros((1, 16896, 3), dtype=cache_dtype, device='cuda')
                    history = np.zeros((16896, 3), dtype=np.float64)
                    for _ in seq:
                        x = torch.from_numpy(projection[pos].copy()).to(input_dtype).reshape(1, -1, 1)
                        uncast = x.double().numpy().reshape(-1)
                        # Official wrapper casts current x to cache dtype BEFORE
                        # convolution, independently of the caller's out dtype.
                        current = x.to(cache_dtype).double().numpy().reshape(-1)
                        joined = np.column_stack((history, current))
                        total = (joined * taps.astype(np.float64)).sum(axis=1)
                        expected = total / (1 + np.exp(-total)) if silu else total
                        expected = torch.from_numpy(expected).to(input_dtype).float().numpy()
                        inp = x.cuda()
                        result = update(inp, state, torch.from_numpy(taps).to(input_dtype).cuda(),
                            activation=silu, conv_state_indices=torch.zeros(1, dtype=torch.int32, device='cuda'),
                            null_block_id=None, out=torch.empty_like(inp), enable_pdl=False)
                        actual = result.float().cpu().numpy().reshape(-1)
                        assert np.isfinite(actual).all()
                        assert torch.equal(inp.cpu(), x), 'input changed'
                        history = torch.from_numpy(joined[:, 1:].copy()).to(cache_dtype).double().numpy()
                        assert np.array_equal(state.double().cpu().numpy().reshape(16896, 3), history), 'cache shift'
                        native = probes[pos, int(silu)]
                        diff = np.abs(actual.astype(np.float64) - expected)
                        ndiff = np.abs(actual.astype(np.float64) - native)
                        exceeded = int(np.count_nonzero(diff > 2e-4 + 2e-4 * np.abs(expected)))
                        assert exceeded == 0, 'official convolution exceeds dtype-aware reference threshold'
                        wrong_total = (np.column_stack((joined[:, :-1], uncast)) * taps.astype(np.float64)).sum(axis=1)
                        wrong_cast = wrong_total / (1 + np.exp(-wrong_total)) if silu else wrong_total
                        wrong_cast = torch.from_numpy(wrong_cast).to(input_dtype).float().numpy()
                        stats['missing_wrapper_cast_exceeded'] += int(np.count_nonzero(
                            np.abs(actual - wrong_cast) > 2e-4 + 2e-4*np.abs(wrong_cast)))
                        stats['reference_exceeded'] += exceeded
                        stats['native_exceeded'] += int(np.count_nonzero(ndiff > 2e-4 + 2e-4 * np.abs(native)))
                        stats['native_different'] += int(np.count_nonzero(actual.view('<u4') != native.view('<u4')))
                        stats['max_reference_abs'] = max(stats['max_reference_abs'], float(diff.max()))
                        stats['max_native_abs'] = max(stats['max_native_abs'], float(ndiff.max()))
                        stats['values'] += len(actual)
                        # Missing history is distinguishable after the first token.
                        if len(saved) and len(seq) > 1 and pos not in (0, 7, 9, 12):
                            wrong = current * taps[:, -1]
                            if silu:
                                wrong = wrong / (1 + np.exp(-wrong))
                            assert np.any(np.abs(expected - wrong) > 2e-4 + 2e-4*np.abs(expected))
                            stats['negative_controls'] += 1
                        saved.append(actual.copy())
                        pos += 1
                assert np.stack(saved[:7]).tobytes() == np.stack(saved[-7:]).tobytes(), 'official reset'
                rows.append(stats)
    print(json.dumps(dict(rows=rows, reset='bit_exact', cache='exact',
                         native_stdout='unchanged', pdl=False,
                         full_prefix_acceptance='not_tested', resolved_config='not_tested'), sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('exe')
    parser.add_argument('checkpoint')
    a = parser.parse_args()
    audit(a.source, a.exe, a.checkpoint)
