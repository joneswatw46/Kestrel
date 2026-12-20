"""Read-only convolve probe, with captured-input FP64 boundary references."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from prefix import tensors, sigmoid
from mixer_boundary import FIELDS, report


def audit(exe, checkpoint):
    seqs = [[1, 42, 42, 1001, 262143, 0, 17], [0, 42], [137, 8191, 65537]]
    args = []
    for seq in seqs + seqs[:1]:
        if args:
            args.append('reset')
        args.extend(map(str, seq))
    command = [exe, '--attention12', checkpoint, *args]
    with tempfile.TemporaryDirectory() as folder:
        mixer = str(Path(folder) / 'mixer')
        conv = str(Path(folder) / 'conv')
        normal = subprocess.check_output(command)
        observed = subprocess.check_output(command, env=dict(os.environ,
            KESTREL_MIXER_TRACE=mixer, KESTREL_CONV_TRACE=conv))
        assert normal == observed, 'diagnostic changed stdout'
        records = np.fromfile(mixer, '<f4').reshape(19, sum(n for _, n in FIELDS))
        probes = np.fromfile(conv, '<f4').reshape(19, 4, 16896)
    assert records[:7].tobytes() == records[-7:].tobytes(), 'mixer reset'
    assert probes[:7].tobytes() == probes[-7:].tobytes(), 'probe reset'
    w = tensors(Path(checkpoint))
    pos = 0
    for seq in seqs:
        histories = {}
        for _ in seq:
            offset, d = 0, {}
            for name, count in FIELDS:
                d[name] = records[pos, offset:offset+count]
                offset += count
            # This exact equality is mandatory before interpreting the replica.
            assert probes[pos, 3].tobytes() == d['convolve'].tobytes(), 'probe differs from original'
            rows = np.split(d['projection'].astype(np.float64), [3072, 12288])
            start = 0
            for name, row in zip(('q', 'k', 'v'), rows):
                end = start + len(row)
                h = histories.setdefault(name, np.zeros((len(row), 4)))
                h[:, :-1] = h[:, 1:].copy()
                h[:, -1] = row
                taps = w['layers.0.attention.' + name + '_conv1d.weight']
                expected = (h * taps).sum(axis=1)
                report(pos, name+'_tap_sum', expected, probes[pos, 0, start:end])
                # BF16 taps and FP32 raw history have <=32 product bits.
                # Evaluate one product+sum in FP64, then round at the native
                # FP32 accumulator boundary; keep this separate from the oracle.
                fused = (h[:, 3] * taps[:, 3]).astype(np.float32)
                unfused = fused.copy()
                for j in range(3):
                    fused = (h[:, j] * taps[:, j] + fused.astype(np.float64)).astype(np.float32)
                    product = (h[:, j] * taps[:, j]).astype(np.float32)
                    unfused = (product + unfused).astype(np.float32)
                report(pos, name+'_native_fma_sum', fused, probes[pos, 0, start:end])
                report(pos, name+'_native_unfused_sum', unfused, probes[pos, 0, start:end])
                # CUDA 13.2 Release PTX rounds history[0]*tap[0] first,
                # then fuses current*tap[3] into that rounded product.
                # This is distinct from the source-order hypothesis above.
                ptx = (h[:, 0] * taps[:, 0]).astype(np.float32)
                for j in (3, 1, 2):
                    ptx = (h[:, j] * taps[:, j] + ptx.astype(np.float64)).astype(np.float32)
                report(pos, name+'_ptx_fma_sum', ptx, probes[pos, 0, start:end])
                assert ptx.tobytes() == probes[pos, 0, start:end].tobytes(), \
                    f'PTX accumulation model differs: {name} position={pos}'
                captured_sum = probes[pos, 0, start:end].astype(np.float64)
                report(pos, name+'_silu', captured_sum * sigmoid(captured_sum),
                       probes[pos, 1, start:end])
                captured_silu = probes[pos, 1, start:end].astype(np.float64)
                if name != 'v':
                    scale = 1 / np.sqrt((captured_silu.reshape(-1, 128)**2).sum(axis=1) + 1e-6)
                    scale = np.repeat(scale, 128)
                else:
                    scale = np.ones(len(row))
                report(pos, name+'_norm_scale', scale, probes[pos, 2, start:end])
                captured_scale = probes[pos, 2, start:end].astype(np.float64)
                report(pos, name+'_norm_product', captured_silu * captured_scale,
                       probes[pos, 3, start:end])
                start = end
            pos += 1
    print(f'PASS convolve positions={pos} reset=exact probe=bit_exact stdout=unchanged cumulative=not_proven', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint')
    args = parser.parse_args()
    audit(args.exe, args.checkpoint)
