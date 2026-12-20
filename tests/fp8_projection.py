"""Device-local official attention projections vs table rounding and FP64 dot.

No converted checkpoint or model output is saved. This is an operator oracle,
not a validation of complete attention or FP8 Tensor Core accumulation.
"""
import argparse
from pathlib import Path
import struct
import subprocess

import numpy as np
from experts import index, load
from prefix import unpack
from fp8_weights import scaled
from fp8_activation import reference as dynamic


def payload(w, s, x):
    return (struct.pack('=I', w.size) + w.astype('=f4').tobytes()
            + s.astype('=f4').tobytes() + x.astype('=f4').tobytes())


def run(binary, w, s, x):
    p = subprocess.run([binary, '--project', str(w.shape[1])],
                       input=payload(w, s, x), capture_output=True, timeout=90)
    if p.returncode:
        raise ValueError(p.stderr.decode())
    y = np.frombuffer(p.stdout, '=f4')
    assert y.shape == (w.shape[0],) and np.isfinite(y).all()
    return y


def invalid(binary):
    w = np.ones((2, 32), dtype=np.float32)
    s, x = np.ones((2, 1), dtype=np.float32), np.ones(32, dtype=np.float32)
    body = payload(w, s, x)
    cases = [(['--project', c], body) for c in
             ('0', '-32', '31', '32x', '4294967296', '16777248', '96')]
    cases += [(['--project', '32'], b) for b in
              (body[:-1], body + b'x', payload(w, s, x * np.nan),
               payload(w, s * 3, x), payload(w, -s, x), payload(w * np.inf, s, x))]
    for args, b in cases:
        p = subprocess.run([binary, *args], input=b, capture_output=True, timeout=15)
        assert p.returncode == 1 and not p.stdout, (args, p.stderr)
    return len(cases)


def audit(binary, checkpoint):
    bad = invalid(binary)
    data = index(Path(checkpoint))
    # Fixed inputs, independent of device output; rows span distinct group scales.
    rng = np.random.default_rng(37005)
    total, controls = 0, np.zeros(3, dtype=int)
    for part in ('wq', 'wk', 'wv', 'wo'):
        name = f'layers.5.attention.{part}'
        w = unpack(load(data, name + '.weight'))
        s = load(data, name + '.qscale_weight')
        quant = scaled(w, s).astype(np.float64)
        cols = w.shape[1]
        x = (rng.standard_normal(cols) * np.repeat(
            np.exp2(np.arange(cols // 32) % 13 - 6), 32)).astype(np.float32)
        maximum = 0.
        for vector in (x, -x, np.zeros(cols, dtype=np.float32)):
            qx = dynamic(vector.reshape(-1, 32))[1].reshape(-1).astype(np.float64)
            expected = quant @ qx
            actual = run(binary, w, s, vector)
            np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)
            np.testing.assert_array_equal(actual.view(np.uint32),
                                          run(binary, w, s, vector).view(np.uint32))
            maximum = max(maximum, float(np.max(np.abs(actual - expected))))
            if np.any(vector):
                wrong = (w @ qx, quant @ vector.astype(np.float64),
                         scaled(w, s[:, ::-1].copy()).astype(np.float64) @ qx)
                for i, y in enumerate(wrong):
                    controls[i] += not np.allclose(expected, y, atol=2e-4, rtol=2e-4)
            total += actual.size
        print(f'PASS FP8 projection {part} shape={w.shape} cases=3 replay=exact max_abs={maximum:.9g}', flush=True)
    assert np.all(controls == 8), controls
    print(f'PASS FP8 projections values={total} controls={controls.tolist()} invalid={bad} full_attention=not_tested')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('binary')
    parser.add_argument('checkpoint')
    args = parser.parse_args()
    audit(args.binary, args.checkpoint)
