"""Independent normal-power table oracle for Basalt reference dynamic FP8 rows.

This tests a reference contract, not official GEMM execution equivalence.
"""
import argparse
import struct
import subprocess
import numpy as np
from fp8_weights import round_e4m3


def reference(x):
    ratio = np.max(np.abs(x), axis=1) / np.float32(448)
    # Enumerate representable normal powers rather than reuse exponent-bit rounding.
    powers = np.exp2(np.arange(-126, 128, dtype=np.float64)).astype(np.float32)
    scale = powers[np.searchsorted(powers, ratio)]
    scale[ratio == 0] = 0
    normalized = np.zeros_like(x)
    np.divide(x, scale[:, None], out=normalized, where=scale[:, None] != 0)
    normalized = np.copysign(normalized, x)
    return scale, round_e4m3(normalized) * scale[:, None]


def audit(binary):
    rng = np.random.default_rng(20261220)
    x = np.ldexp(rng.uniform(-1, 1, (4096, 32)).astype(np.float32),
                 rng.integers(-149, 128, (4096, 1))).astype(np.float32)
    threshold = np.ldexp(np.full(239, 448, dtype=np.float32), np.arange(-120, 119))
    edge = np.stack((np.nextafter(threshold, np.float32(0)), threshold,
                     np.nextafter(threshold, np.float32(np.inf)))).ravel()
    edge = np.repeat(edge[:, None], 32, axis=1)
    special = np.zeros((4, 32), dtype=np.float32)
    special[0] = -0.
    special[1] = np.nextafter(np.float32(0), np.float32(1))
    special[2] = np.finfo(np.float32).max
    special[3, ::2] = -np.finfo(np.float32).max
    x = np.concatenate((x, edge, special))
    scale, expected = reference(x)
    payload = struct.pack('=I', x.size) + x.astype('=f4').tobytes()
    outputs = []
    for _ in range(2):
        p = subprocess.run([binary, '--dynamic'], input=payload, capture_output=True, timeout=90)
        assert p.returncode == 0, p.stderr
        actual = np.frombuffer(p.stdout, dtype='=f4')
        np.testing.assert_array_equal(actual[:scale.size].view(np.uint32), scale.view(np.uint32))
        np.testing.assert_array_equal(actual[scale.size:].view(np.uint32), expected.ravel().view(np.uint32))
        outputs.append(p.stdout)
    assert outputs[0] == outputs[1]
    # Falsify using one global scale or skipping dynamic rounding.
    assert np.any(expected != x)
    # Evaluate the deliberately wrong control in FP64 so its tiny ratios do not
    # underflow before the explicit E4M3 rounding being tested.
    wrong = (round_e4m3(x.astype(np.float64) / float(np.max(scale))).astype(np.float64)
             * float(np.max(scale))).astype(np.float32)
    assert np.any(wrong != expected)
    print(f'PASS dynamic FP8 groups={x.shape[0]} values={x.size} scales=bitwise values=bitwise replay=exact counterexamples=2')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('binary')
    audit(p.parse_args().binary)
