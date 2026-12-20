"""Device intrinsic vs independent table oracle, with device-local source data."""
import argparse
from pathlib import Path
import struct
import subprocess
import numpy as np
from fp8_weights import levels, scaled, self_test
from experts import index, load
from prefix import unpack


def run(binary, x, s, valid=True):
    payload = struct.pack('=I', x.size) + x.astype('=f4').tobytes() + s.astype('=f4').tobytes()
    p = subprocess.run([binary], input=payload, capture_output=True, timeout=90)
    if not valid:
        assert p.returncode != 0 and not p.stdout, p.stderr
        return
    assert p.returncode == 0, p.stderr
    actual = np.frombuffer(p.stdout, dtype='=f4').reshape(x.shape)
    expected = scaled(x, s)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    return actual


def audit(binary, checkpoint):
    self_test()
    t = levels().astype(np.float32)
    mid = (t[:-1] + t[1:]) / 2
    values = np.concatenate((t, -t, mid, -mid,
        np.nextafter(mid, np.float32(-np.inf)), np.nextafter(mid, np.float32(np.inf)),
        [-1e9, 1e9, -0., 0.])).astype(np.float32)
    values = np.pad(values, (0, (-values.size) % 32)).reshape(-1, 32)
    s = np.ones((values.shape[0], 1), dtype=np.float32)
    run(binary, values, s)
    # Exercise non-unit scales; an implementation that ignores scales must fail.
    s = np.exp2(np.arange(values.shape[0]) % 17 - 8).astype(np.float32)[:, None]
    run(binary, values * s, s)
    invalid = 0
    for bad in (0., -1., 3., np.nan, np.inf):
        run(binary, np.ones((1, 32)), np.array([[bad]]), valid=False)
        invalid += 1
    run(binary, np.full((1, 32), np.nan), np.ones((1, 1)), valid=False)
    w = index(Path(checkpoint))
    for part in ('w1', 'w2'):
        name = f'layers.5.shared_experts.{part}.weight'
        x = unpack(load(w, name))
        s = load(w, name.replace('.weight', '.qscale_weight'))
        actual = run(binary, x, s)
        again = run(binary, x, s)
        np.testing.assert_array_equal(actual.view(np.uint32), again.view(np.uint32))
        assert np.any(actual != x), 'BF16 bypass counterexample missing'
        print(f'PASS CUDA FP8 {part} values={x.size} bitwise=exact replay=exact', flush=True)
    print(f'PASS CUDA FP8 boundaries={values.size} scale_sets=2 invalid={invalid+1}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('binary')
    p.add_argument('checkpoint')
    a = p.parse_args()
    audit(a.binary, a.checkpoint)
