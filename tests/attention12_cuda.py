"""Local attention12 oracle on captured CUDA inputs; not cumulative equivalence."""
import argparse
import subprocess
import numpy as np
from attention12_ref import Attention12


def audit(exe, checkpoint):
    oracle = Attention12(checkpoint)
    sequences = [[1,42,42,1001,262143,0,17], [0,42], [137,8191,65537]]
    args = []
    for seq in sequences + sequences[:1]:
        if args:
            args.append('reset')
        args.extend(map(str, seq))
    trace = np.frombuffer(subprocess.check_output([exe, '--attention12', checkpoint, *args]), '<f4').reshape(19,45,3072)
    assert trace[:7].tobytes() == trace[-7:].tobytes()
    pos, maximum = 0, 0.
    controls = [0,0,0]
    for seq in sequences:
        keys, values = [], []
        raw, rounding = ([], []), ([], [])
        for _ in seq:
            before = trace[pos,-6:-3].astype(np.float64)
            actual = trace[pos,-3:]
            expected = oracle.step(before, keys, values)
            np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4,
                                       err_msg=f'captured-input attention12 position={pos}')
            assert np.isfinite(actual).all() and np.isfinite(expected).all()
            maximum = max(maximum, float(np.max(np.abs(actual-expected))))
            wrong = [oracle.step(before, *raw, raw=True),
                     oracle.step(before, *rounding, rounding=False),
                     oracle.step(before, [], [])]
            for j, result in enumerate(wrong):
                controls[j] += not np.allclose(expected, result, atol=2e-4, rtol=2e-4)
            pos += 1
    assert all(controls), controls
    print(f'PASS attention12 captured_input values={pos*9216} reset=exact controls={controls} max_abs={maximum:.9g} cumulative=not_proven', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('exe')
    p.add_argument('checkpoint')
    a = p.parse_args()
    audit(a.exe, a.checkpoint)
