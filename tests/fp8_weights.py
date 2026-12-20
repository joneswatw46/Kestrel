"""Independent E4M3FN weight-rounding oracle; no converted checkpoint is written."""
import argparse
from pathlib import Path
import json

import numpy as np
from experts import index, load
from prefix import unpack


def levels():
    code = np.arange(127, dtype=np.int32)
    exponent, fraction = code >> 3, code & 7
    return np.where(exponent == 0, fraction * 2.**-9,
                    (1 + fraction / 8.) * np.exp2(exponent - 7))


def round_e4m3(x):
    """Finite saturation, nearest even, signed zero preserved."""
    if not np.isfinite(x).all():
        raise ValueError("nonfinite FP8 input")
    table = levels()
    value = np.minimum(np.abs(x), 448.)
    hi = np.minimum(np.searchsorted(table, value), 126)
    lo = np.maximum(hi - 1, 0)
    lower, upper = value - table[lo], table[hi] - value
    choose_lower = (lower < upper) | ((lower == upper) & ((lo & 1) == 0))
    return np.copysign(table[np.where(choose_lower, lo, hi)], x).astype(np.float32)


def scaled(weight, scale):
    if weight.ndim != 2 or weight.shape[1] % 32 or scale.shape != (weight.shape[0], weight.shape[1]//32):
        raise ValueError("invalid FP8 block geometry")
    mantissa, _ = np.frexp(scale)
    if not np.isfinite(scale).all() or np.any(scale <= 0) or np.any(mantissa != .5):
        raise ValueError("FP8 weight scale must be positive power of two")
    blocks = weight.astype(np.float32).reshape(*scale.shape, 32)
    return (round_e4m3(blocks / scale[..., None]) * scale[..., None]).reshape(weight.shape)


def self_test():
    table = levels()
    np.testing.assert_array_equal(round_e4m3(table), table)
    np.testing.assert_array_equal(round_e4m3(-table), -table)
    mid = (table[:-1] + table[1:]) / 2
    expected = table[np.arange(126) + (np.arange(126) & 1)]
    np.testing.assert_array_equal(round_e4m3(mid), expected)
    np.testing.assert_array_equal(round_e4m3(-mid), -expected)
    assert round_e4m3(np.array([-1e9, 1e9])).tolist() == [-448., 448.]
    assert np.signbit(round_e4m3(np.array([-0.])))[0]
    for bad in (0., -1., 3., np.nan, np.inf):
        try:
            scaled(np.ones((1,32)), np.array([[bad]]))
        except ValueError:
            continue
        raise AssertionError("invalid scale accepted")


def audit(checkpoint):
    self_test()
    w = index(Path(checkpoint))
    report = []
    for part in ("w1", "w2"):
        name = f"layers.5.shared_experts.{part}.weight"
        weight = unpack(load(w, name))
        scale = load(w, name.replace(".weight", ".qscale_weight"))
        actual = scaled(weight, scale)
        delta = np.abs(actual - weight)
        report.append({"matrix":part,"values":weight.size,"changed":int(np.count_nonzero(delta)),
                       "max_abs":float(delta.max()),"rms":float(np.sqrt(np.mean(delta**2)))})
    print("PASS FP8 weight reference boundaries=254 ties=252 invalid_scale=5 " + json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    options = parser.parse_args()
    audit(options.checkpoint)
