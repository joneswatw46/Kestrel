"""One-shot official MoE internal dump. Does not run the trunk or write logits.

Given official weights, a layer, a 3x3072 shortcut residual, and a 3x3072
mixer-after residual, write the same KESTREL_NATIVE_DUMP MoE internal files
as the GPU serial window. Uses MoE7 / scaled() math. Native official shared
experts stay restored BF16 (rounding=False).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from experts import load
from moe7_ref import MoE7
from prefix import rms, sigmoid, unpack
from shared_fp8 import activation


NANO = {
    "E": 3072,
    "n_expert": 512,
    "n_used": 10,
    "n_latent": 768,
    "n_ff_exp": 4096,
    "routed_scale": 3.16,
    "streams": 3,
}

FILES = (
    ("xr", (NANO["E"],), 12288),
    ("rlog", (NANO["n_expert"],), 2048),
    ("rw", (NANO["n_used"],), 40),
    ("lat", (NANO["n_latent"],), 3072),
    ("w1", (NANO["n_used"], NANO["n_ff_exp"]), 163840),
    ("act", (NANO["n_used"], NANO["n_ff_exp"]), 163840),
    ("w2", (NANO["n_used"], NANO["n_latent"]), 30720),
    ("ex", (NANO["n_used"], NANO["n_latent"]), 30720),
    ("latn", (NANO["n_latent"],), 3072),
    ("routed", (NANO["E"],), 12288),
    ("xf", (NANO["E"],), 12288),
    ("ffh", (NANO["n_ff_exp"],), 16384),
    ("sh", (NANO["E"],), 12288),
)


def filename(token, layer, tag):
    return f"t{int(token)}_moe{int(layer)}_{tag}.f32"


def load_residual(path):
    path = Path(path)
    if path.suffix == ".npy":
        state = np.load(path)
    else:
        raw = np.fromfile(path, dtype="<f4")
        if raw.size != NANO["streams"] * NANO["E"]:
            raise ValueError(f"{path} is {raw.size} FP32 values, expected {NANO['streams'] * NANO['E']}")
        state = raw.reshape(NANO["streams"], NANO["E"])
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (NANO["streams"], NANO["E"]):
        raise ValueError(f"{path} shape {state.shape} is not {(NANO['streams'], NANO['E'])}")
    if not np.isfinite(state).all():
        raise ValueError(f"{path} has nonfinite residual values")
    return state


def write_f32(path, values, shape, nbytes):
    arr = np.asarray(values, dtype=np.float32).reshape(shape)
    if arr.size * 4 != nbytes:
        raise ValueError(f"{path.name} is {arr.size * 4} bytes, expected {nbytes}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{path.name} has nonfinite values")
    arr.astype("<f4").tofile(path)
    if path.stat().st_size != nbytes:
        path.unlink(missing_ok=True)
        raise ValueError(f"{path.name} wrote a short file")


def shared_internals(moe, after, rounding=False):
    """Shared MLP internals. Native official uses restored BF16 / scaled() and rounding=False."""
    layer = moe.layer
    reader = sigmoid(unpack(load(moe.data, f"layers.{layer}.ffn_connection.reader.read_logit")))
    norm = unpack(load(moe.data, f"layers.{layer}.ffn_norm.weight"))
    xf = (rms(reader @ after, moe.eps) * norm).astype(np.float32).astype(np.float64)
    ffh = moe.quant[0] @ (activation(xf) if rounding else xf)
    ffh = (np.maximum(16 * np.tanh(ffh / 16), 0) ** 2).astype(np.float32).astype(np.float64)
    sh = moe.quant[1] @ (activation(ffh) if rounding else ffh)
    return xf, ffh, sh


def internals(moe, shortcut, after, rounding=False):
    x, ids, weights = moe.route(shortcut)
    rlog = moe.gate @ x
    lat = moe.down @ x
    w1_rows = []
    act_rows = []
    rows = []
    for expert in ids:
        prefix = f"layers.{moe.layer}.experts.{int(expert)}."
        w1 = moe.weight(prefix + "w1.weight") @ lat
        hidden = np.maximum(16 * np.tanh(w1 / 16), 0) ** 2
        w1_rows.append(w1)
        act_rows.append(hidden)
        rows.append(moe.weight(prefix + "w2.weight") @ hidden)
    expert_rows = np.stack(rows)
    w1_mat = np.stack(w1_rows)
    act_mat = np.stack(act_rows)
    latn = rms(weights @ expert_rows, moe.eps) * moe.norm
    routed = moe.up @ latn
    xf, ffh, sh = shared_internals(moe, after, rounding=rounding)
    return {
        "xr": x,
        "rlog": rlog,
        "rw": weights,
        "lat": lat,
        "w1": w1_mat,
        "act": act_mat,
        "w2": expert_rows,
        "ex": expert_rows,
        "latn": latn,
        "routed": routed,
        "xf": xf,
        "ffh": ffh,
        "sh": sh,
        "ids": np.asarray(ids, dtype=np.int32),
    }


def dump_moe(root, layer, token, shortcut, after, out_dir, rounding=False, eps=None):
    root = Path(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if eps is None:
        params = json.loads((root / "params.json").read_text())
        eps = params["norm_eps"]
    moe = MoE7(root, layer, eps)
    tensors = internals(moe, shortcut, after, rounding=rounding)
    written = []
    for tag, shape, nbytes in FILES:
        path = out_dir / filename(token, layer, tag)
        write_f32(path, tensors[tag], shape, nbytes)
        written.append(path)
    return written


def self_test():
    assert [nbytes for _, _, nbytes in FILES] == [
        12288, 2048, 40, 3072, 163840, 163840, 30720, 30720, 3072, 12288, 12288, 16384, 12288
    ]
    assert filename(0, 32, "xr") == "t0_moe32_xr.f32"
    assert filename(0, 32, "w1") == "t0_moe32_w1.f32"
    assert filename(0, 32, "act") == "t0_moe32_act.f32"
    assert filename(1, 32, "w2") == "t1_moe32_w2.f32"
    assert filename(1, 32, "sh") == "t1_moe32_sh.f32"
    assert NANO["E"] * 4 == 12288
    assert NANO["n_used"] * NANO["n_latent"] * 4 == 30720
    assert NANO["n_used"] * NANO["n_ff_exp"] * 4 == 163840
    print("PASS moe_internal_dump contract names and Nano byte sizes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path, help="official weights directory")
    parser.add_argument("--layer", type=int, default=32)
    parser.add_argument("--token", type=int, default=0)
    parser.add_argument("--shortcut", type=Path, help="3x3072 shortcut residual (.f32 or .npy)")
    parser.add_argument("--after", type=Path, help="3x3072 mixer-after residual (.f32 or .npy)")
    parser.add_argument("--out", type=Path, help="dump directory")
    parser.add_argument("--rounding", action="store_true", help="apply shared FP8 activation rounding")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.checkpoint or not args.shortcut or not args.after or not args.out:
        parser.error("checkpoint, --shortcut, --after, and --out are required unless --self-test")
    dump_moe(
        args.checkpoint,
        args.layer,
        args.token,
        load_residual(args.shortcut),
        load_residual(args.after),
        args.out,
        rounding=args.rounding,
    )


if __name__ == "__main__":
    main()
