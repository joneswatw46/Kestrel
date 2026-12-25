#!/usr/bin/env python3
"""CPU checks for the official Muse NVFP4 native loader gates."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

from test_muse_nvfp4 import write_muse_fixture  # noqa: E402
from text.plan import PlanError, ensure_startup_plan  # noqa: E402

NATIVE = Path(sys.argv[1]).resolve()


def run_native(model: Path, cache: Path | None = None):
    args = [NATIVE, str(model)]
    if cache is not None:
        args.append(str(cache))
    return subprocess.run(args, text=True, capture_output=True)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        muse = base / "muse"
        write_muse_fixture(muse)
        dest = ensure_startup_plan(muse, pin_official=False)
        kir = json.loads((dest / "model.kir").read_text())
        rec = kir["tensors"]["lm_head.weight"]
        if rec["shape"][0] != 128 or rec["dtype"] != "U8":
            raise SystemExit(f"KIR must keep live lm_head identity: {rec}")
        opened = run_native(muse)
        if opened.returncode != 0:
            raise SystemExit(f"native loader must bind the fixture: {opened.stdout}{opened.stderr}")

        missing = base / "missing"
        write_muse_fixture(missing)
        (missing / "model-00005-of-00005.safetensors").unlink()
        try:
            ensure_startup_plan(missing, pin_official=False)
        except PlanError as exc:
            if "missing official Muse NVFP4 file" not in str(exc):
                raise SystemExit(f"missing file: {exc}")
        else:
            raise SystemExit("missing official file must fail before GPU")
        gone = run_native(missing)
        if gone.returncode == 0:
            raise SystemExit("native loader must reject a directory with a missing shard")

        scales = base / "scales"
        write_muse_fixture(scales)
        shard = scales / "model-00001-of-00005.safetensors"
        raw = bytearray(shard.read_bytes())
        header_n = struct.unpack_from("<Q", raw, 0)[0]
        header = json.loads(raw[8:8 + header_n])
        rec = header["model.language_model.layers.0.self_attn.k_proj.weight_scale_2"]
        start = 8 + header_n + rec["data_offsets"][0]
        raw[start:start + 4] = struct.pack("<f", 2.0)
        shard.write_bytes(raw)
        ensure_startup_plan(scales, pin_official=False)
        bad = run_native(scales)
        if bad.returncode == 0 or "different tensor scales" not in (bad.stdout + bad.stderr):
            raise SystemExit(f"stacked attention scales must match: {bad.stdout}{bad.stderr}")

        inputs = base / "inputs"
        write_muse_fixture(inputs)
        shard = inputs / "model-00001-of-00005.safetensors"
        raw = bytearray(shard.read_bytes())
        header_n = struct.unpack_from("<Q", raw, 0)[0]
        header = json.loads(raw[8:8 + header_n])
        rec = header["model.language_model.layers.0.mlp.up_proj.input_scale"]
        start = 8 + header_n + rec["data_offsets"][0]
        raw[start:start + 4] = struct.pack("<f", 2.0)
        shard.write_bytes(raw)
        ensure_startup_plan(inputs, pin_official=False)
        bad = run_native(inputs)
        if bad.returncode == 0 or "input scales differ" not in (bad.stdout + bad.stderr):
            raise SystemExit(f"MLP gate/up input scales must match: {bad.stdout}{bad.stderr}")

    print("muse-native cpu checks passed")


if __name__ == "__main__":
    main()
