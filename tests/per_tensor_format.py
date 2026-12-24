#!/usr/bin/env python3
"""CPU checks for per-tensor mixed formats and the implemented-format gate."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

import fixture  # noqa: E402
import layout as layout_id  # noqa: E402
import weights as w  # noqa: E402
from text.official import OFFICIAL  # noqa: E402
from text.plan import PlanError, digest, encode, verify_startup_plan, write_fixture_plan  # noqa: E402

INSPECT = Path(sys.argv[1]).resolve()
LAUNCH = Path(sys.argv[2]).resolve()
BUILD = INSPECT.parent


def write_official_stub(root: Path) -> None:
    root.mkdir()
    for name in OFFICIAL:
        (root / name).write_bytes(b"fixture-" + name.encode())


def rewrite_plan(root: Path, kir: dict, plan: dict) -> None:
    kir_raw = encode(kir)
    (root / "model.kir").write_bytes(kir_raw)
    lock = json.loads((root / "model.lock").read_text())
    lock["ir_sha256"] = digest(kir_raw)
    lock_raw = encode(lock)
    (root / "model.lock").write_bytes(lock_raw)
    plan["layout"] = kir["layout"]
    plan["layout_id"] = kir["layout_id"]
    plan["lock_sha256"] = digest(lock_raw)
    if "defaults" in plan:
        plan["defaults"] = layout_id.make_kplan_defaults(plan)
    (root / "execution.kplan").write_bytes(encode(plan))


def expect_verify_fail(root: Path, needle: str, label: str) -> None:
    try:
        verify_startup_plan(root, pin_official=False)
    except PlanError as exc:
        if needle not in str(exc):
            raise SystemExit(f"{label}: {exc}")
    else:
        raise SystemExit(f"{label}: verify unexpectedly succeeded")
    launched = subprocess.run(
        [LAUNCH, "--model-dir", str(root), "--mock-engine", "--check"],
        text=True, capture_output=True)
    if launched.returncode == 0 or needle not in (launched.stderr + launched.stdout):
        raise SystemExit(f"{label} launcher: {launched}")


def main() -> None:
    official_tensors = layout_id.official_fixture_tensors()
    formats = {row["format"] for row in official_tensors.values()}
    if formats != set(layout_id.IMPLEMENTED_FORMATS):
        raise SystemExit(f"official fixture must inventory mixed implemented formats: {formats}")
    if official_tensors["layers.0.experts.0.w1.weight"]["format"] != "MXFP4-E2M1":
        raise SystemExit("official experts must stay MXFP4-E2M1")
    if official_tensors["layers.1.attention.wq.weight"]["format"] != "BF16+FP8-qscale":
        raise SystemExit("official projections must stay BF16+FP8-qscale")
    if official_tensors["output.weight"]["format"] != "BF16":
        raise SystemExit("official head must stay BF16")

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        stub = base / "official"
        write_official_stub(stub)
        write_fixture_plan(stub)
        verify_startup_plan(stub, pin_official=False)
        kir = json.loads((stub / "model.kir").read_text())
        plan = json.loads((stub / "execution.kplan").read_text())
        layout_id.require_tensor_formats(kir, plan)
        defaults = layout_id.read_kplan_defaults(plan)
        if defaults["kernel"] != "kestrel-basalt/mistral5/bf16-mxfp4":
            raise SystemExit("startup must read the native mixed kernel default")
        if defaults["rewrite"] != "none" or "mxfp8" in defaults["kernel"]:
            raise SystemExit("kplan defaults must keep native values and refuse MXFP8")
        recorded = {row["format"] for row in kir["tensors"].values()}
        if recorded != set(layout_id.IMPLEMENTED_FORMATS):
            raise SystemExit(f"fixture KIR must record mixed per-tensor formats: {recorded}")

        kir = json.loads((stub / "model.kir").read_text())
        plan = json.loads((stub / "execution.kplan").read_text())
        name = "layers.0.experts.0.w1.weight"
        kir["tensors"][name]["format"] = "NVFP4"
        kir["tensors"][name]["encoding"] = "NVFP4"
        kir["layout"]["tensor_formats"][name]["format"] = "NVFP4"
        kir["layout"]["formats"] = sorted(
            {row["format"] for row in kir["tensors"].values()})
        kir["layout_id"] = layout_id.layout_id(kir["layout"])
        rewrite_plan(stub, kir, plan)
        expect_verify_fail(stub, "unknown format", "NVFP4 tensor must reject the whole checkpoint")

        write_fixture_plan(stub)
        kir = json.loads((stub / "model.kir").read_text())
        plan = json.loads((stub / "execution.kplan").read_text())
        name = "layers.0.experts.0.w2.weight"
        kir["tensors"][name]["format"] = "EXL3"
        kir["layout"]["tensor_formats"][name]["format"] = "EXL3"
        kir["layout"]["formats"] = sorted(
            {row["format"] for row in kir["tensors"].values()})
        kir["layout_id"] = layout_id.layout_id(kir["layout"])
        rewrite_plan(stub, kir, plan)
        expect_verify_fail(stub, "unknown format", "EXL3 tensor must reject the whole checkpoint")

        write_fixture_plan(stub)
        kir = json.loads((stub / "model.kir").read_text())
        plan = json.loads((stub / "execution.kplan").read_text())
        name = "layers.1.attention.wq.weight"
        kir["tensors"][name]["format"] = "MXFP8"
        kir["layout"]["tensor_formats"][name]["format"] = "MXFP8"
        kir["layout"]["formats"] = sorted(
            {row["format"] for row in kir["tensors"].values()})
        kir["layout_id"] = layout_id.layout_id(kir["layout"])
        rewrite_plan(stub, kir, plan)
        expect_verify_fail(stub, "unknown format", "MXFP8 rewrite format must reject the checkpoint")

        write_fixture_plan(stub)
        kir = json.loads((stub / "model.kir").read_text())
        plan = json.loads((stub / "execution.kplan").read_text())
        name = "layers.0.experts.0.w1.weight"
        kir["tensors"][name]["layout_path"] = "mxfp4-adjacent-sidecar-high-nibble"
        kir["tensors"][name]["layout"]["nibble_pairing"] = "high-nibble-even"
        kir["layout"]["tensor_formats"][name]["layout_path"] = "mxfp4-adjacent-sidecar-high-nibble"
        kir["layout"]["tensor_formats"][name]["layout"]["nibble_pairing"] = "high-nibble-even"
        kir["layout_id"] = layout_id.layout_id(kir["layout"])
        rewrite_plan(stub, kir, plan)
        expect_verify_fail(stub, "layout path",
                           "same MXFP4 name with a different per-tensor layout path must fail")

        write_fixture_plan(stub)
        kir = json.loads((stub / "model.kir").read_text())
        plan = json.loads((stub / "execution.kplan").read_text())
        kir["tensors"] = {}
        kir_raw = encode(kir)
        (stub / "model.kir").write_bytes(kir_raw)
        lock = json.loads((stub / "model.lock").read_text())
        lock["ir_sha256"] = digest(kir_raw)
        lock_raw = encode(lock)
        (stub / "model.lock").write_bytes(lock_raw)
        plan["lock_sha256"] = digest(lock_raw)
        (stub / "execution.kplan").write_bytes(encode(plan))
        expect_verify_fail(stub, "per-tensor formats", "empty tensor inventory must fail the format gate")

        write_fixture_plan(stub)
        kir = json.loads((stub / "model.kir").read_text())
        plan = json.loads((stub / "execution.kplan").read_text())
        kir["layout"]["mixed"] = False
        kir["layout_id"] = layout_id.layout_id(kir["layout"])
        rewrite_plan(stub, kir, plan)
        expect_verify_fail(stub, "mixed flag",
                           "multi-format inventory with mixed=false must fail the format gate")

        write_fixture_plan(stub)
        kir = json.loads((stub / "model.kir").read_text())
        plan = json.loads((stub / "execution.kplan").read_text())
        kir["layout"]["formats"] = ["BF16", "BF16", "MXFP4-E2M1", "UE8M0", "F32-pow2", "BF16+FP8-qscale"]
        kir["layout_id"] = layout_id.layout_id(kir["layout"])
        rewrite_plan(stub, kir, plan)
        expect_verify_fail(stub, "format list",
                           "duplicated format list that omits a used format must fail")

        write_fixture_plan(stub)
        kir = json.loads((stub / "model.kir").read_text())
        plan = json.loads((stub / "execution.kplan").read_text())
        name = "layers.0.experts.0.w1.weight"
        kir["tensors"][name]["encoding"] = "NVFP4"
        kir_raw = encode(kir)
        (stub / "model.kir").write_bytes(kir_raw)
        lock = json.loads((stub / "model.lock").read_text())
        lock["ir_sha256"] = digest(kir_raw)
        lock_raw = encode(lock)
        (stub / "model.lock").write_bytes(lock_raw)
        plan["lock_sha256"] = digest(lock_raw)
        (stub / "execution.kplan").write_bytes(encode(plan))
        expect_verify_fail(stub, "unknown format",
                           "unimplemented encoding must reject even when format is implemented")

        write_fixture_plan(stub)
        plan = json.loads((stub / "execution.kplan").read_text())
        plan.pop("defaults")
        (stub / "execution.kplan").write_bytes(encode(plan))
        expect_verify_fail(stub, "defaults", "missing kplan defaults must fail after identity verify")

        write_fixture_plan(stub)
        plan = json.loads((stub / "execution.kplan").read_text())
        plan.pop("mapping")
        plan["defaults"].pop("mapping")
        (stub / "execution.kplan").write_bytes(encode(plan))
        expect_verify_fail(stub, "mapping", "missing mapping default must fail")

        write_fixture_plan(stub)
        plan = json.loads((stub / "execution.kplan").read_text())
        plan["defaults"]["kernel"] = "basalt.mistral5.mxfp8"
        (stub / "execution.kplan").write_bytes(encode(plan))
        expect_verify_fail(stub, "kernel default", "MXFP8 kernel default must fail")

        root, cache = base / "source", base / "cache"
        root.mkdir()
        scales_ok = (*fixture.DATA[fixture.S][:3], bytes([0, 127, 130, 12]))
        with patch.dict(fixture.DATA, {fixture.S: scales_ok}):
            fixture.write(root)
        (base / "kestrel-inspect").symlink_to(INSPECT)
        hashes = {p.name: w.digest(p.read_bytes()) for p in root.iterdir()}
        total = sum(len(d) for _, _, _, d in fixture.DATA.values())
        with patch.multiple(w, TOTAL=total, COUNT=len(fixture.DATA), MX=1, recipe=lambda: hashes):
            w.main(["prepare", str(root), "--build", str(base), "--cache", str(cache)])
            kir = json.loads((cache / "model.kir").read_bytes())
            plan = json.loads((cache / "execution.kplan").read_bytes())
            if kir["tensors"][fixture.W]["format"] != "MXFP4-E2M1":
                raise SystemExit("prepare must record MXFP4 on expert weights")
            if kir["tensors"][fixture.P]["format"] != "BF16+FP8-qscale":
                raise SystemExit("prepare must record qscale restore on projections")
            if kir["tensors"][fixture.B]["format"] != "BF16":
                raise SystemExit("prepare must record native BF16 on unquantized projections")
            if kir["layout"]["mixed"] is not True:
                raise SystemExit("prepare must mark official-like inventory as mixed")
            layout_id.require_tensor_formats(kir, plan)
            layout_id.read_kplan_defaults(plan)

        tensors = {
            fixture.W: {"encoding": "MXFP4-E2M1", "format": "MXFP4-E2M1"},
            fixture.S: {"encoding": "UE8M0", "format": "UE8M0"},
            fixture.P: {"encoding": "BF16+FP8-qscale", "format": "BF16+FP8-qscale"},
            fixture.Q: {"encoding": "F32-pow2", "format": "F32-pow2"},
            fixture.B: {"encoding": "BF16", "format": "BF16"},
        }
        layout = layout_id.official_layout_template(
            source_order=list(tensors), load_order=list(tensors))
        try:
            layout_id.bind_tensor_formats(
                {"moe": {"experts_fake_quant": "nvfp4"}}, dict(tensors), dict(layout))
        except layout_id.LayoutError as exc:
            if "unknown format" not in str(exc):
                raise SystemExit(f"NVFP4 declaration must reject the format gate: {exc}")
        else:
            raise SystemExit("format gate must reject a checkpoint that declares NVFP4")
        try:
            layout_id.bind_tensor_formats(
                {"moe": {"experts_fake_quant": "exl3"}}, dict(tensors), dict(layout))
        except layout_id.LayoutError as exc:
            if "unknown format" not in str(exc):
                raise SystemExit(f"EXL3 declaration must reject the format gate: {exc}")
        else:
            raise SystemExit("format gate must reject a checkpoint that declares EXL3")
        try:
            layout_id.bind_tensor_formats(
                {"quantization": {"qformat_weight": "mxfp8"}}, dict(tensors), dict(layout))
        except layout_id.LayoutError as exc:
            if "unknown format" not in str(exc):
                raise SystemExit(f"MXFP8 declaration must reject the format gate: {exc}")
        else:
            raise SystemExit("format gate must reject a checkpoint that declares MXFP8")
        unknown = dict(tensors)
        unknown[fixture.W] = {"encoding": "NVFP4", "format": "NVFP4"}
        try:
            layout_id.bind_tensor_formats({}, unknown, dict(layout))
        except layout_id.LayoutError as exc:
            if "unknown format" not in str(exc):
                raise SystemExit(f"NVFP4 tensor must reject the format gate: {exc}")
        else:
            raise SystemExit("format gate must reject an NVFP4 tensor")

    print("PASS per-tensor format")


if __name__ == "__main__":
    main()
