#!/usr/bin/env python3
"""CPU checks for measured layout identity and engine mapping. No GPU or official weights."""
from __future__ import annotations

import json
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
from text.plan import PlanError, verify_startup_plan, write_fixture_plan  # noqa: E402
from text.official import OFFICIAL  # noqa: E402

BUILD = Path(sys.argv[1]).resolve().parent


def write_official_stub(root: Path) -> None:
    root.mkdir()
    for name in OFFICIAL:
        (root / name).write_bytes(b"fixture-" + name.encode())


def main() -> None:
    packed = bytes(range(16))
    scales = bytes([127])
    low = layout_id.decode_mxfp4(packed, scales, "low-nibble-even")
    high = layout_id.decode_mxfp4(packed, scales, "high-nibble-even")
    if low == high:
        raise SystemExit("low and high nibble pairings must decode differently")
    swapped = layout_id.map_mxfp4_bytes(packed, {"remap_nibbles": True})
    if layout_id.decode_mxfp4(swapped, scales, "low-nibble-even") != high:
        raise SystemExit("high-nibble mapping must remap onto the official low-nibble decode")
    if layout_id.map_mxfp4_bytes(packed, {"remap_nibbles": False}) != packed:
        raise SystemExit("official mapping must keep packed MXFP4 bytes")

    official = layout_id.official_layout_template(
        source_order=["a.weight", "b.weight"], load_order=["b.weight", "a.weight"])
    mapping = layout_id.select_mapping(official)
    if mapping["name"] != layout_id.OFFICIAL_MAPPING or mapping["remap_nibbles"]:
        raise SystemExit(f"official layout must select the Nano mapping: {mapping}")

    high_layout = json.loads(json.dumps(official))
    high_layout["mxfp4"]["nibble_pairing"] = "high-nibble-even"
    remap = layout_id.select_mapping(high_layout)
    if remap["name"] != layout_id.REMAP_HIGH_NIBBLE or not remap["remap_nibbles"]:
        raise SystemExit(f"high-nibble layout must remap: {remap}")

    bad = json.loads(json.dumps(official))
    bad["mxfp4"]["nibble_pairing"] = "split-low"
    try:
        layout_id.select_mapping(bad)
    except layout_id.LayoutError:
        pass
    else:
        raise SystemExit("unknown nibble pairing must not select a mapping")

    bad = json.loads(json.dumps(official))
    bad["mxfp4"]["scale_placement"] = "interleaved"
    try:
        layout_id.select_mapping(bad)
    except layout_id.LayoutError:
        pass
    else:
        raise SystemExit("interleaved MXFP4 scales must not select the sidecar mapping")

    bad = json.loads(json.dumps(official))
    bad["restore"]["math"] = "mxfp8-rewrite"
    try:
        layout_id.select_mapping(bad)
    except layout_id.LayoutError:
        pass
    else:
        raise SystemExit("different restore math must not select the qscale mapping")

    bad = json.loads(json.dumps(official))
    bad["expert_blob"]["roles"] = ["w2", "w1"]
    try:
        layout_id.select_mapping(bad)
    except layout_id.LayoutError:
        pass
    else:
        raise SystemExit("reversed expert blob roles must not select the w1|w2 mapping")

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root, cache = base / "source", base / "cache"
        root.mkdir()
        scales_ok = (*fixture.DATA[fixture.S][:3], bytes([0, 127, 130, 12]))
        with patch.dict(fixture.DATA, {fixture.S: scales_ok}):
            fixture.write(root)
        (base / "kestrel-inspect").symlink_to(BUILD / "kestrel-inspect")
        hashes = {p.name: w.digest(p.read_bytes()) for p in root.iterdir()}
        total = sum(len(d) for _, _, _, d in fixture.DATA.values())
        with patch.multiple(w, TOTAL=total, COUNT=len(fixture.DATA), MX=1, recipe=lambda: hashes):
            w.main(["prepare", str(root), "--build", str(base), "--cache", str(cache)])
            kir = json.loads((cache / "model.kir").read_bytes())
            plan = json.loads((cache / "execution.kplan").read_bytes())
            if kir["layout"] != plan["layout"] or kir["layout_id"] != plan["layout_id"]:
                raise SystemExit("prepare must write the same layout identity into KIR and kplan")
            if kir["layout_id"] != layout_id.layout_id(kir["layout"]):
                raise SystemExit("prepare layout_id must hash the measured layout")
            measured = layout_id.measure_layout(root, kir["tensors"])
            if measured["source_order"] != kir["layout"]["source_order"]:
                raise SystemExit("prepare must record measured source order")
            if measured["group_values"] != 32:
                raise SystemExit("prepare must measure group_values from tensor shapes")
            if kir["layout"]["mxfp4"]["pairing_probe"]["pairings_differ"] is not True:
                raise SystemExit("prepare must probe that nibble pairings are distinct")
            if kir["source_order"] == sorted(kir["source_order"]):
                raise SystemExit("source order must keep checkpoint order, not alphabetical names")
            formats = {row["format"] for row in kir["tensors"].values()}
            if formats != {"MXFP4-E2M1", "UE8M0", "BF16+FP8-qscale", "F32-pow2", "BF16"}:
                raise SystemExit(f"prepare must record mixed per-tensor formats: {formats}")
            if kir["tensors"][fixture.W]["layout_path"] != "mxfp4-adjacent-sidecar":
                raise SystemExit("MXFP4 tensors must record the adjacent sidecar layout path")
            if kir["tensors"][fixture.P]["layout"]["math"] != "div-e4m3-mul":
                raise SystemExit("qscale projections must record restore math per tensor")
            layout_id.require_tensor_formats(kir, plan)
            layout_id.read_kplan_defaults(plan)

            params = json.loads((root / "params.json").read_text())
            params["quantization"]["nibble_pairing"] = "high-nibble-even"
            (root / "params.json").write_text(json.dumps(params))
            hashes = {p.name: w.digest(p.read_bytes()) for p in root.iterdir()}
        with patch.multiple(w, TOTAL=total, COUNT=len(fixture.DATA), MX=1, recipe=lambda: hashes):
            cache2 = base / "cache-high"
            w.main(["prepare", str(root), "--build", str(base), "--cache", str(cache2)])
            kir = json.loads((cache2 / "model.kir").read_bytes())
            if kir["layout"]["mxfp4"]["nibble_pairing"] != "high-nibble-even":
                raise SystemExit("prepare must measure declared high-nibble pairing")
            if kir["nibble_order"] != "high-first":
                raise SystemExit("KIR nibble_order must follow the measured pairing")
            if kir["tensors"][fixture.W]["layout_path"] != "mxfp4-adjacent-sidecar-high-nibble":
                raise SystemExit("high-nibble MXFP4 must record a distinct layout path")

        stub = base / "official"
        write_official_stub(stub)
        write_fixture_plan(stub)
        verify_startup_plan(stub, pin_official=False)
        kir = json.loads((stub / "model.kir").read_text())
        plan = json.loads((stub / "execution.kplan").read_text())
        kir["layout"]["concat_order"] = list(reversed(kir["layout"]["concat_order"]))
        try:
            layout_id.require_layout_identity(kir, plan)
        except layout_id.LayoutError:
            pass
        else:
            raise SystemExit("concat order disagreement must fail identity check")

        plan["layout"]["expert_blob"]["roles"] = ["w2", "w1"]
        plan["layout_id"] = layout_id.layout_id(plan["layout"])
        kir = json.loads((stub / "model.kir").read_text())
        kir["layout"] = plan["layout"]
        kir["layout_id"] = plan["layout_id"]
        try:
            layout_id.require_layout_identity(kir, plan)
        except layout_id.LayoutError:
            pass
        else:
            raise SystemExit("expert blob layout disagreement must fail identity check")

        verify_startup_plan(stub, pin_official=False)

    print("PASS layout identity")


if __name__ == "__main__":
    main()
