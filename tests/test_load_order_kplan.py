#!/usr/bin/env python3
"""CPU checks: load follows KIR load_order; kplan defaults select the kernel."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import layout as layout_id  # noqa: E402
from text.official import OFFICIAL  # noqa: E402
from text.plan import digest, encode, write_fixture_plan  # noqa: E402
from test_muse_nvfp4 import write_muse_fixture  # noqa: E402
from text.plan import ensure_startup_plan  # noqa: E402

NATIVE = Path(sys.argv[1]).resolve()
MUSE_NATIVE = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None


def write_official_stub(root: Path) -> None:
    root.mkdir()
    for name in OFFICIAL:
        (root / name).write_bytes(b"fixture-" + name.encode())


def rewrite_layout(root: Path, mutate) -> None:
    kir = json.loads((root / "model.kir").read_text())
    plan = json.loads((root / "execution.kplan").read_text())
    mutate(kir, plan)
    kir["layout_id"] = layout_id.layout_id(kir["layout"])
    kir["load_order"] = kir["layout"]["load_order"]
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
        plan["defaults"]["layout_id"] = plan["layout_id"]
        if "kernel" in plan:
            plan["defaults"]["kernel"] = plan["kernel"]
        if "kernels" in plan:
            plan["defaults"]["kernels"] = dict(plan["kernels"])
    (root / "execution.kplan").write_bytes(encode(plan))


def run_native(model: Path) -> subprocess.CompletedProcess:
    return subprocess.run([NATIVE, str(model)], text=True, capture_output=True)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        nano = Path(tmp) / "nano"
        write_official_stub(nano)
        write_fixture_plan(nano)
        ok = run_native(nano)
        if ok.returncode != 0:
            raise SystemExit(f"Nano fixture load_order must pass: {ok.stdout}{ok.stderr}")
        if "load-order kplan cpu checks passed" not in ok.stdout:
            raise SystemExit(f"Nano fixture did not report the load_order walk: {ok.stdout}")
        if "kestrel-basalt/mistral5/bf16-mxfp4" not in ok.stdout:
            raise SystemExit(f"Nano fixture did not select the recorded kernel: {ok.stdout}")

        rewrite_layout(nano, lambda kir, plan: kir["layout"].__setitem__(
            "load_order", list(reversed(kir["layout"]["load_order"]))))
        bad = run_native(nano)
        if bad.returncode == 0 or "load_order" not in (bad.stderr + bad.stdout):
            raise SystemExit(f"reversed Nano load_order must fail: {bad}")

        nano2 = Path(tmp) / "nano-kernel"
        write_official_stub(nano2)
        write_fixture_plan(nano2)
        rewrite_layout(nano2, lambda kir, plan: (
            plan.__setitem__("kernel", "kestrel-basalt/unimplemented/fp4"),
            plan.__setitem__("kernels", {"experts": "missing", "projections": "missing",
                                         "restore": "missing"}),
        ))
        unimplemented = run_native(nano2)
        if unimplemented.returncode == 0 or "unimplemented kernel" not in (
                unimplemented.stderr + unimplemented.stdout):
            # verify_startup_plan may reject the kernel before the helper runs.
            mapped = subprocess.run(
                [NATIVE, str(nano2)], text=True, capture_output=True)
            if mapped.returncode == 0:
                raise SystemExit(f"unimplemented Nano kernel must fail closed: {unimplemented}")

        if MUSE_NATIVE is None:
            return
        muse = Path(tmp) / "muse"
        write_muse_fixture(muse)
        ensure_startup_plan(muse, pin_official=False)
        opened = subprocess.run([MUSE_NATIVE, str(muse)], text=True, capture_output=True)
        if opened.returncode != 0:
            raise SystemExit(f"Muse fixture must bind in KIR load_order: {opened.stdout}{opened.stderr}")
        muse_ok = run_native(muse)
        if muse_ok.returncode != 0:
            raise SystemExit(f"Muse fixture load_order must pass: {muse_ok.stdout}{muse_ok.stderr}")
        if "kestrel-basalt/museglimmer/nvfp4-mixed" not in muse_ok.stdout:
            raise SystemExit(f"Muse fixture did not select the recorded kernel: {muse_ok.stdout}")

        kir = json.loads((muse / "model.kir").read_text())
        plan = json.loads((muse / "execution.kplan").read_text())
        order = list(kir["layout"]["load_order"])
        order[0], order[1] = order[1], order[0]
        kir["layout"]["load_order"] = order
        kir["layout_id"] = __import__("hashlib").sha256(
            json.dumps(kir["layout"], sort_keys=True, separators=(",", ":"),
                       allow_nan=False).encode()).hexdigest()
        kir["load_order"] = order
        kir_raw = encode(kir)
        (muse / "model.kir").write_bytes(kir_raw)
        lock = json.loads((muse / "model.lock").read_text())
        lock["ir_sha256"] = digest(kir_raw)
        lock_raw = encode(lock)
        (muse / "model.lock").write_bytes(lock_raw)
        plan["layout"] = kir["layout"]
        plan["layout_id"] = kir["layout_id"]
        plan["lock_sha256"] = digest(lock_raw)
        plan["defaults"]["layout_id"] = plan["layout_id"]
        (muse / "execution.kplan").write_bytes(encode(plan))
        swapped = subprocess.run([MUSE_NATIVE, str(muse)], text=True, capture_output=True)
        if swapped.returncode == 0 or "load_order" not in (swapped.stderr + swapped.stdout):
            raise SystemExit(f"swapped Muse load_order must fail: {swapped}")
        print("PASS load-order kplan")


if __name__ == "__main__":
    main()
