#!/usr/bin/env python3
"""CPU checks for --unpinned-weights. No GPU or official weights."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

import first_load_fixture as fixture  # noqa: E402
import muse_nvfp4  # noqa: E402
from text.official import OFFICIAL  # noqa: E402
from text.plan import (  # noqa: E402
    PlanError, create_startup_plan, encode, hash_file, official_hashes, verify_startup_plan,
    write_fixture_plan,
)
from text import autotune  # noqa: E402
from muse_assistant_fixture import DFLASH_TARGET_LAYERS, write_assistant_fixture  # noqa: E402
from nano_exl3 import _write_exl3_dir  # noqa: E402
from test_muse_nvfp4 import write_muse_fixture  # noqa: E402
from text import nano_exl3  # noqa: E402

INSPECT = Path(sys.argv[1]).resolve()
LAUNCH = Path(sys.argv[2]).resolve()


def run_launch(args, extra_env=None):
    env = os.environ.copy()
    env["KESTREL_INSPECT"] = str(INSPECT)
    env.pop("KESTREL_UNPINNED_WEIGHTS", None)
    env.pop("KESTREL_PYTHON", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run([LAUNCH, *args], text=True, capture_output=True, env=env)


def expect_fail(result, needle, label):
    text = result.stderr + result.stdout
    if result.returncode == 0 or needle not in text:
        raise SystemExit(f"{label}: {result}")


def write_official_lock(directory: Path, hashes: dict[str, str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    lock = {"schema": 1, "sha256": hashes, "revision": "0" * 40}
    (directory / "model.lock").write_bytes(encode(lock))
    (directory / "model.kir").write_bytes(b"{}")
    (directory / "execution.kplan").write_bytes(b"{}")


def mark_unpinned(plan_dir: Path) -> None:
    lock = json.loads((plan_dir / "model.lock").read_text())
    lock["unpinned"] = True
    raw = encode(lock)
    (plan_dir / "model.lock").write_bytes(raw)
    plan = json.loads((plan_dir / "execution.kplan").read_text())
    from text.plan import digest
    plan["lock_sha256"] = digest(raw)
    (plan_dir / "execution.kplan").write_bytes(encode(plan))


def main() -> None:
    os.environ["KESTREL_INSPECT"] = str(INSPECT)
    os.environ.pop("KESTREL_UNPINNED_WEIGHTS", None)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        nano = base / "nano"
        fixture.write(nano)
        cache = base / "cache"
        cache.mkdir()

        missing_cache = run_launch(["--model-dir", str(nano), "--unpinned-weights", "--check"])
        expect_fail(missing_cache, "--unpinned-weights requires --cache DIR",
                    "unpinned without --cache must fail")

        official_cache = base / "official-cache"
        write_official_lock(official_cache, official_hashes())
        official = run_launch(["--model-dir", str(nano), "--unpinned-weights",
                               "--cache", str(official_cache), "--check"])
        expect_fail(official, "official weights cache",
                    "unpinned must refuse an official Nano cache")

        muse = base / "muse"
        write_muse_fixture(muse)
        muse_cache = base / "muse-official-cache"
        write_official_lock(muse_cache, dict(muse_nvfp4.MUSE_OFFICIAL_SHA256))
        muse_official = run_launch(["--model-dir", str(muse), "--unpinned-weights",
                                    "--cache", str(muse_cache), "--check"])
        expect_fail(muse_official, "official weights cache",
                    "unpinned must refuse an official Muse cache")

        modified = base / "modified"
        fixture.write(modified)
        (modified / "params.json").write_bytes((modified / "params.json").read_bytes() + b"\n")
        dest = create_startup_plan(modified, cache, pin_official=False, unpinned=True,
                                   inspect=INSPECT, require_inventory=False)
        lock = json.loads((dest / "model.lock").read_text())
        if lock.get("unpinned") is not True:
            raise SystemExit("unpinned first load must record unpinned in model.lock")
        actual = {name: hash_file(modified / name) for name in OFFICIAL}
        if lock.get("sha256") != actual:
            raise SystemExit("unpinned first load must lock the actual file hashes")
        verify_startup_plan(modified, cache, pin_official=False, unpinned=True)

        (modified / "tekken.json").write_bytes(b'{"changed":true}')
        try:
            verify_startup_plan(modified, cache, pin_official=False, unpinned=True)
        except PlanError as exc:
            if "hash mismatch" not in str(exc):
                raise SystemExit(f"changed unpinned file must hash-mismatch: {exc}")
        else:
            raise SystemExit("changed unpinned file must not silently reuse the lock")

        pinned_dir = base / "pinned-refuse"
        fixture.write(pinned_dir)
        write_fixture_plan(pinned_dir)
        mark_unpinned(pinned_dir)
        pinned = run_launch(["--model-dir", str(pinned_dir), "--check"])
        expect_fail(pinned, "unpinned plan cannot be used by a pinned launch",
                    "pinned launch must refuse an unpinned plan")

        packed = base / "packed"
        fixture.write(packed)
        (packed / "model.basalt").write_bytes(b"pack")
        pack_cache = base / "pack-cache"
        pack_cache.mkdir()
        packed_run = run_launch(["--model-dir", str(packed), "--unpinned-weights",
                                 "--cache", str(pack_cache), "--check"])
        expect_fail(packed_run, "refusing .basalt pack", "unpinned must still refuse .basalt")

        help_text = run_launch(["--help"])
        if help_text.returncode != 0 or "--unpinned-weights" not in help_text.stdout:
            raise SystemExit(f"help must list --unpinned-weights: {help_text}")

        auto_dir = base / "autotune-nano"
        fixture.write(auto_dir)
        write_fixture_plan(auto_dir)
        fake = base / "engine"
        fake.write_text("#!/bin/sh\nexit 0\n")
        fake.chmod(0o755)
        args = SimpleNamespace(engine_bin=str(fake), assistant=None, vision=False,
                               max_tokens=8, encode_timeout=1, unpinned_weights=False)
        plan = json.loads((auto_dir / "execution.kplan").read_text())
        with patch.object(autotune, "hardware", return_value=("0:1:0.0", "gpu")):
            official_key, _ = autotune.identity(args, "nano", auto_dir, plan, {})
            mark_unpinned(auto_dir)
            plan = json.loads((auto_dir / "execution.kplan").read_text())
            args.unpinned_weights = True
            unpinned_key, _ = autotune.identity(args, "nano", auto_dir, plan, {})
        if official_key == unpinned_key:
            raise SystemExit("autotune identity must differ between official and unpinned plans")

        exl3 = base / "exl3"
        exl3.mkdir()
        _write_exl3_dir(exl3)
        exl3_cache = base / "exl3-cache"
        exl3_cache.mkdir()
        pinned_exl3 = nano_exl3.create_plan(exl3, exl3_cache, pin_official=False)
        refused_exl3 = run_launch(["--model-dir", str(exl3), "--unpinned-weights",
                                   "--cache", str(exl3_cache), "--mock-engine", "--check"])
        expect_fail(refused_exl3, "official weights cache",
                    "unpinned must refuse a pinned Nano EXL3 cache")
        for name in ("model.lock", "model.kir", "execution.kplan"):
            (exl3_cache / name).unlink()
        (exl3 / "model-00001-of-00001.safetensors").write_bytes(b"exl3-fixture-modified")
        exl3_plan = nano_exl3.create_plan(exl3, exl3_cache, pin_official=False, unpinned=True)
        exl3_lock = json.loads((exl3_plan / "model.lock").read_text())
        if exl3_lock.get("unpinned") is not True:
            raise SystemExit("unpinned Nano EXL3 first load must record unpinned")
        nano_exl3.verify_plan(exl3, exl3_cache, pin_official=False, unpinned=True)
        try:
            nano_exl3.verify_plan(exl3, exl3_cache, pin_official=True)
        except Exception as exc:
            if "unpinned plan" not in str(exc):
                raise SystemExit(f"pinned EXL3 verify must refuse unpinned lock: {exc}")
        else:
            raise SystemExit("pinned EXL3 verify must refuse unpinned lock")
        _ = pinned_exl3

        muse_unpinned = base / "muse-unpinned"
        write_muse_fixture(muse_unpinned, layers=DFLASH_TARGET_LAYERS)
        muse_dest_dir = base / "muse-unpinned-cache"
        muse_dest_dir.mkdir()
        assistant = base / "assistant"
        write_assistant_fixture(assistant, target_layers=DFLASH_TARGET_LAYERS)
        try:
            muse_nvfp4.create_muse_plan(muse_unpinned, muse_dest_dir, pin_official=False,
                                        unpinned=True, assistant_dir=assistant)
        except Exception as exc:
            if "unverified copy" not in str(exc) and "assistant" not in str(exc):
                raise SystemExit(f"unpinned Muse must still pin the official assistant: {exc}")
        else:
            raise SystemExit("unpinned Muse must refuse a non-official assistant")
        muse_plan = muse_nvfp4.create_muse_plan(muse_unpinned, muse_dest_dir, pin_official=False,
                                                unpinned=True)
        muse_lock = json.loads((muse_plan / "model.lock").read_text())
        if muse_lock.get("unpinned") is not True:
            raise SystemExit("unpinned Muse first load must record unpinned")
        muse_nvfp4.verify_muse_plan(muse_unpinned, muse_dest_dir, pin_official=False, unpinned=True)
        official_muse_lock = json.loads((muse_plan / "model.lock").read_text())
        official_muse_lock["sha256"] = dict(muse_nvfp4.MUSE_OFFICIAL_SHA256)
        (muse_plan / "model.lock").write_bytes(encode(official_muse_lock))
        try:
            verify_startup_plan(muse_unpinned, muse_dest_dir, pin_official=False, unpinned=True)
        except PlanError as exc:
            if "official weights cache" not in str(exc):
                raise SystemExit(f"unpinned Muse verify must refuse an official-hash lock: {exc}")
        else:
            raise SystemExit("unpinned Muse verify must refuse an official-hash lock")
        official_muse_cache = base / "muse-first-load-cache"
        official_muse_cache.mkdir()
        write_official_lock(official_muse_cache, dict(muse_nvfp4.MUSE_OFFICIAL_SHA256))
        refused_first = run_launch(["--model-dir", str(muse_unpinned), "--unpinned-weights",
                                    "--cache", str(official_muse_cache), "--mock-engine", "--check"])
        expect_fail(refused_first, "official weights cache",
                    "unpinned Muse must refuse an official-hash cache before serve")
        try:
            muse_nvfp4.verify_muse_plan(muse_unpinned, muse_dest_dir, pin_official=True)
        except Exception as exc:
            if "unpinned plan" not in str(exc):
                raise SystemExit(f"pinned Muse verify must refuse unpinned lock: {exc}")
        else:
            raise SystemExit("pinned Muse verify must refuse unpinned lock")

    print("PASS unpinned weights")


if __name__ == "__main__":
    main()
