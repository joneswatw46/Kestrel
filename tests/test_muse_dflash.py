#!/usr/bin/env python3
"""CPU checks for dual-directory Muse DFlash2 first/later load and spec gates."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import muse_nvfp4  # noqa: E402
from muse_assistant_fixture import (  # noqa: E402
    DFLASH_TARGET_LAYERS, OFFICIAL_TAPS, assistant_tensors, write_assistant_fixture,
)
from test_muse_nvfp4 import write_muse_fixture  # noqa: E402
from text.official import OfficialDirError  # noqa: E402
from text.plan import (  # noqa: E402
    PLAN_FILES, PlanError, ensure_startup_plan, hash_file, reset_process_verify_cache,
    verify_startup_plan,
)
from text.spec import SpecError, resolve_spec  # noqa: E402

LAUNCH = Path(sys.argv[1]).resolve()
NATIVE = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None


def expect_fail(fn, needle: str, label: str) -> None:
    try:
        fn()
    except (PlanError, muse_nvfp4.MuseError, SpecError, OfficialDirError) as exc:
        if needle not in str(exc):
            raise SystemExit(f"{label}: {exc}")
    else:
        raise SystemExit(f"{label}: unexpectedly succeeded")


def run_launch(args, env=None):
    merged = os.environ.copy()
    merged.pop("KESTREL_PYTHON", None)
    merged.pop("KESTREL_ASSISTANT", None)
    if env:
        merged.update(env)
    return subprocess.run([LAUNCH, *args], text=True, capture_output=True, env=merged)


def main() -> None:
    tensors = assistant_tensors()
    if len(tensors) != 153:
        raise SystemExit(f"assistant fixture must have 153 tensors, got {len(tensors)}")
    prefixes = {name.split(".", 1)[0] for name in tensors}
    if prefixes != {"candidate_selector", "fc", "hidden_norm", "layers", "norm"}:
        raise SystemExit(f"assistant prefixes: {prefixes}")
    if any(name.startswith("dflash.") or "input_scale" in name for name in tensors):
        raise SystemExit("assistant fixture must keep official names and omit input_scale")

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        muse = base / "muse"
        assistant = base / "assistant"
        write_muse_fixture(muse, layers=DFLASH_TARGET_LAYERS)
        write_assistant_fixture(assistant, target_layers=DFLASH_TARGET_LAYERS)

        dest = ensure_startup_plan(muse, pin_official=False, assistant_dir=assistant)
        lock = json.loads((dest / "model.lock").read_text())
        kir = json.loads((dest / "model.kir").read_text())
        plan = json.loads((dest / "execution.kplan").read_text())
        if "assistant" not in lock or lock["assistant"]["revision"] != muse_nvfp4.ASSISTANT_REV:
            raise SystemExit(f"model.lock must record both sources: {list(lock)}")
        assistant_rows = [row for row in kir["tensors"].values() if row.get("source") == "assistant"]
        if len(assistant_rows) != 153:
            raise SystemExit(f"KIR must record 153 assistant tensors, got {len(assistant_rows)}")
        if kir["tensors"]["fc.weight"]["shape"] != [256, 640]:
            raise SystemExit(f"KIR must keep official 5-tap fc as one tensor: {kir['tensors']['fc.weight']}")
        if kir["tensors"]["fc.weight"].get("source") != "assistant":
            raise SystemExit("KIR fc must record source assistant")
        realize = kir["layout"]["assistant"]["realize"]["fc"]
        if realize["dest"] != [f"dflash.fc.{j}" for j in range(5)] or realize["kept"] != "one [H][5H] tensor":
            raise SystemExit(f"KIR must record the 5-tap fc realize mapping: {realize}")
        if kir["layout"]["assistant"]["geometry"]["taps"] != OFFICIAL_TAPS:
            raise SystemExit(f"assistant geometry must keep official taps: {kir['layout']['assistant']['geometry']}")
        target_order = [name for name in kir["source_order"] if kir["tensors"][name].get("source") != "assistant"]
        assistant_order = [name for name in kir["source_order"] if kir["tensors"][name].get("source") == "assistant"]
        if kir["load_order"] != target_order + assistant_order:
            raise SystemExit("load_order must be target header order then assistant header order")
        if plan["kernels"].get("dflash") != "basalt.museglimmer.dflash2":
            raise SystemExit("kplan must select the implemented dflash kernel after verify")
        if plan["defaults"].get("dflash") is not True or plan["defaults"].get("spec") != 16:
            raise SystemExit(f"kplan defaults must enable dflash spec 16: {plan['defaults']}")
        receipt = json.loads((dest / "hash.receipt").read_text())
        if set(receipt.get("files") or {}) != set(muse_nvfp4.MUSE_OFFICIAL):
            raise SystemExit("hash.receipt must keep the target file set")
        if set((receipt.get("assistant") or {}).get("files") or {}) != set(muse_nvfp4.ASSISTANT_OFFICIAL):
            raise SystemExit("hash.receipt must name both file sets")

        hashes = {"n": 0}
        real_hash = hash_file

        def counted(path):
            hashes["n"] += 1
            return real_hash(path)

        import text.plan as plan_mod
        plan_mod.hash_file = counted
        try:
            verify_startup_plan(muse, pin_official=False, assistant_dir=assistant)
        finally:
            plan_mod.hash_file = real_hash
        if hashes["n"] != 0:
            raise SystemExit(f"same process must skip a second dual-source verify, hashed {hashes['n']} files")
        reset_process_verify_cache()
        hashes["n"] = 0
        plan_mod.hash_file = counted
        try:
            verify_startup_plan(muse, pin_official=False, assistant_dir=assistant)
        finally:
            plan_mod.hash_file = real_hash
        if hashes["n"] != 0:
            raise SystemExit(f"later dual-source load must reuse hash.receipt, hashed {hashes['n']} files")
        later = ensure_startup_plan(muse, pin_official=False, assistant_dir=assistant)
        if later != dest:
            raise SystemExit("later dual-source load must reuse the first-load plan")

        assistant_cfg = assistant / "hf_quant_config.json"
        original_assistant_cfg = assistant_cfg.read_text()
        assistant_cfg.write_text(original_assistant_cfg + "\n")
        expect_fail(lambda: verify_startup_plan(muse, pin_official=False, assistant_dir=assistant),
                    "hash mismatch", "changed assistant identity must fail before GPU")
        assistant_cfg.write_text(original_assistant_cfg)
        reset_process_verify_cache()
        verify_startup_plan(muse, pin_official=False, assistant_dir=assistant)

        expect_fail(lambda: verify_startup_plan(muse, pin_official=False),
                    "assistant directory is missing",
                    "plan records drafter but assistant dir gone")
        target_only = base / "target-only"
        write_muse_fixture(target_only)
        ensure_startup_plan(target_only, pin_official=False)
        expect_fail(lambda: ensure_startup_plan(target_only, pin_official=False, assistant_dir=assistant),
                    "cannot silently upgrade",
                    "target-only cache must not silently upgrade")

        missing = base / "missing-assistant"
        write_muse_fixture(missing)
        expect_fail(lambda: ensure_startup_plan(missing, pin_official=False,
                                                assistant_dir=base / "no-such-assistant"),
                    "assistant directory missing", "missing assistant must fail")
        if any((missing / name).is_file() for name in PLAN_FILES):
            raise SystemExit("missing assistant must not write a passing plan")

        wrong = base / "wrong-assistant"
        write_muse_fixture(base / "wrong-target")
        write_assistant_fixture(wrong, mutate=lambda files, payload: files["config.json"].__setitem__(
            "hidden_size", 128))
        expect_fail(lambda: ensure_startup_plan(base / "wrong-target", pin_official=False,
                                                assistant_dir=wrong),
                    "width or vocabulary differs", "wrong assistant must fail")
        if any((base / "wrong-target" / name).is_file() for name in PLAN_FILES):
            raise SystemExit("wrong assistant must not write a passing plan")

        taps = base / "tap-assistant"
        write_muse_fixture(base / "tap-target", layers=DFLASH_TARGET_LAYERS)
        write_assistant_fixture(taps, taps=[99], target_layers=DFLASH_TARGET_LAYERS)
        expect_fail(lambda: ensure_startup_plan(base / "tap-target", pin_official=False,
                                                assistant_dir=taps),
                    "tap mismatch", "tap mismatch must fail")

        unknown = base / "unknown-assistant"
        write_muse_fixture(base / "unknown-target")
        write_assistant_fixture(unknown, mutate=lambda files, payload: files["config.json"]
                                ["quantization_config"].__setitem__("quant_algo", "EXL3"))
        expect_fail(lambda: ensure_startup_plan(base / "unknown-target", pin_official=False,
                                                assistant_dir=unknown),
                    "W4A16_NVFP4", "unknown assistant format must fail")

        packed = base / "packed-assistant"
        write_muse_fixture(base / "packed-target")
        write_assistant_fixture(packed)
        (packed / "model.basalt").write_text("pack")
        expect_fail(lambda: ensure_startup_plan(base / "packed-target", pin_official=False,
                                                assistant_dir=packed),
                    ".basalt", ".basalt assistant must fail")

        stray = base / "stray"
        write_muse_fixture(stray)
        (stray / "dflash.stub").write_text("not a drafter")
        stray_plan = ensure_startup_plan(stray, pin_official=False)
        stray_kplan = json.loads((stray_plan / "execution.kplan").read_text())
        if stray_kplan["defaults"].get("dflash"):
            raise SystemExit("stray dflash.* in the target dir must not enable the drafter")

        altered = dest / "model.kir"
        original = altered.read_text()
        altered.write_text(original.replace("muse-glimmer-nvfp4", "muse-glimmer-nvfp4-altered", 1))
        expect_fail(lambda: verify_startup_plan(muse, pin_official=False, assistant_dir=assistant),
                    "hash mismatch: model.kir", "altered model.kir must fail before GPU")
        altered.write_text(original)
        verify_startup_plan(muse, pin_official=False, assistant_dir=assistant)

        if resolve_spec("muse", muse, None, mock_engine=True, plan=plan) != 16:
            raise SystemExit("omitted --spec with a verified assistant must default to 16")
        if resolve_spec("muse", muse, 0, mock_engine=True, plan=plan) != 0:
            raise SystemExit("--spec 0 must turn Muse drafting off")
        if resolve_spec("muse", muse, 1, mock_engine=True, plan=plan) != 0:
            raise SystemExit("--spec 1 must turn Muse drafting off")
        if resolve_spec("muse", muse, 8, mock_engine=True, plan=plan) != 8:
            raise SystemExit("--spec 8 must keep the verify window")
        try:
            resolve_spec("muse", muse, 17, mock_engine=True, plan=plan)
            raise SystemExit("--spec 17 must fail")
        except SpecError:
            pass
        target_plan = json.loads((stray_plan / "execution.kplan").read_text())
        if resolve_spec("muse", stray, None, mock_engine=True, plan=target_plan) != 0:
            raise SystemExit("omitted --spec without an assistant must stay 0")
        try:
            resolve_spec("muse", stray, 2, mock_engine=True, plan=target_plan)
            raise SystemExit("--spec >= 2 without a verified assistant must fail")
        except SpecError:
            pass

        checked = run_launch(["--model-dir", str(muse), "--assistant", str(assistant),
                              "--mock-engine", "--check"])
        if checked.returncode != 0 or "intermediate plan verified" not in checked.stdout:
            raise SystemExit(f"launcher --check must accept dual-directory Muse: {checked}")
        refused = run_launch(["--model-dir", str(stray), "--mock-engine", "--check", "--spec", "2"])
        if refused.returncode == 0 or "assistant" not in (refused.stderr + refused.stdout):
            raise SystemExit(f"Muse --spec 2 without assistant must fail: {refused}")
        bad_spec = run_launch(["--model-dir", str(muse), "--assistant", str(assistant),
                               "--mock-engine", "--spec", "17"])
        if bad_spec.returncode == 0 or "16" not in (bad_spec.stderr + bad_spec.stdout):
            raise SystemExit(f"Muse --spec 17 must fail: {bad_spec}")
        missing_launch = run_launch(["--model-dir", str(muse), "--assistant", str(base / "gone"),
                                     "--mock-engine", "--check"])
        if missing_launch.returncode == 0:
            raise SystemExit(f"launcher must fail when the assistant directory is gone: {missing_launch}")

        if NATIVE is not None:
            env = os.environ.copy()
            env["KESTREL_ASSISTANT"] = str(assistant)
            opened = subprocess.run([str(NATIVE), str(muse)], text=True, capture_output=True, env=env)
            if opened.returncode != 0:
                raise SystemExit(f"native loader must bind dual-directory Muse: {opened.stdout}{opened.stderr}")
            env.pop("KESTREL_ASSISTANT", None)
            gone = subprocess.run([str(NATIVE), str(muse)], text=True, capture_output=True, env=env)
            if gone.returncode == 0 or "assistant" not in (gone.stdout + gone.stderr):
                raise SystemExit(f"native loader must fail when the assistant dir is gone: {gone}")

        if resolve_spec("nano", base, None, mock_engine=True) != 0:
            raise SystemExit("Nano mock spec default must stay 0")
        try:
            resolve_spec("nano", base, 5)
            raise SystemExit("Nano --spec above 4 must stay refused")
        except SpecError:
            pass

    print("muse-dflash cpu checks passed")


if __name__ == "__main__":
    main()
