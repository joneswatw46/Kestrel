#!/usr/bin/env python3
"""CPU checks for the product intermediate-plan gate. No GPU or official weights."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from text.official import OFFICIAL  # noqa: E402
from text.engine import ProcessEngine  # noqa: E402
from text.plan import REV, PlanError, digest, encode, verify_startup_plan, write_fixture_plan  # noqa: E402

BIN = Path(sys.argv[1])


def write_official(root: Path) -> None:
    root.mkdir()
    for name in OFFICIAL:
        (root / name).write_bytes(b"fixture-" + name.encode())


def run_launch(args):
    return subprocess.run([BIN, *args], text=True, capture_output=True)


def run_text(args):
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "text" / "server.py"), *args],
        text=True, capture_output=True)


def expect_fail(result, needle, label):
    if result.returncode == 0 or needle not in (result.stderr + result.stdout):
        raise SystemExit(f"{label}: {result}")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        official = base / "official"
        write_official(official)

        # Basalt's raw adapter flag must not bypass Kestrel's LoRA controls.
        for flags in (["--adapter", "fixture"], ["--adapter=fixture"]):
            args = ["--model-dir", str(official), *flags]
            expect_fail(run_launch(args), "unknown argument: --adapter", "launcher adapter")
            expect_fail(run_text(args), "unrecognized arguments: --adapter", "server adapter")

        missing = run_launch(["--model-dir", str(official), "--check"])
        if missing.returncode == 0:
            raise SystemExit(f"unmeasurable official-named bytes must fail first load: {missing}")
        if any((official / name).is_file() for name in ("model.lock", "model.kir", "execution.kplan")):
            raise SystemExit("failed first load must not write a passing plan")

        text_missing = run_text(["--model-dir", str(official), "--mock-engine", "--port", "9"])
        if text_missing.returncode == 0:
            raise SystemExit(f"text service must reject unmeasurable official-named bytes: {text_missing}")
        if any((official / name).is_file() for name in ("model.lock", "model.kir", "execution.kplan")):
            raise SystemExit("failed text first load must not write a passing plan")

        write_fixture_plan(official)
        try:
            verify_startup_plan(official, pin_official=False)
        except PlanError as exc:
            raise SystemExit(f"prepared fixture should verify without official recipe pin: {exc}")

        try:
            verify_startup_plan(official, pin_official=True)
        except PlanError as exc:
            if "unverified copy" not in str(exc) and "SHA-256 mismatch" not in str(exc):
                raise SystemExit(f"fixture must fail official hash pin: {exc}")
        else:
            raise SystemExit("fixture hashes must not pass the official recipe pin")

        accepted = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        if accepted.returncode != 0 or "intermediate plan verified" not in accepted.stdout:
            raise SystemExit(f"launcher mock path should accept a prepared fixture: {accepted}")

        pinned = run_launch(["--model-dir", str(official), "--check"])
        expect_fail(pinned, "unverified copy", "launcher --check must pin official hashes")

        lock = json.loads((official / "model.lock").read_text())
        lock["revision"] = "0" * 40
        (official / "model.lock").write_text(json.dumps(lock, sort_keys=True, separators=(",", ":")))
        bad_rev = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(bad_rev, "wrong revision", "wrong revision must fail")
        text_rev = run_text(["--model-dir", str(official), "--mock-engine", "--port", "9"])
        expect_fail(text_rev, "wrong revision", "text service must reject wrong revision")

        write_fixture_plan(official)
        (official / "params.json").write_bytes(b"changed")
        mismatch = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(mismatch, "hash mismatch", "hash mismatch must fail")

        write_official(base / "copy")
        copy = base / "copy"
        write_fixture_plan(official)
        for name in ("model.lock", "model.kir", "execution.kplan"):
            (copy / name).write_bytes((official / name).read_bytes())
        unverified = run_launch(["--model-dir", str(copy), "--mock-engine", "--check"])
        expect_fail(unverified, "hash mismatch", "copied plan against different bytes must fail")

        write_fixture_plan(official)
        plan = json.loads((official / "execution.kplan").read_text())
        plan["sm"] = 90
        (official / "execution.kplan").write_text(json.dumps(plan, sort_keys=True, separators=(",", ":")))
        bad_sm = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(bad_sm, "SM120", "non-SM120 plan must fail")

        write_fixture_plan(official)
        plan = json.loads((official / "execution.kplan").read_text())
        plan["rank"] = 1
        (official / "execution.kplan").write_text(json.dumps(plan, sort_keys=True, separators=(",", ":")))
        bad_rank = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(bad_rank, "rank is not 0", "rank other than 0 must fail")

        write_fixture_plan(official)
        plan = json.loads((official / "execution.kplan").read_text())
        plan["kernel"] = "basalt.mistral5.mxfp8"
        (official / "execution.kplan").write_text(json.dumps(plan, sort_keys=True, separators=(",", ":")))
        bad_kernel = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(bad_kernel, "kernel names", "MXFP8 kernel names must fail")

        write_fixture_plan(official)
        (official / "extra.basalt").write_bytes(b"pack")
        pack = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(pack, ".basalt", ".basalt must fail before plan acceptance")

        cache = base / "cache"
        cached = base / "cached"
        write_official(cached)
        write_fixture_plan(cached, cache)
        cached_ok = run_launch(["--model-dir", str(cached), "--cache", str(cache),
                                "--mock-engine", "--check"])
        if cached_ok.returncode != 0:
            raise SystemExit(f"plan files in --cache should be accepted: {cached_ok}")

        (official / "extra.basalt").unlink(missing_ok=True)
        write_fixture_plan(official)
        lock = json.loads((official / "model.lock").read_text())
        lock["location"] = {"root": "/tmp/nano-café-模型", "files": {}}
        lock_raw = json.dumps(lock, sort_keys=True, separators=(",", ":")).encode()
        if b"\\u" not in lock_raw:
            raise SystemExit("unicode lock fixture must use json.dumps \\\\u escapes")
        (official / "model.lock").write_bytes(lock_raw)
        plan = json.loads((official / "execution.kplan").read_text())
        plan["lock_sha256"] = digest(lock_raw)
        (official / "execution.kplan").write_bytes(encode(plan))
        unicode_ok = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        if unicode_ok.returncode != 0:
            raise SystemExit(f"official lock with unicode path escapes must parse: {unicode_ok}")

        marker = base / "cache-seen"
        engine = base / "cache-engine"
        engine.write_text(
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            f"open({str(marker)!r}, 'w').write(os.environ.get('KESTREL_CACHE', ''))\n"
            "sys.stdout.write('READY 4096\\n')\n"
            "sys.stdout.flush()\n"
            "for line in sys.stdin:\n"
            "    if line.startswith('QUIT'):\n"
            "        break\n"
        )
        engine.chmod(0o755)
        proc_engine = ProcessEngine(str(engine), str(cached), spec=0, ready_timeout=3,
                                    cache_dir=str(cache.resolve()))
        proc_engine.close()
        if marker.read_text() != str(cache.resolve()):
            raise SystemExit(f"engine did not receive KESTREL_CACHE: {marker.read_text()!r}")

        write_fixture_plan(official)
        kir = json.loads((official / "model.kir").read_text())
        kir["layout"]["mxfp4"]["nibble_pairing"] = "high-nibble-even"
        sys.path.insert(0, str(ROOT / "tools"))
        import layout as layout_id
        layout_id.bind_tensor_formats({}, kir["tensors"], kir["layout"])
        kir["layout_id"] = digest(encode(kir["layout"]))
        kir["nibble_order"] = "high-first"
        kir_raw = encode(kir)
        (official / "model.kir").write_bytes(kir_raw)
        lock = json.loads((official / "model.lock").read_text())
        lock["ir_sha256"] = digest(kir_raw)
        lock_raw = encode(lock)
        (official / "model.lock").write_bytes(lock_raw)
        plan = json.loads((official / "execution.kplan").read_text())
        plan["layout"] = kir["layout"]
        plan["layout_id"] = kir["layout_id"]
        plan["mapping"] = "remap-mxfp4-high-nibble"
        plan["lock_sha256"] = digest(lock_raw)
        plan["defaults"] = layout_id.make_kplan_defaults(plan)
        (official / "execution.kplan").write_bytes(encode(plan))
        remap_ok = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        if remap_ok.returncode != 0:
            raise SystemExit(f"recorded high-nibble pairing should select the remap mapping: {remap_ok}")

        write_fixture_plan(official)
        kir = json.loads((official / "model.kir").read_text())
        kir["layout"]["mxfp4"]["nibble_pairing"] = "split-low"
        kir["layout_id"] = digest(encode(kir["layout"]))
        kir_raw = encode(kir)
        (official / "model.kir").write_bytes(kir_raw)
        lock = json.loads((official / "model.lock").read_text())
        lock["ir_sha256"] = digest(kir_raw)
        lock_raw = encode(lock)
        (official / "model.lock").write_bytes(lock_raw)
        plan = json.loads((official / "execution.kplan").read_text())
        plan["layout"] = kir["layout"]
        plan["layout_id"] = kir["layout_id"]
        plan["lock_sha256"] = digest(lock_raw)
        (official / "execution.kplan").write_bytes(encode(plan))
        bad_nibble = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(bad_nibble, "layout identity", "same MXFP4 name with unknown nibble pairing must fail")

        write_fixture_plan(official)
        kir = json.loads((official / "model.kir").read_text())
        kir["layout"]["mxfp4"]["scale_placement"] = "interleaved"
        kir["layout_id"] = digest(encode(kir["layout"]))
        kir_raw = encode(kir)
        (official / "model.kir").write_bytes(kir_raw)
        lock = json.loads((official / "model.lock").read_text())
        lock["ir_sha256"] = digest(kir_raw)
        lock_raw = encode(lock)
        (official / "model.lock").write_bytes(lock_raw)
        plan = json.loads((official / "execution.kplan").read_text())
        plan["layout"] = kir["layout"]
        plan["layout_id"] = kir["layout_id"]
        plan["lock_sha256"] = digest(lock_raw)
        (official / "execution.kplan").write_bytes(encode(plan))
        bad_scale = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(bad_scale, "layout identity", "same MXFP4 name with different scale placement must fail")

        write_fixture_plan(official)
        kir = json.loads((official / "model.kir").read_text())
        kir["layout"]["restore"]["math"] = "mxfp8-rewrite"
        kir["layout_id"] = digest(encode(kir["layout"]))
        kir_raw = encode(kir)
        (official / "model.kir").write_bytes(kir_raw)
        lock = json.loads((official / "model.lock").read_text())
        lock["ir_sha256"] = digest(kir_raw)
        lock_raw = encode(lock)
        (official / "model.lock").write_bytes(lock_raw)
        plan = json.loads((official / "execution.kplan").read_text())
        plan["layout"] = kir["layout"]
        plan["layout_id"] = kir["layout_id"]
        plan["lock_sha256"] = digest(lock_raw)
        (official / "execution.kplan").write_bytes(encode(plan))
        bad_restore = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(bad_restore, "layout identity", "same restore name with different math must fail")

        write_fixture_plan(official)
        kir = json.loads((official / "model.kir").read_text())
        kir["layout"]["source_order"] = list(reversed(kir["layout"]["source_order"] or ["b", "a"]))
        if kir["layout"]["source_order"] == ["fixture.weight"]:
            kir["layout"]["source_order"] = ["other.weight"]
        kir["layout_id"] = digest(encode(kir["layout"]))
        kir_raw = encode(kir)
        (official / "model.kir").write_bytes(kir_raw)
        lock = json.loads((official / "model.lock").read_text())
        lock["ir_sha256"] = digest(kir_raw)
        lock_raw = encode(lock)
        (official / "model.lock").write_bytes(lock_raw)
        plan = json.loads((official / "execution.kplan").read_text())
        # Leave kplan layout unchanged so order disagreement is visible.
        plan["lock_sha256"] = digest(lock_raw)
        (official / "execution.kplan").write_bytes(encode(plan))
        bad_order = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(bad_order, "layout identity", "tensor order disagreement must fail")

        write_fixture_plan(official)
        missing_layout = json.loads((official / "model.kir").read_text())
        missing_layout.pop("layout")
        missing_layout.pop("layout_id")
        kir_raw = encode(missing_layout)
        (official / "model.kir").write_bytes(kir_raw)
        lock = json.loads((official / "model.lock").read_text())
        lock["ir_sha256"] = digest(kir_raw)
        lock_raw = encode(lock)
        (official / "model.lock").write_bytes(lock_raw)
        plan = json.loads((official / "execution.kplan").read_text())
        plan["lock_sha256"] = digest(lock_raw)
        (official / "execution.kplan").write_bytes(encode(plan))
        no_layout = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(no_layout, "layout identity", "plan without layout identity must fail")

        write_fixture_plan(official)
        kir = json.loads((official / "model.kir").read_text())
        kir["nibble_order"] = "high-first"
        kir_raw = encode(kir)
        (official / "model.kir").write_bytes(kir_raw)
        lock = json.loads((official / "model.lock").read_text())
        lock["ir_sha256"] = digest(kir_raw)
        lock_raw = encode(lock)
        (official / "model.lock").write_bytes(lock_raw)
        plan = json.loads((official / "execution.kplan").read_text())
        plan["lock_sha256"] = digest(lock_raw)
        (official / "execution.kplan").write_bytes(encode(plan))
        leftover_nibble = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(leftover_nibble, "layout identity",
                    "leftover nibble_order disagreement must fail the C++ gate")
        try:
            verify_startup_plan(official, pin_official=False)
        except PlanError:
            pass
        else:
            raise SystemExit("Python gate must also reject leftover nibble_order disagreement")

        write_fixture_plan(official)
        kir = json.loads((official / "model.kir").read_text())
        kir["group_values"] = 16
        kir_raw = encode(kir)
        (official / "model.kir").write_bytes(kir_raw)
        lock = json.loads((official / "model.lock").read_text())
        lock["ir_sha256"] = digest(kir_raw)
        lock_raw = encode(lock)
        (official / "model.lock").write_bytes(lock_raw)
        plan = json.loads((official / "execution.kplan").read_text())
        plan["lock_sha256"] = digest(lock_raw)
        (official / "execution.kplan").write_bytes(encode(plan))
        leftover_group = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(leftover_group, "layout identity",
                    "leftover group_values disagreement must fail the C++ gate")

        if REV != "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07":
            raise SystemExit("official revision pin drifted")
    print("PASS startup plan")


if __name__ == "__main__":
    main()
