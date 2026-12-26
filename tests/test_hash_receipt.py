#!/usr/bin/env python3
"""CPU checks for later-load hash receipt reuse. No GPU or official weights."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import text.plan as plan_mod  # noqa: E402
from text.official import OFFICIAL  # noqa: E402
from text.plan import (  # noqa: E402
    HASH_RECEIPT, PlanError, hash_official_files, reset_process_verify_cache,
    verify_startup_plan, write_fixture_plan, write_hash_receipt,
)

BIN = Path(sys.argv[1])


def write_official(root: Path) -> None:
    root.mkdir()
    for name in OFFICIAL:
        (root / name).write_bytes(b"fixture-" + name.encode())


def run_launch(args):
    return subprocess.run([BIN, *args], text=True, capture_output=True)


def expect_fail(result, needle, label):
    text = result.stderr + result.stdout
    if result.returncode == 0 or needle not in text:
        raise SystemExit(f"{label}: {result}")


def restore_modes(root: Path) -> None:
    for name in OFFICIAL:
        path = root / name
        if path.exists():
            path.chmod(0o644)


def ensure_identity_change(path: Path, before) -> None:
    """Same-size rewrites can land inside one filesystem timestamp tick."""
    now = path.stat()
    if now.st_mtime_ns != before.st_mtime_ns or now.st_ctime_ns != before.st_ctime_ns:
        return
    os.utime(path, ns=(now.st_atime_ns, before.st_mtime_ns + 1_000_000))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        official = base / "official"
        write_official(official)
        write_fixture_plan(official)

        hashes = {"n": 0}
        real_hash = plan_mod.hash_file

        def counting_hash(path):
            hashes["n"] += 1
            return real_hash(path)

        plan_mod.hash_file = counting_hash
        try:
            verify_startup_plan(official, pin_official=False)
            first_hashes = hashes["n"]
            if first_hashes != len(OFFICIAL):
                raise SystemExit(f"missing receipt must hash the seven files: {first_hashes}")
            if not (official / HASH_RECEIPT).is_file():
                raise SystemExit("successful verify must write a hash receipt")

            hashes["n"] = 0
            verify_startup_plan(official, pin_official=False)
            if hashes["n"] != 0:
                raise SystemExit(f"same process must skip a second verify: {hashes['n']}")

            reset_process_verify_cache()
            hashes["n"] = 0
            verify_startup_plan(official, pin_official=False)
            if hashes["n"] != 0:
                raise SystemExit(f"unchanged snapshot must reuse the receipt: {hashes['n']}")

            receipt_bytes = (official / HASH_RECEIPT).read_bytes()
            (official / HASH_RECEIPT).unlink()
            hashes["n"] = 0
            verify_startup_plan(official, pin_official=False)
            if hashes["n"] != 0:
                raise SystemExit(f"same process must skip verify after receipt removal: {hashes['n']}")
            (official / HASH_RECEIPT).write_bytes(receipt_bytes)
        finally:
            plan_mod.hash_file = real_hash

        accepted = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        if accepted.returncode != 0:
            raise SystemExit(f"C++ later load must accept a verified fixture: {accepted}")
        if not (official / HASH_RECEIPT).is_file():
            raise SystemExit("C++ verify must keep a hash receipt")

        receipt = json.loads((official / HASH_RECEIPT).read_text())
        receipt["files"][OFFICIAL[0]]["sha256"] = "0" * 64
        (official / HASH_RECEIPT).write_text(json.dumps(receipt, sort_keys=True, separators=(",", ":")))
        tampered = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(tampered, "hash mismatch",
                    "tampered receipt must not override model.lock")
        reset_process_verify_cache()
        try:
            verify_startup_plan(official, pin_official=False)
        except PlanError as exc:
            if "hash mismatch" not in str(exc):
                raise SystemExit(f"tampered receipt Python gate must fail: {exc}")
        else:
            raise SystemExit("tampered receipt must fail closed")

        (official / HASH_RECEIPT).unlink()
        missing = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        if missing.returncode != 0:
            raise SystemExit(f"missing receipt must fall back to a real verify: {missing}")
        if not (official / HASH_RECEIPT).is_file():
            raise SystemExit("fallback verify must rewrite the hash receipt")

        (official / HASH_RECEIPT).unlink()
        for name in OFFICIAL:
            (official / name).chmod(0)
        unread = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        restore_modes(official)
        expect_fail(unread, "cannot read", "missing receipt must hash file bytes")

        (official / "params.json").write_bytes(b"changed-size")
        size_fail = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(size_fail, "hash mismatch", "changed size must fail before GPU")
        try:
            verify_startup_plan(official, pin_official=False)
        except PlanError as exc:
            if "hash mismatch" not in str(exc):
                raise SystemExit(f"changed size Python gate must fail: {exc}")
        else:
            raise SystemExit("changed size must fail Python verify")

        write_official(base / "mtime")
        mtime_dir = base / "mtime"
        write_fixture_plan(mtime_dir)
        verify_startup_plan(mtime_dir, pin_official=False)
        target = mtime_dir / "tekken.json"
        original = target.read_bytes()
        target.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        os.utime(target, ns=(target.stat().st_atime_ns, target.stat().st_mtime_ns + 1_000_000))
        mtime_fail = run_launch(["--model-dir", str(mtime_dir), "--mock-engine", "--check"])
        expect_fail(mtime_fail, "hash mismatch", "changed mtime/content must fail before GPU")

        write_official(base / "content")
        content_dir = base / "content"
        write_fixture_plan(content_dir)
        verify_startup_plan(content_dir, pin_official=False)
        victim = content_dir / "params.json"
        before = victim.stat()
        data = bytearray(victim.read_bytes())
        data[0] ^= 1
        victim.write_bytes(data)
        ensure_identity_change(victim, before)
        content_fail = run_launch(["--model-dir", str(content_dir), "--mock-engine", "--check"])
        expect_fail(content_fail, "hash mismatch", "changed content must fail before GPU")

        write_fixture_plan(official)
        (official / "extra.basalt").write_bytes(b"pack")
        pack = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(pack, ".basalt", ".basalt must still fail before GPU")

        write_official(base / "stale")
        stale = base / "stale"
        write_fixture_plan(stale)
        hashes, identities = hash_official_files(stale)
        victim = stale / OFFICIAL[0]
        victim.write_bytes(victim.read_bytes() + b"changed")
        try:
            write_hash_receipt(stale, stale, hashes, identities)
        except PlanError as exc:
            if "source changed" not in str(exc):
                raise SystemExit(f"receipt must refuse a later identity: {exc}")
        else:
            raise SystemExit("receipt must not bind a later identity to an earlier hash")
        if (stale / HASH_RECEIPT).is_file():
            raise SystemExit("stale identity must not publish hash.receipt")

        write_official(base / "readonly")
        readonly = base / "readonly"
        write_fixture_plan(readonly)
        (readonly / HASH_RECEIPT).unlink(missing_ok=True)
        os.chmod(readonly, 0o555)
        try:
            verify_startup_plan(readonly, pin_official=False)
            readonly_cpp = run_launch(["--model-dir", str(readonly), "--mock-engine", "--check"])
            if readonly_cpp.returncode != 0:
                raise SystemExit(f"read-only plan dir must still verify: {readonly_cpp}")
        finally:
            os.chmod(readonly, 0o755)

        write_official(base / "coarse")
        coarse = base / "coarse"
        write_fixture_plan(coarse)
        real_ident = plan_mod.file_identity

        def coarse_ident(path):
            row = dict(real_ident(path))
            row["mtime_ns"] -= row["mtime_ns"] % 1_000_000_000
            row["ctime_ns"] -= row["ctime_ns"] % 1_000_000_000
            return row

        hashes = {"n": 0}
        real_hash = plan_mod.hash_file

        def counting_hash(path):
            hashes["n"] += 1
            return real_hash(path)

        plan_mod.file_identity = coarse_ident
        plan_mod.hash_file = counting_hash
        try:
            reset_process_verify_cache()
            verify_startup_plan(coarse, pin_official=False)
            hashes["n"] = 0
            verify_startup_plan(coarse, pin_official=False)
            if hashes["n"] != len(OFFICIAL):
                raise SystemExit(
                    f"coarse timestamps must skip same-process reuse: {hashes['n']}")
            reset_process_verify_cache()
            hashes["n"] = 0
            verify_startup_plan(coarse, pin_official=False)
            if hashes["n"] != len(OFFICIAL):
                raise SystemExit(f"coarse timestamps must skip receipt reuse: {hashes['n']}")
        finally:
            plan_mod.file_identity = real_ident
            plan_mod.hash_file = real_hash

        write_official(base / "coarse-rewrite")
        coarse_rewrite = base / "coarse-rewrite"
        write_fixture_plan(coarse_rewrite)
        frozen: dict[str, tuple[int, int]] = {}

        def frozen_coarse_ident(path):
            row = dict(real_ident(path))
            key = str(Path(path).resolve())
            if key not in frozen:
                frozen[key] = (
                    row["mtime_ns"] - row["mtime_ns"] % 1_000_000_000,
                    row["ctime_ns"] - row["ctime_ns"] % 1_000_000_000,
                )
            row["mtime_ns"], row["ctime_ns"] = frozen[key]
            return row

        hashes = {"n": 0}
        real_hash = plan_mod.hash_file

        def counting_rewrite_hash(path):
            hashes["n"] += 1
            return real_hash(path)

        plan_mod.file_identity = frozen_coarse_ident
        plan_mod.hash_file = counting_rewrite_hash
        try:
            reset_process_verify_cache()
            verify_startup_plan(coarse_rewrite, pin_official=False)
            victim = coarse_rewrite / "params.json"
            original = victim.read_bytes()
            victim.write_bytes(bytes([original[0] ^ 1]) + original[1:])
            hashes["n"] = 0
            try:
                verify_startup_plan(coarse_rewrite, pin_official=False)
            except PlanError as exc:
                if "hash mismatch" not in str(exc) and "SHA-256 mismatch" not in str(exc):
                    raise SystemExit(f"coarse same-size rewrite must fail closed: {exc}")
            else:
                raise SystemExit("coarse same-size rewrite must not keep a process verify")
            if hashes["n"] != len(OFFICIAL):
                raise SystemExit(
                    f"coarse same-size rewrite must rehash before GPU: {hashes['n']}")
        finally:
            plan_mod.file_identity = real_ident
            plan_mod.hash_file = real_hash

        write_official(base / "identity-change")
        changed = base / "identity-change"
        write_fixture_plan(changed)
        reset_process_verify_cache()
        verify_startup_plan(changed, pin_official=False)
        victim = changed / OFFICIAL[0]
        victim.write_bytes(victim.read_bytes() + b"changed")
        try:
            verify_startup_plan(changed, pin_official=False)
        except PlanError as exc:
            if "hash mismatch" not in str(exc) and "SHA-256 mismatch" not in str(exc):
                raise SystemExit(f"identity change must fail closed: {exc}")
        else:
            raise SystemExit("identity change must not keep a process verify")

        if not stat.S_ISREG((mtime_dir / "tekken.json").stat().st_mode):
            raise SystemExit("fixture files must stay regular")
    print("PASS hash receipt")


if __name__ == "__main__":
    main()
