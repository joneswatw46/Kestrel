#!/usr/bin/env python3
"""CPU checks for first-load digest reuse. No GPU or official weights."""
from __future__ import annotations

import os
import stat
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import first_load_fixture as fixture  # noqa: E402
import text.plan as plan_mod  # noqa: E402
from text.official import OFFICIAL  # noqa: E402
from text.plan import (  # noqa: E402
    HASH_RECEIPT, PlanError, create_startup_plan, hash_official_files, official_digests,
    reset_process_verify_cache, verify_startup_plan, write_fixture_plan,
)

INSPECT = Path(sys.argv[1]).resolve()


def count_hashes():
    calls: list[str] = []
    original = plan_mod.hash_file

    def wrapped(path):
        calls.append(Path(path).name)
        return original(path)

    plan_mod.hash_file = wrapped
    return calls, original


def main() -> None:
    os.environ["KESTREL_INSPECT"] = str(INSPECT)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)

        reuse_dir = base / "reuse"
        fixture.write(reuse_dir)
        calls, original = count_hashes()
        try:
            create_startup_plan(reuse_dir, pin_official=False, inspect=INSPECT)
        finally:
            plan_mod.hash_file = original
        if calls != list(OFFICIAL):
            raise SystemExit(f"first-load pass must hash the seven files once: {calls}")
        if not (reuse_dir / HASH_RECEIPT).is_file():
            raise SystemExit("first load must write hash.receipt")
        calls, original = count_hashes()
        try:
            verify_startup_plan(reuse_dir, pin_official=False)
        finally:
            plan_mod.hash_file = original
        if calls:
            raise SystemExit(f"same process must skip a second later-load verify: {calls}")
        reset_process_verify_cache()
        calls, original = count_hashes()
        try:
            verify_startup_plan(reuse_dir, pin_official=False)
        finally:
            plan_mod.hash_file = original
        if calls:
            raise SystemExit(f"later load must reuse hash.receipt: {calls}")

        identity_dir = base / "identity"
        fixture.write(identity_dir)
        hashes, identities = hash_official_files(identity_dir)
        reused, _from_receipt, _ids = official_digests(
            identity_dir, known_hashes=hashes, known_identities=identities)
        if reused != hashes:
            raise SystemExit("unchanged identity must reuse the same-pass digest")
        calls, original = count_hashes()
        try:
            official_digests(identity_dir, known_hashes=hashes, known_identities=identities)
        finally:
            plan_mod.hash_file = original
        if calls:
            raise SystemExit(f"unchanged identity must not rehash: {calls}")

        target = identity_dir / OFFICIAL[0]
        target.write_bytes(target.read_bytes() + b"changed")
        calls, original = count_hashes()
        try:
            changed, _from_receipt, _ids = official_digests(
                identity_dir, known_hashes=hashes, known_identities=identities)
        finally:
            plan_mod.hash_file = original
        if calls != list(OFFICIAL):
            raise SystemExit(f"identity change must rehash the seven files: {calls}")
        if changed[OFFICIAL[0]] == hashes[OFFICIAL[0]]:
            raise SystemExit("identity change must produce a new digest")

        mismatch_dir = base / "mismatch"
        fixture.write(mismatch_dir)
        write_fixture_plan(mismatch_dir)
        hashes, identities = hash_official_files(mismatch_dir)
        shard = mismatch_dir / OFFICIAL[0]
        shard.write_bytes(shard.read_bytes() + b"changed")
        try:
            verify_startup_plan(mismatch_dir, pin_official=False,
                                known_hashes=hashes, known_identities=identities)
        except PlanError as exc:
            if "hash mismatch" not in str(exc) and "SHA-256 mismatch" not in str(exc):
                raise SystemExit(f"identity change must fail verify after rehash: {exc}")
        else:
            raise SystemExit("identity change must not reuse a stale digest")

        blocked_model = base / "blocked-model"
        blocked_cache = base / "blocked-cache"
        fixture.write(blocked_model)
        blocked_cache.mkdir()
        os.chmod(blocked_cache, stat.S_IREAD | stat.S_IEXEC)
        calls, original = count_hashes()
        try:
            try:
                create_startup_plan(blocked_model, blocked_cache, pin_official=False,
                                    inspect=INSPECT)
            except PlanError as exc:
                if "not writable" not in str(exc):
                    raise SystemExit(f"unwritable cache must fail before hashing: {exc}")
            else:
                raise SystemExit("unwritable cache must fail first load")
            if calls:
                raise SystemExit(f"unwritable cache hashed before failing: {calls}")
            if any((blocked_cache / name).exists() for name in
                   ("model.lock", "model.kir", "execution.kplan")):
                raise SystemExit("unwritable cache must not write plan files")
        finally:
            plan_mod.hash_file = original
            os.chmod(blocked_cache, stat.S_IRWXU)

    print("PASS first-load hash")


if __name__ == "__main__":
    main()
