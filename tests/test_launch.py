#!/usr/bin/env python3
"""Product launch accepts an official directory and still rejects converted packs."""
import subprocess
import sys
import tempfile
from pathlib import Path

BIN = Path(sys.argv[1])
OFFICIAL = (
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
    "consolidated.safetensors.index.json",
    "params.json",
    "tekken.json",
)


def run(args):
    return subprocess.run([BIN, *args], text=True, capture_output=True)


def write_official(root):
    root.mkdir()
    for name in OFFICIAL:
        (root / name).write_bytes(b"x")


def write_fixture_plan(root):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from text.plan import write_fixture_plan as write_plan
    write_plan(root)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        official = base / "official"
        write_official(official)
        bare = run(["--model-dir", str(official), "--check"])
        if bare.returncode == 0:
            raise SystemExit(f"unmeasurable official directory without a plan must fail: {bare}")
        if any((official / name).is_file() for name in ("model.lock", "model.kir", "execution.kplan")):
            raise SystemExit("failed first load must not write a passing plan")
        write_fixture_plan(official)
        fixture = run(["--model-dir", str(official), "--check"])
        if fixture.returncode == 0 or "unverified copy" not in fixture.stderr:
            raise SystemExit(f"unverified fixture copy must fail official hash pin: {fixture}")
        ok = run(["--model-dir", str(official), "--mock-engine", "--check"])
        if ok.returncode != 0 or "text service ready" not in ok.stdout:
            raise SystemExit(f"prepared official-like fixture should pass the mock check: {ok}")
        if "generation closed until Phase 3" in ok.stdout:
            raise SystemExit(f"launcher still reports generation closed: {ok}")

        pack = base / "nano.basalt"
        pack.write_bytes(b"pack")
        bad = run(["--model-dir", str(pack), "--check"])
        if bad.returncode == 0 or "refusing .basalt pack" not in bad.stderr:
            raise SystemExit(f".basalt path must fail: {bad}")

        nested = base / "mixed"
        write_official(nested)
        write_fixture_plan(nested)
        (nested / "extra.basalt").write_bytes(b"pack")
        mixed = run(["--model-dir", str(nested), "--check"])
        if mixed.returncode == 0 or "refusing .basalt pack" not in mixed.stderr:
            raise SystemExit(f"directory with .basalt must fail: {mixed}")

        mx = run(["--model-dir", str(official), "--convert-mxfp8", "--check"])
        if mx.returncode == 0 or "MXFP8" not in mx.stderr:
            raise SystemExit(f"load-time MXFP8 must fail: {mx}")

        missing = base / "missing"
        missing.mkdir()
        miss = run(["--model-dir", str(missing), "--check"])
        if miss.returncode == 0 or "missing official file" not in miss.stderr:
            raise SystemExit(f"missing official files must fail: {miss}")

        serve = run(["serve", str(pack)])
        if serve.returncode == 0:
            raise SystemExit(f"serve PACK must fail: {serve}")

        ok_ctx = run(["--model-dir", str(official), "--max-context", "1048576",
                      "--mock-engine", "--check"])
        if ok_ctx.returncode != 0:
            raise SystemExit(f"official 1M --max-context must be accepted: {ok_ctx}")
        bad_ctx = run(["--model-dir", str(official), "--max-context", "1048577", "--check"])
        if bad_ctx.returncode == 0 or "1,048,576" not in bad_ctx.stderr:
            raise SystemExit(f"--max-context above official 1M must fail: {bad_ctx}")
        low_ctx = run(["--model-dir", str(official), "--max-context", "512", "--check"])
        if low_ctx.returncode == 0 or "1,024" not in low_ctx.stderr:
            raise SystemExit(f"--max-context below 1024 must fail: {low_ctx}")
        ok_slots = run(["--model-dir", str(official), "--mock-engine", "--slots", "6", "--check"])
        if ok_slots.returncode != 0:
            raise SystemExit(f"launcher must accept --slots 6: {ok_slots}")
        bad_slots = run(["--model-dir", str(official), "--slots", "0", "--check"])
        if bad_slots.returncode == 0 or "--slots" not in bad_slots.stderr:
            raise SystemExit(f"launcher must refuse --slots 0: {bad_slots}")
    print("PASS launch reject")


if __name__ == "__main__":
    main()
