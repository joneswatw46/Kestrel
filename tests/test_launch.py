#!/usr/bin/env python3
"""Phase 0 launch rejects converted packs and load-time MXFP8."""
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


def main():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        official = base / "official"
        write_official(official)
        ok = run(["--model-dir", str(official)])
        if ok.returncode != 0 or "generation closed until Phase 3" not in ok.stdout:
            raise SystemExit(f"official directory should pass Phase 0 gate: {ok}")

        pack = base / "nano.basalt"
        pack.write_bytes(b"pack")
        bad = run(["--model-dir", str(pack)])
        if bad.returncode == 0 or "refusing .basalt pack" not in bad.stderr:
            raise SystemExit(f".basalt path must fail: {bad}")

        nested = base / "mixed"
        write_official(nested)
        (nested / "extra.basalt").write_bytes(b"pack")
        mixed = run(["--model-dir", str(nested)])
        if mixed.returncode == 0 or "refusing .basalt pack" not in mixed.stderr:
            raise SystemExit(f"directory with .basalt must fail: {mixed}")

        mx = run(["--model-dir", str(official), "--convert-mxfp8"])
        if mx.returncode == 0 or "MXFP8" not in mx.stderr:
            raise SystemExit(f"load-time MXFP8 must fail: {mx}")

        missing = base / "missing"
        missing.mkdir()
        miss = run(["--model-dir", str(missing)])
        if miss.returncode == 0 or "missing official file" not in miss.stderr:
            raise SystemExit(f"missing official files must fail: {miss}")

        serve = run(["serve", str(pack)])
        if serve.returncode == 0:
            raise SystemExit(f"serve PACK must fail: {serve}")
    print("PASS launch reject")


if __name__ == "__main__":
    main()
