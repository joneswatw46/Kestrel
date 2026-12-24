#!/usr/bin/env python3
"""Print or refuse the Mac-to-RTX5000 source deploy. GPU inference stays closed."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# ROOT is the repository this script lives in.

ROOT = Path(__file__).resolve().parents[1]


def rev_sha(rev):
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", rev], text=True).strip()


def plan(rev):
    sha = rev_sha(rev)
    remote_dir = f"~/kestrel-runs/{sha}"
    return [
        f"python3 -B tools/source_pack.py --rev {rev} --out /tmp/kestrel-{sha}.tgz",
        "ssh -o BatchMode=yes -o StrictHostKeyChecking=yes rtx5000 'mkdir -p ~/kestrel-runs'",
        f"scp -o BatchMode=yes -o StrictHostKeyChecking=yes /tmp/kestrel-{sha}.tgz rtx5000:{remote_dir}.tgz",
        f"ssh -o BatchMode=yes -o StrictHostKeyChecking=yes rtx5000 'mkdir -p {remote_dir} && tar -xzf {remote_dir}.tgz -C {remote_dir}'",
        f"ssh -o BatchMode=yes -o StrictHostKeyChecking=yes rtx5000 '~/.kestrel/with-lock cmake -S {remote_dir} -B {remote_dir}/build -G Ninja -DCMAKE_BUILD_TYPE=Release'",
        "Phase 0-2: build and reject-format tests only. No generate.",
        "Phase 3: same lock, then first official-weight generation and speed receipt.",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rev", default="HEAD")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    steps = plan(args.rev)
    if args.execute:
        print("deploy execute stays closed until Phase 0 skeleton builds", file=sys.stderr)
        return 2
    if not args.dry_run:
        parser.error("use --dry-run")
    print(f"dry-run rev {rev_sha(args.rev)}")
    for i, step in enumerate(steps, 1):
        print(f"{i}. {step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
