#!/usr/bin/env python3
"""Build a weight-free Kestrel source archive for RTX5000 deploy."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DENY_SUFFIX = (
    ".safetensors",
    ".basalt",
    ".gguf",
    ".pem",
    ".key",
)
DENY_NAME = {".git", "id_rsa", "id_ed25519"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


DENY_DIR = {".git", "build", ".mirasim", "weights", "__pycache__"}


def git_files(rev):
    out = subprocess.check_output(["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", rev], text=True)
    files = [line for line in out.splitlines() if line]
    require(files, "empty tree")
    return files


def worktree_files():
    files = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        parts = Path(rel).parts
        if any(part in DENY_DIR for part in parts):
            continue
        files.append(rel)
    files.sort()
    require(files, "empty worktree")
    return files


def check_names(names):
    for name in names:
        base = Path(name).name
        require(base not in DENY_NAME, f"refusing {name}")
        require(not name.endswith(DENY_SUFFIX), f"refusing {name}")
        require("weights/" not in name and not name.startswith("weights/"), f"refusing {name}")


def pack(rev, dest):
    names = git_files(rev)
    check_names(names)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "-C", str(ROOT), "archive", "--format=tar.gz", "-o", str(dest), rev])
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return {"rev": rev, "files": len(names), "sha256": digest, "path": str(dest)}


def pack_worktree(dest):
    names = worktree_files()
    check_names(names)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tar:
        for name in names:
            tar.add(ROOT / name, arcname=name, recursive=False)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return {"rev": "worktree", "files": len(names), "sha256": digest, "path": str(dest)}


def self_test():
    names = git_files("HEAD")
    check_names(names)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "src.tgz"
        info = pack("HEAD", dest)
        require(dest.is_file() and dest.stat().st_size > 0, "archive missing")
        with tarfile.open(dest, "r:gz") as tar:
            members = [m.name for m in tar.getmembers() if m.isfile()]
        check_names(members)
        require(not any(name.endswith(".safetensors") for name in members), "weights leaked")
        again = hashlib.sha256(dest.read_bytes()).hexdigest()
        require(again == info["sha256"], "digest drift")
    print("PASS source_pack self-test")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--rev", default="HEAD")
    parser.add_argument("--worktree", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    names = worktree_files() if args.worktree else git_files(args.rev)
    check_names(names)
    label = "worktree" if args.worktree else args.rev
    if args.dry_run or args.out is None:
        print(f"rev {label} files {len(names)}")
        return 0
    info = pack_worktree(args.out) if args.worktree else pack(args.rev, args.out)
    print(f"wrote {info['path']} files {info['files']} sha256 {info['sha256']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, subprocess.CalledProcessError) as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1)
