#!/usr/bin/env python3
"""Audit the 0.12.0 port against a local official Git repository. Reads committed objects only."""
import argparse
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = "9584295592f785d829ce34c0dd0b94f2655b0f85"
OLD = "14a54d72362ff3c92d15acc19fd3054cf20bc3b6"
TAG = "9e032dd3a9b98abdabf8403a4145e341b699ff0f"
NEW = "09a63c28966a905ba28752d74fd99a7ce970c961"
VENDOR = "third_party/basalt"
KEEP = {"docs", "assets", ".github", "AGENTS.md", "CONTRIBUTING.md", "Dockerfile", "README.md"}
OMIT = {"data/profiles/hy41flash-42x512.prof", "serve/web/salty-cards.webp",
        "serve/web/salty-pixel.webp", "tests/data/video/uneven.mp4"}
MOVED = {"src/models/mistral5/prompt_products.cpp", "src/models/mistral5/prompt_files.cpp",
         "src/models/museglimmer/model.hpp"}
UNWANTED = re.compile(r"(?i)(^|/)(\.git|\.env|\.engineering|__pycache__|CMakeFiles|build|id_rsa|id_ed25519)(/|$)|"
                      r"\.(safetensors|bin|gguf|basalt|onnx|pt|pth|prof|pyc|o|a|so|pem|key|whl|zip|tar|gz|webp|png|mp4)$")
SENSITIVE = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[\w]{50,}|"
                       rb"AKIA[A-Z0-9]{16}|https?://[^/\s:@]+:[^/\s@]+@|^<{7} |^>{7} ", re.M)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def tree(repo, rev):
    entries = {}
    for line in git(repo, "ls-tree", "-rz", rev).split(b"\0"):
        if line:
            meta, path = line.split(b"\t", 1)
            entries[path.decode()] = meta
    return entries


def scan(rev):
    paths = git(ROOT, "diff", "--no-renames", "--diff-filter=AMT", "--name-only", "-z", BASE, rev).split(b"\0")
    entries = tree(ROOT, rev)
    with subprocess.Popen(["git", "-C", ROOT, "cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        for path in filter(None, paths):
            name = path.decode()
            mode, kind, oid = entries[name].split()
            if kind != b"blob" or mode not in (b"100644", b"100755") or UNWANTED.search(name):
                raise SystemExit(f"unexpected file or mode {name!r}")
            proc.stdin.write(oid + b"\n")
            proc.stdin.flush()
            data = proc.stdout.read(int(proc.stdout.readline().split()[-1]))
            if proc.stdout.read(1) != b"\n" or b"\0" in data or SENSITIVE.search(data):
                raise SystemExit(f"inspect content of {name!r}")
    if proc.returncode:
        raise SystemExit("git cat-file failed")
    print("scanned", len(paths) - 1, "added or modified files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--rev", default="HEAD")
    args = parser.parse_args()
    rev = git(ROOT, "rev-parse", "--verify", "--end-of-options", args.rev + "^{tree}").decode().strip()
    if git(args.upstream, "rev-parse", TAG + "^{commit}").decode().strip() != NEW:
        raise SystemExit("unexpected tag target")
    old, new = (tree(args.upstream, commit) for commit in (OLD, NEW))
    prior, port = (tree(ROOT, f"{ref}:{VENDOR}") for ref in (BASE, rev))
    modified = {p for p in prior.keys() & old.keys() if prior[p] != old[p]}
    local = prior.keys() - old.keys()
    overlap = {p for p in modified if new.get(p) != old[p]}
    if (len(modified), len(local), len(old.keys() - prior.keys()), len(overlap)) != (30, 19, 777, 29):
        raise SystemExit("unexpected baseline")
    custom = modified | local | MOVED
    expected = {p: entry for p, entry in new.items() if p.split("/")[0] not in KEEP and p not in OMIT}
    expected.update({p: entry for p, entry in prior.items() if p.split("/")[0] in KEEP})
    drift = {p for p in port.keys() | expected.keys() if port.get(p) != expected.get(p)}
    if drift != custom or not custom <= port.keys():
        raise SystemExit(f"unexpected vendor delta {sorted((drift ^ custom) | (custom - port.keys()))}")
    for p in sorted(custom):
        if port[p].split()[0] != (new.get(p) or prior[p]).split()[0]:
            raise SystemExit(f"mode changed {p}")
        label = "moved" if p in MOVED else "local" if p in local else "overlap" if p in overlap else "kept"
        print(label, p)
    print(len(port), "vendor files,", len(custom), "custom paths, other blobs and modes match scope")
    scan(rev)


if __name__ == "__main__":
    main()
