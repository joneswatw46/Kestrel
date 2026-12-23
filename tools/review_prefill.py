"""Read the existing T-42 source mirror without fetching, running or marking it reviewed."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys


# Code review baselines in the mirror, not scheduling or acceptance state.
# Public main can already be ahead. Verify release, tag target and live head separately.
SOURCES = {
    "basalt": ("jesdga95/basalt", "98e671a33ec11594f7ee8313ac5c8b8bceadb18a",
               "14a54d72362ff3c92d15acc19fd3054cf20bc3b6",
               ("src/models/mistral5", "src/program/serve", "include/basalt/models/mistral5")),
    "strata": ("Niko1221/Strata", "715c2c3b1d19d4b87b1a930e20a3286d25765d11",
               "715c2c3b1d19d4b87b1a930e20a3286d25765d11", ("engine/src/nemochonk",)),
    "tensorfold": ("ashhart/TensorFold", "23876e24a8210edeeeda33ceeafa7878b5c746a3",
                   "2e284b6f843d9a2ccf9af8be1b7bb5c2e6ae1749",
                   ("zig/src/families/deepseek_v41", "zig/src/families/nemochonk",
                    "zig/src/families/ernie5_5")),
}


def git(repo, *args):
    return subprocess.run(["git", "--no-lazy-fetch", "--no-optional-locks", "-C", str(repo),
                           *args], text=True, check=True, capture_output=True, timeout=15).stdout


def review(root, release=False):
    library = root / "skills/dgx-inference-engineering/references/library/upstream.json"
    records = json.loads(library.read_text())
    cache = Path(git(root, "rev-parse", "--absolute-git-dir").strip()) / "ai-lab-public"
    result = 0
    for engine, (repo, reviewed, tag, paths) in SOURCES.items():
        try:
            tip = records[engine]["to"]
            if not re.fullmatch("[0-9a-f]{40}", tip):
                raise ValueError("invalid mirror SHA")
            mirror = cache / (engine + ".git")
            base = tag if release else reviewed
            git(mirror, "merge-base", "--is-ancestor", base, tip)
            print(f"{repo} mirror={tip} base={base} changed={tip != base}")
            if tip != base:
                print(f"https://github.com/{repo}/compare/{base}...{tip}")
                diff = ("diff", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames")
                # The T-42 bare repos are partial clones. Report every changed
                # blob ID even if a particular source body needs public lookup.
                print(git(mirror, *diff, "--raw", "--no-abbrev", base, tip, "--"), end="")
                for path in ("LICENSE*", "NOTICE*", *paths):
                    try:
                        print(git(mirror, *diff, "-U2", base, tip, "--", path), end="")
                    except subprocess.CalledProcessError:
                        print(f"{repo} unknown patch: {path} (check public source)", file=sys.stderr)
                        result = 2
                if not release:
                    result = max(result, 1)
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError) as exc:
            print(engine, "unknown", exc, file=sys.stderr)
            result = 2
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="existing T-42 distillation worktree")
    parser.add_argument("--release", action="store_true", help="compare pinned releases to mirror")
    args = parser.parse_args()
    try:
        sys.exit(review(args.root, args.release))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"unknown mirror: {exc}", file=sys.stderr)
        sys.exit(2)
