"""T-48 only. One fresh and one resident-reset sample, one separate oracle."""
import base64
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time


def prompt(root):
    data = (root / "tekken.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c":
        raise ValueError("unexpected Tekken revision")
    spec = json.loads(data)
    bos, = [x["rank"] for x in spec["special_tokens"] if x["token_str"] == "<s>"]
    words = [b"The", b" capital", b" of", b" France", b" is"]
    wanted = {base64.b64encode(w).decode(): i for i, w in enumerate(words)}
    ids = [None]*len(words)
    for rank, item in enumerate(spec["vocab"][:262144-1000]):
        i = wanted.get(item["token_bytes"])
        if i is not None:
            if item["rank"] != rank or ids[i] is not None:
                raise ValueError("unexpected token rank")
            ids[i] = 1000+rank
    if None in ids:
        raise ValueError("missing token")
    return [bos, *ids]


def verify(ref, samples, n):
    rows = [list(map(int, row.split())) for row in ref.splitlines()]
    if len(rows) != 1 or len(rows[0]) != n or rows[0][:4] != [13125, 1046, 3339, 1460]:
        raise ValueError("Reference length or pinned prefix mismatch")
    if any(not 0 <= i < 262144 for i in rows[0]):
        raise ValueError("invalid Reference token")
    actual = [list(map(int, row.split())) for row in samples.splitlines()]
    if len(actual) != 2:
        raise ValueError("missing fresh/reset sample")
    for j, row in enumerate(actual):
        if len(row) != n:
            raise ValueError(f"sample {j} truncated")
        for i, (a,b) in enumerate(zip(rows[0], row)):
            if a != b:
                raise ValueError(f"first difference sample={j} pos={i} ref={a} actual={b}")


def verify_tiles(log, length):
    records = re.findall(r"^native_batch_gdp tiles=(\d+) chunk=(\d+)$", log, re.M)
    if len(records) != 2 or records[0] != records[1]:
        raise ValueError("missing or inconsistent GDP samples")
    tiles, chunk = map(int, records[0])
    if not 2 <= chunk <= 8 or tiles != 32 * (length // chunk + (length % chunk > 1)):
        raise ValueError("GDP dispatch count mismatch")


def main(exe, root, option=None):
    if option not in (None, "--batch-gdp"):
        raise ValueError("expected optional --batch-gdp")
    ids = prompt(Path(root))
    n = 32
    print("input", *ids, "fixed_outputs", n, flush=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith("KESTREL_")}

    def run(mode, settings):
        start = time.monotonic()
        capture = bool(option) and mode == "--native-bench"
        result = subprocess.run([exe, mode, str(n), root, *map(str, ids)],
                                env=settings, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE if capture else None,
                                text=True, timeout=120)
        if capture:
            print(result.stderr, file=sys.stderr, end="", flush=True)
        print(mode, "wall_s", time.monotonic()-start, flush=True)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        if capture:
            verify_tiles(result.stderr, len(ids))
        return result.stdout

    native_env = env.copy()
    if option:
        native_env["KESTREL_NATIVE_BATCH_GDP"] = "1"
    samples = run("--native-bench", native_env)
    ref = run("--resident-greedy", {**env, "KESTREL_FP8_KV":"1"})
    verify(ref, samples, n)
    print("native_pair matched=32 reset_matched=32", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
