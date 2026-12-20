"""Independent physical-order oracle and cache lifecycle regression tests."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import fixture as f
from official import require


def sha(data):
    return hashlib.sha256(data).hexdigest()


def physical_order(rows, groups):
    for tile in range(0, rows, 128):
        for block in range(0, groups, 4):
            for lane in range(32):
                for stripe in range(0, 128, 32):
                    for j in range(4):
                        yield (tile + lane + stripe) * groups + block + j


def reference(linear, groups):
    order = list(physical_order(len(linear) // groups, groups))
    require(sorted(order) == list(range(len(linear))), "non-bijective scale layout")
    require(order[533] == 33 * groups + 5, "tile anchor")
    return bytes(linear[i] for i in order)


def verify_cache(path, pairs):
    # Invert the actual cache, independent of the C++ placement formula.
    data = path.read_bytes().split(b"\n", 1)[1]
    for linear, groups in pairs:
        inverse = bytearray(len(linear))
        for pos, i in enumerate(physical_order(len(linear) // groups, groups)):
            inverse[i] = data[pos]
        require(inverse == linear, "scale inverse mismatch")
        data = data[len(linear):]
    require(not data, "unexpected cached payload")


def load(exe, root, cache, mode, rev, names, expected):
    # The loader flushes a line before hashing the output. Time through that
    # notification separately from the C++ in-process interval.
    start = time.perf_counter_ns()
    with subprocess.Popen([exe, root, cache, mode, rev, *names],
                          stdout=subprocess.PIPE, text=True) as process:
        timing = process.stdout.readline()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        hashes = process.stdout.read()
        require(process.wait() == 0, f"loader failed in mode {mode}")
    fields = dict(pair.split("=") for pair in (timing + hashes).split())
    fields["spawn_ready_ms"] = elapsed
    for i, (weight, scale) in enumerate(expected):
        require(fields.pop(f"weight{i}") == weight, "weight mismatch")
        require(fields.pop(f"scale{i}") == scale, "scale mismatch")
    return {k: float(v) if k.endswith("_ms") else int(v) for k, v in fields.items()}


def test(exe, root):
    # Two tiles per dimension and a different shard for each scale.
    linear = bytes(i % 251 for i in range(256 * 8))
    packed = bytes(range(256)) * 128
    f.DATA[f.W] = (f.A, "U8", [256, 128], packed)
    f.DATA[f.S] = (f.Z, "U8", [256, 8], linear)
    f.write(root)
    names = [f.W, f.P]
    expected = [(sha(packed), sha(reference(linear, 8))), (sha(f.DATA[f.P][3]), sha(f.DATA[f.Q][3]))]

    def run(mode, hit, revision="v1"):
        row = load(exe, root, root, mode, revision, names, expected)
        require(row["hit"] == hit, (mode, row))
        require(row["source_mx_scales"] == (0 if mode == "C" and hit else len(linear)), row)
        require(bool(row["cache_write"]) == (mode != "A" and not hit), row)

    run("A", 0)
    for mode in "BC":
        path = root / (mode + ".kplan")
        run(mode, 0)
        run(mode, 1)
        if mode == "C":
            verify_cache(path, [(linear, 8)])
        corrupt = bytearray(path.read_bytes())
        corrupt[-1] ^= 1
        path.write_bytes(corrupt)
        run(mode, 0)
        path.write_bytes(b"partial")
        run(mode, 0)
        run(mode, 0, "v2")
        run(mode, 1, "v2")
        swapped = load(exe, root, root, mode, "v2", names[::-1], expected[::-1])
        require(not swapped["hit"], "order not bound")
        (root / (mode + ".kplan.tmp.interrupted")).write_bytes(b"partial")
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda n: run(mode, 0, f"other{n}"), range(4)))
        run(mode, 0)
        run(mode, 1)

    # Preserve file length and mtime, change a scale in place.
    shard = root / f.Z
    state = shard.stat()
    with shard.open("r+b") as out:
        out.seek(-1, 2)
        out.write(b"\x7f")
    os.utime(shard, ns=(state.st_atime_ns, state.st_mtime_ns))
    expected[0] = sha(packed), sha(reference(linear[:-1] + b"\x7f", 8))
    run("C", 0)
    run("C", 1)
    shard.rename(root / "absent")
    bad = subprocess.run([exe, root, root, "C", "v1", *names], capture_output=True)
    require(bad.returncode == 1 and b"missing file" in bad.stderr, bad)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test(sys.argv[1], Path(d))
