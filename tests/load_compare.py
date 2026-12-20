"""Run in a private temporary directory only. Never evict system-wide pages."""
import argparse
import csv
import ctypes
import itertools
import mmap
import os
from pathlib import Path
import statistics
import sys
import tempfile

from load_cache import load, reference, sha, verify_cache
from official import EXPERT, PROJ, RANGES, REV, SHARDS, prepare, require

W2 = (4374887210, 4376558377, "c81760831925f3f6b843a691ce44eaab09b6d90b3e9edfbe92ac8c8b4d1de32f")
RANGES_BENCH = [*RANGES, W2]
NAMES = [EXPERT, EXPERT.replace(".w1.", ".w2."), PROJ + "weight"]
PAGE = mmap.PAGESIZE
LIB = ctypes.CDLL(None, use_errno=True)
LIB.mmap.restype = ctypes.c_void_p


def condition(spans, warm):
    """Check every page of the measured spans. No cache purge outside the trial."""
    resident = pages = 0
    for path, start, size in spans:
        offset = start // PAGE * PAGE
        length = start + size - offset
        with path.open("rb") as f:
            if not warm:
                os.fsync(f.fileno())
                if sys.platform == "linux":
                    os.posix_fadvise(f.fileno(), offset, length, os.POSIX_FADV_DONTNEED)
            # A writable shared mapping can change ctime and invalidate a good cache.
            ptr = ctypes.c_void_p(LIB.mmap(None, ctypes.c_size_t(length), mmap.PROT_READ,
                                           mmap.MAP_SHARED, f.fileno(), ctypes.c_int64(offset)))
            if ptr.value == ctypes.c_void_p(-1).value:
                raise OSError(ctypes.get_errno(), "mmap")
            try:
                if warm:
                    _ = ctypes.string_at(ptr, length)
                elif sys.platform == "darwin":
                    # Darwin MS_SYNC | MS_INVALIDATE, only this temporary mapping.
                    if LIB.msync(ptr, ctypes.c_size_t(length), 0x12):
                        raise OSError(ctypes.get_errno(), "msync")
                count = (length + PAGE - 1) // PAGE
                flags = (ctypes.c_ubyte * count)()
                if LIB.mincore(ptr, ctypes.c_size_t(length), flags):
                    raise OSError(ctypes.get_errno(), "mincore")
                resident += sum(v & 1 for v in flags)
                pages += count
            finally:
                LIB.munmap(ptr, ctypes.c_size_t(length))
    require(resident == (pages if warm else 0), f"page state mismatch: {resident}/{pages}")
    return resident, pages


def compare(args, root):
    _, _, samples = prepare(args, root, RANGES_BENCH)
    pairs, expected = [], []
    for start, groups in [(4373216042, 24), (W2[0], 128)]:
        raw = samples[start]
        weights, scales = raw[:1572864], raw[1572864:]
        require(len(scales) == 98304 and 255 not in scales, "invalid UE8M0")
        pairs.append((scales, groups))
        expected.append((sha(weights), sha(reference(scales, groups))))
    expected.append((sha(samples[564036502]), sha(samples[11569312])))
    shards = sorted(root.glob("*.safetensors"))
    spans = [(p, 0, p.stat().st_size) for p in sorted(root.glob("*.json"))]
    spans.extend((p, 0, spec[0]) for p, spec in zip(shards, SHARDS))
    metadata = sum(size for _, _, size in spans)
    # Coalesce adjacent w1/w2 to avoid counting the boundary page twice.
    spans.extend((shards[0], a, b - a + 1) for a, b, _ in RANGES[:2])
    spans.append((shards[0], RANGES[2][0], W2[1] - RANGES[2][0] + 1))
    permutations = list(itertools.permutations("ABC"))
    rows = []

    def trial(stage, repeat, mode, cache):
        artifact = cache / (mode + ".kplan")
        hit = stage in ("cold", "warm") and mode != "A"
        if stage == "rebuild":
            with artifact.open("r+b") as out:
                out.write(b"!")
        files = spans.copy()
        if artifact.exists():
            files.append((artifact, 0, artifact.stat().st_size))
        present, pages = condition(files, stage == "warm")
        row = load(args.exe, root, cache, mode, REV, NAMES, expected)
        skipped = hit and mode == "C"
        require(row["hit"] == hit, (mode, stage, row))
        require(row["source_mx_scales"] == (0 if skipped else 196608), row)
        require(row["source_payload"] == 6684672 - (196608 if skipped else 0), row)
        if mode == "C":
            verify_cache(artifact, pairs)
        size = artifact.stat().st_size if artifact.exists() else 0
        require(row["cache_write"] == (0 if hit else size), row)
        require(row["cache_read"] == (size if hit or stage == "rebuild" else 0), row)
        rows.append(dict(stage=stage, repeat=repeat, mode=mode, resident=present, pages=pages,
                         metadata_bytes=0 if hit else metadata, artifact_bytes=size, **row))

    for i, order in enumerate(permutations):
        cache = root / str(i)
        cache.mkdir()
        for stage in ["first", "cold", "rebuild"]:
            for mode in order:
                if stage != "rebuild" or mode != "A":
                    trial(stage, i, mode, cache)
        for j in range(5):
            for mode in permutations[(i + j) % 6]:
                trial("warm", 5*i + j, mode, cache)
    with args.output.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for stage in ["first", "cold", "warm", "rebuild"]:
        for mode in "ABC":
            selected = [r for r in rows if r["stage"] == stage and r["mode"] == mode]
            if not selected:
                continue
            print(stage, mode, len(selected), {
                k: round(statistics.median(r[k] for r in selected), 4)
                for k in ["spawn_ready_ms", "ready_ms", "index_ms", "read_ms", "tile_ms", "publish_ms",
                          "rss_bytes", "artifact_bytes"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.cache) as directory:
        compare(args, Path(directory))
