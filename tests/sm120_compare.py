"""Linux, exclusive SM120 and a private full snapshot only. No global cache purge."""
import argparse
import csv
import ctypes
import mmap
import os
from pathlib import Path
import subprocess
import time

from official import REV, require

TOTAL = 63_283_851_710
PAGE = mmap.PAGESIZE
LIB = ctypes.CDLL(None, use_errno=True)
LIB.mmap.restype = ctypes.c_void_p


def resident(path, warm):
    size = path.stat().st_size
    with path.open("rb", buffering=0) as f:
        os.fsync(f.fileno())
        if warm:
            # Read all selected files before checking residency.
            buf = bytearray(8 << 20)
            while f.readinto(buf):
                pass
        else:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        address = ctypes.c_void_p(LIB.mmap(None, ctypes.c_size_t(size), mmap.PROT_READ,
                                          mmap.MAP_SHARED, f.fileno(), ctypes.c_longlong(0)))
        if address.value == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap")
        try:
            count = (size + PAGE - 1) // PAGE
            flags = (ctypes.c_ubyte * count)()
            if LIB.mincore(address, ctypes.c_size_t(size), flags):
                raise OSError(ctypes.get_errno(), "mincore")
            return bytes(flags).count(b"\x01"), count
        finally:
            LIB.munmap(address, ctypes.c_size_t(size))


def trial(args, stage, mode):
    files = [args.root / "params.json", *sorted(args.root.glob("consolidated*"))]
    if mode != "A":
        files.extend(args.cache.glob(f"full-{mode}.kplan"))
    if mode == "C":
        files.extend(sorted(args.cache.glob("scales-*.kplan")))
    counts = [resident(p, stage == "warm") for p in files]
    present, pages = map(sum, zip(*counts))
    # Record exact counts rather than claiming device-level cold storage.
    print(stage, mode, "resident", present, "of", pages, flush=True)
    start = time.perf_counter_ns()
    with subprocess.Popen([args.exe, args.root, args.cache, mode, REV],
                          stdout=subprocess.PIPE, text=True) as p:
        line = p.stdout.readline()
        wall = (time.perf_counter_ns() - start) / 1e6
        print(line.strip(), flush=True)
        check = p.stdout.read()
        require(p.wait() == 0, "device test failed")
    fields = dict(field.split("=") for field in (line + check).split())
    hit = stage != "first" and mode != "A"
    page_hits = 116 if hit and mode == "C" else 0
    require(int(fields["hit"]) == hit and int(fields["pages"]) == page_hits, fields)
    require(int(fields["payload"]) == TOTAL - page_hits * 256 * 98304, fields)
    require(int(fields["sent"]) == int(fields["verified_bytes"]) == TOTAL, fields)
    require(int(fields["exact_values"]) == 9437184, fields)
    return dict(stage=stage, present=present, total_pages=pages, spawn_ms=round(wall, 3), **fields)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(mode=0o700)
    with args.csv.open("x", newline="") as out:
        writer = None
        for stage, order in [("first", "ABC"), ("cold", "BCA"), ("warm", "CAB")]:
            for mode in order:
                row = trial(args, stage, mode)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row.keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                out.flush()


if __name__ == "__main__":
    main()
