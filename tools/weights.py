"""Read-only Nano checkpoint preflight and SM120 preload verification (POSIX)."""
import argparse
from contextlib import ExitStack
from decimal import Decimal, InvalidOperation
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout as layout_id

REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REV = "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"
MANIFEST = Path(__file__).resolve().parents[1] / "tests/sm120.sha256"
MANIFEST_SHA = "f18b9b8a235a4864966a66cc40a1ce1c68e356562780b1d9c0d2f6416b7d7e93"
TOTAL = 63_283_851_710
COUNT = 60_861
MX = 29_696
EXACT = 9_437_184


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def unique_fields(pairs):
    fields = dict(pairs)
    require(len(fields) == len(pairs), "duplicate JSON field")
    return fields


def digest(data):
    return hashlib.sha256(data).hexdigest()


def elapsed(start):
    return round((time.monotonic() - start) * 1000, 3)


def hash_file(f):
    h = hashlib.sha256()
    f.seek(0)
    for chunk in iter(lambda: f.read(8 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def recipe():
    raw = MANIFEST.read_bytes()
    require(digest(raw) == MANIFEST_SHA, "unknown recipe manifest")
    return {name: sha for sha, name in (line.split() for line in raw.decode().splitlines())}


def identity(s):
    require(stat.S_ISREG(s.st_mode), "expected regular source file")
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def snapshot(root, files):
    extra = {p.name for p in root.glob("*.safetensors")} - files.keys()
    require(not extra, f"unrecognized shards: {sorted(extra)}")
    result = {}
    for name, f in files.items():
        info = identity(os.fstat(f.fileno()))
        require(info == identity((root / name).lstat()), f"replaced source: {name}")
        result[name] = info
    return dict(root=str(root), files=result)


def scan(root, inspect, official=True):
    rows = subprocess.check_output([inspect, root, "list"], text=True)
    tensors = {}
    for line in rows.splitlines():
        name, shard, dtype, dims, offset, size, scale = line.split("\t")
        require(name not in tensors, f"duplicate tensor: {name}")
        encoding = dtype
        if scale:
            encoding = "MXFP4-E2M1" if dtype == "U8" else "BF16+FP8-qscale"
        elif name.endswith(".weight_scale"):
            encoding = "UE8M0"
        elif name.endswith(".qscale_weight"):
            encoding = "F32-pow2"
        tensors[name] = dict(shard=shard, dtype=dtype, shape=list(map(int, dims.split(","))),
                             offset=int(offset), size=int(size), scale=scale, encoding=encoding,
                             format=encoding)
    if official:
        require(len(tensors) == COUNT and sum(t["size"] for t in tensors.values()) == TOTAL
                and sum(t["encoding"] == "MXFP4-E2M1" for t in tensors.values()) == MX,
                "unsupported Nano inventory")
    return tensors


def read(files, t):
    f = files[t["shard"]]
    f.seek(t["offset"])
    data = f.read(t["size"])
    require(len(data) == t["size"], f"short read: {t['shard']}")
    return data


def deep(root, inspect, files, tensors):
    # Check every scale, then independently reconstruct native blocks for each
    # expert matrix shape. Full device verification is a separate operation.
    samples = {}
    for name, t in tensors.items():
        if t["encoding"] == "UE8M0":
            require(255 not in read(files, t), f"NaN UE8M0: {name}")
        elif t["encoding"] == "F32-pow2":
            values = struct.iter_unpack("<f", read(files, t))
            require(all(math.frexp(x)[0] == 0.5 for x, in values), f"invalid qscale: {name}")
        elif t["encoding"] == "MXFP4-E2M1":
            samples.setdefault(tuple(t["shape"]), name)
    for name in samples.values():
        t = tensors[name]
        packed, scales = read(files, t), read(files, tensors[t["scale"]])
        blocks = subprocess.check_output([inspect, root, "blocks", name])
        require(len(blocks) == 17 * len(scales) and blocks[16::17] == scales
                and all(blocks[i::17] == packed[i::16] for i in range(16)),
                f"block roundtrip mismatch: {name}")
        # Compare independent nibble LUT against sign/exponent/mantissa arithmetic.
        pairing = tensors[name].get("nibble_pairing", "low-nibble-even")
        even_shift = 0 if pairing == "low-nibble-even" else 4
        for group in {0, len(scales) // 2, len(scales) - 1}:
            for i in range(32):
                shift = even_shift if i % 2 == 0 else 4 - even_shift
                code = (packed[group * 16 + i // 2] >> shift) & 15
                ref = (0., .5, 1., 1.5, 2., 3., 4., 6.)[code & 7]
                ref = math.ldexp(-ref if code & 8 else ref, scales[group] - 127)
                require(abs(ref) <= float.fromhex("0x1.fffffep127"), f"FP32 overflow: {name}")
                word = (blocks[group * 17 + i // 2] >> shift) & 15
                exp = (word >> 1) & 3
                value = math.ldexp(bool(exp) + (word & 1) / 2, max(0, exp - 1))
                actual = math.ldexp(-value if word & 8 else value, blocks[group * 17 + 16] - 127)
                require(struct.pack("<f", actual) == struct.pack("<f", ref),
                        f"E2M1 mismatch: {name}")
    return list(samples.values())


def publish(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        except OSError:
            Path(f.name).unlink(missing_ok=True)
            raise


def mapping_name(layout):
    try:
        return layout_id.select_mapping(layout)["name"]
    except layout_id.LayoutError:
        return "measured-partial"


def plan(lock, mode, layout):
    recorded = dict(schema=1, lock_sha256=digest(encode(lock)), sm=120, tp=1, rank=0,
                    revision=REV, kernel="kestrel-basalt/mistral5/bf16-mxfp4",
                    kernels=dict(experts="basalt.mistral5.mxfp4",
                                 projections="basalt.mistral5.bf16",
                                 gdp="basalt.mistral5.bf16",
                                 output="basalt.mistral5.bf16",
                                 restore="official.qscale_weight"),
                    mode=mode, index_cache=mode != "A",
                    values="native", mx_scales="CuTe-128x4", page_cache=mode == "C",
                    layout=layout, layout_id=layout_id.layout_id(layout),
                    mapping=mapping_name(layout))
    recorded["defaults"] = layout_id.make_kplan_defaults(recorded)
    return recorded


def refuse_converted(root):
    require(root.suffix != ".basalt" and not (root / "model.basalt").exists(),
            "refusing .basalt pack")
    extra = [p.name for p in root.iterdir() if p.suffix == ".basalt"]
    require(not extra, "refusing .basalt pack")


def check_content(files, source):
    start = time.monotonic()
    for name, sha in source["sha256"].items():
        require(hash_file(files[name]) == sha, f"SHA-256 mismatch: {name}")
    return elapsed(start)


def model_ir(source, tensors, layout):
    pairing = layout["mxfp4"]["nibble_pairing"]
    nibble_order = "low-first" if pairing == "low-nibble-even" else "high-first"
    return encode(dict(schema=1, content_id=digest(encode(source["sha256"])),
                       group_values=layout["group_values"], nibble_order=nibble_order,
                       layout=layout, layout_id=layout_id.layout_id(layout),
                       load_order=layout["load_order"], source_order=layout["source_order"],
                       tensors=tensors))


def check_tools(inspector, source):
    require(digest(inspector.read_bytes()) == source["inspector_sha256"], "inspector changed")
    require(digest(Path(__file__).read_bytes()) == source["tool_sha256"], "weights tool changed")


def prepare(root, inspect, files, source, cache, mode):
    hash_ms = check_content(files, source)
    start = time.monotonic()
    tensors = scan(root, inspect)
    layout = layout_id.measure_layout(root, tensors)
    pairing = layout["mxfp4"]["nibble_pairing"]
    for row in tensors.values():
        if row["encoding"] == "MXFP4-E2M1":
            row["nibble_pairing"] = pairing
    try:
        layout_id.bind_tensor_formats(layout_id.read_params(root), tensors, layout)
    except layout_id.LayoutError as exc:
        raise ValueError(str(exc)) from exc
    scan_ms = elapsed(start)
    start = time.monotonic()
    samples = deep(root, inspect, files, tensors)
    deep_ms = elapsed(start)
    start = time.monotonic()
    ir = model_ir(source, tensors, layout)
    lock = dict(source, ir_sha256=digest(ir), checked_shapes=samples)
    require(source["location"] == snapshot(root, files), "changed during preparation")
    check_tools(inspect, source)
    publish(cache / "model.kir", ir)
    publish(cache / "model.lock", encode(lock))
    publish(cache / "execution.kplan", encode(plan(lock, mode, layout)))
    return dict(tensors=COUNT, scope="host-deep", samples=samples, hash_ms=hash_ms,
                scan_ms=scan_ms, numeric_ms=deep_ms, publish_ms=elapsed(start))


def consume(cache, source, mode):
    lock = json.loads((cache / "model.lock").read_bytes(), object_pairs_hook=unique_fields)
    require(isinstance(lock, dict) and all(lock.get(k) == v for k, v in source.items()),
            "stale model.lock, prepare again")
    kir_raw = (cache / "model.kir").read_bytes()
    require(digest(kir_raw) == lock.get("ir_sha256"), "corrupt IR")
    kir = json.loads(kir_raw, object_pairs_hook=unique_fields)
    layout = kir.get("layout")
    require(isinstance(layout, dict) and kir.get("layout_id") == layout_id.layout_id(layout),
            "KIR layout identity is missing, prepare again")
    raw = (cache / "execution.kplan").read_bytes()
    require(raw == encode(plan(lock, mode, layout)), "invalid execution plan, prepare again")
    recorded = json.loads(raw)
    try:
        layout_id.require_tensor_formats(kir, recorded)
        layout_id.read_kplan_defaults(recorded)
    except layout_id.LayoutError as exc:
        raise ValueError(str(exc)) from exc
    return recorded


def hardware():
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,compute_cap,driver_version",
                                    "--format=csv,noheader"], text=True).splitlines()
    require(len(rows) == 1, "require one isolated SM120 device")
    uuid, name, cap, driver = map(str.strip, rows[0].split(","))
    # nvidia-smi may return a diagnostic instead of a field even on success.
    require(re.fullmatch(r"GPU-[0-9a-fA-F]+(?:-[0-9a-fA-F]+)*", uuid) and cap == "12.0"
            and all(value and value.casefold() != "n/a" and not value.startswith("[")
                    for value in (name, driver)), "unsupported GPU")
    require(os.environ.get("CUDA_VISIBLE_DEVICES", "0") in ("0", uuid), "GPU selection mismatch")
    return dict(uuid=uuid, name=name, sm=cap, driver=driver)


def free_memory(gpu):
    raw = subprocess.check_output(["nvidia-smi", "--id=" + gpu["uuid"],
                                   "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                  text=True).strip()
    require(raw.isascii() and raw.isdecimal() and int(raw) < 1 << 44, "invalid free VRAM")
    lines = Path("/proc/meminfo").read_text().splitlines()
    readings = [line.split() for line in lines if line.lstrip().startswith("MemAvailable:")]
    require(len(readings) == 1, "missing or ambiguous MemAvailable")
    fields = readings[0]
    require(len(fields) == 3 and fields[0] == "MemAvailable:" and fields[2] == "kB"
            and fields[1].isascii() and fields[1].isdecimal() and int(fields[1]) < 1 << 54,
            "invalid MemAvailable")
    return int(raw) << 20, int(fields[1]) << 10


def budget(args, files, source, inspector):
    # Only native resident weights have this allocation layout. Never publish
    # a validation receipt or reuse an old memory reading for admission.
    p = consume(args.cache, source, "A")
    hash_ms = check_content(files, source)
    tensors = scan(args.root, inspector)
    try:
        layout = layout_id.measure_layout(args.root, tensors)
    except layout_id.LayoutError as exc:
        raise ValueError("KIR does not match source") from exc
    pairing = layout["mxfp4"]["nibble_pairing"]
    for row in tensors.values():
        if row["encoding"] == "MXFP4-E2M1":
            row["nibble_pairing"] = pairing
    try:
        layout_id.bind_tensor_formats(layout_id.read_params(args.root), tensors, layout)
    except layout_id.LayoutError as exc:
        raise ValueError("KIR does not match source") from exc
    ir = model_ir(source, tensors, layout)
    require(ir == (args.cache / "model.kir").read_bytes(), "KIR does not match source")
    gpu = hardware()
    raw = subprocess.check_output([inspector, args.root, "budget", str(args.context),
                                   str(args.slots), str(args.extra_bytes), str(args.reserve_bytes)])
    b = json.loads(raw, object_pairs_hook=unique_fields)
    # Independent layout check for the pinned Nano revision. A balanced
    # undercount can still satisfy the total reported by the inspector.
    count = (args.context + 15) // 16
    # Each slot owns whole pages. The last physical row must fit the signed
    # index used by PagedVector::pair even when a legacy inspector omits it.
    require(count * args.slots * 16 <= 1 << 31, "invalid budget report: physical KV row index")
    pages = count * 83_456
    tables = ((count * 4 + 255) // 256) * 256
    scores = 4 * args.context if args.context > 2048 else 0
    # Resident workspace, short scratch with flag, and selected scratch.
    per_slot = 69_681_184 + 16_452 + 24_644 + pages + tables + scores
    require(isinstance(b, dict) and set(b) == {"weights", "pages", "tables", "delta",
            "per_slot", "required"} and all(type(v) is int and v > 0 for v in b.values())
            and b["required"] == b["weights"] + args.slots*b["per_slot"]
            + args.extra_bytes + args.reserve_bytes and b["required"] < 1 << 64
            and b["weights"] == 63_283_852_200 and b["per_slot"] == per_slot
            and b["pages"] == pages * args.slots and b["tables"] == tables * args.slots
            and b["delta"] == 32 * 247_296 * 8 * args.slots,
            "invalid budget report")
    require(consume(args.cache, source, "A") == p and hardware() == gpu, "changed during budget")
    free, host = free_memory(gpu)
    # The external memory probe can outlive the plan it is sizing.
    require(consume(args.cache, source, "A") == p, "changed during budget")
    check_tools(inspector, source)
    staging = 4 << 20
    require(host >= staging, f"insufficient host staging: need {staging}, free {host}")
    require(free >= b["required"], f"insufficient VRAM: need {b['required']}, free {free}, "
            f"short {b['required'] - free}")
    return dict(scope="preload-estimate-only", hash_ms=hash_ms, gpu=gpu,
                plan=p, kir_sha256=digest(ir), context=args.context, slots=args.slots,
                extra_bytes=args.extra_bytes, reserve_bytes=args.reserve_bytes,
                host_staging_bytes=staging, host_available_bytes=host, free_vram_bytes=free,
                estimated_bytes=b, margin_bytes=free-b["required"])


def preload(binary, root, cache, mode):
    output = subprocess.check_output([binary, root, cache, mode, REV], text=True)
    ready, check = output.removesuffix("\n").split("\n")
    fields = {}
    for token in ready.split(" "):
        key, value = token.split("=")
        require(key not in fields, "duplicate field")
        fields[key] = value
    require(check == f"exact_values={EXACT} verified_bytes={TOTAL}" and
            fields.get("mode") == mode and fields.get("sent") == str(TOTAL),
            "incomplete SM120 verification")
    # bench/full.cpp emits a complete first line even when no cache is used.
    times = ("index_ms", "init_ms", "io_ms", "cache_ms", "publish_ms",
             "layout_ms", "h2d_ms", "ready_ms")
    counters = ("hit", "pages", "payload", "cache_read", "written", "sent",
                "rss_kib", "free_before", "free_after", "capacity", "storage_read")
    for key in times:
        raw = fields.get(key, "")
        require(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", raw)
                and math.isfinite(float(raw)), f"invalid timing: {key}")
    # Distinct producer timestamps can round to the same binary float.
    try:
        ready_ms = Decimal(fields["ready_ms"])
        require(float(ready_ms) > 0 and all(Decimal(fields[k]) <= ready_ms for k in times),
                "invalid ready time")
        # Only B confines all cache work to the index interval. Compare
        # individual rounded durations rather than summing them.
        if mode == "B":
            for name in ("cache_ms", "publish_ms"):
                require(Decimal(fields[name]) <= Decimal(fields["index_ms"]),
                        f"{name} exceeds index_ms")
    except InvalidOperation as exc:
        raise ValueError("invalid ready time") from exc
    # bench/full.cpp measures both snapshots while holding the same device.
    # Other allocations can change, so do not infer usage from the difference.
    values = {}
    for key in counters:
        raw = fields.get(key, "")
        label = "device memory" if key in ("free_before", "free_after", "capacity") else "counter"
        require(re.fullmatch(r"[0-9]{1,20}", raw) and int(raw) < 1 << 64,
                f"invalid {label}: {key}")
        values[key] = int(raw)
    require(set(fields) == {"mode", *times, *counters}, "unexpected preload field")
    require(values["rss_kib"] > 0, "missing peak host RSS: rss_kib must be positive")
    require(TOTAL + (64 << 20) < values["free_before"] <= values["capacity"]
            and values["free_after"] + TOTAL <= values["capacity"],
            "inconsistent device memory")
    # Mode C can recover from a partially populated scale cache.
    pages = values["pages"]
    page_bytes = 256 * 98304
    total_pages = 116 if mode == "C" else 0
    require(values["hit"] <= int(mode != "A") and pages <= total_pages
            and values["payload"] == TOTAL - pages * page_bytes,
            "inconsistent preload payload")
    if mode == "A":
        require(values["cache_read"] == values["written"] == 0, "unexpected cache traffic")
        require(Decimal(fields["cache_ms"]).is_zero(), "unexpected cache_ms without cache")
    else:
        # Each blob includes a 128-byte header. The index has variable length,
        # and reads can also include corrupt blobs that were later rebuilt.
        hit = values["hit"]
        # A recovered index is never published again. Only missing scale
        # pages contribute writes, even if a corrupt blob inflated reads.
        scale_writes = (total_pages - pages) * (page_bytes + 128)
        # plan.cpp attempts one index and each scale blob once. A corrupt
        # miss can still count bytes read, up to the same per-blob limit.
        blob_limit = 64 << 20
        scale_reads = pages * (page_bytes + 128)
        max_read = scale_reads + (1 + total_pages - pages) * blob_limit
        require(hit * 128 + scale_reads <= values["cache_read"] <= max_read
                and (values["written"] == scale_writes if hit
                     else scale_writes + 128 <= values["written"] <= scale_writes + blob_limit),
                "inconsistent cache traffic")
    # In full.cpp the index and scale pages recover independently. A full
    # set of scales skips layout even if the index still needs publishing.
    if not values["written"]:
        require(Decimal(fields["publish_ms"]).is_zero(), "unexpected publish_ms without writes")
    if mode == "C" and pages == total_pages:
        require(Decimal(fields["layout_ms"]).is_zero(), "unexpected layout_ms on full scale hit")
    return dict(ready=fields, exact_values=EXACT, verified_bytes=TOTAL)


def verify(args, files, source, binary):
    root, cache = args.root, args.cache
    p = consume(cache, source, args.mode)
    hash_ms = None if args.immutable else check_content(files, source)
    gpu = hardware()
    key = dict(plan=p, gpu=gpu, binary_sha256=digest(binary.read_bytes()))
    receipt = cache / "validation.json"
    expected = dict(key=key, scope="SM120-upload-readback-and-expert-sample",
                    exact_values=EXACT, verified_bytes=TOTAL)
    require(source["location"] == snapshot(root, files), "changed before preload")
    # The seven-file hash and GPU query can outlive the initial plan check.
    # Bind both receipt reuse and a fresh upload to the same current plan.
    require(consume(cache, source, args.mode) == p, "plan changed before preload")
    if args.reuse:
        require(receipt.read_bytes() == encode(expected), "no matching preload verification")
        check_tools(args.build / "kestrel-inspect", source)
        return dict(reused=True, scope=expected["scope"], hash_ms=hash_ms)
    publish(receipt, encode(dict(status="pending")))
    start = time.monotonic()
    result = preload(binary, root, cache, p["mode"])
    preload_ms = elapsed(start)
    require(source["location"] == snapshot(root, files) and hardware() == gpu
            and digest(binary.read_bytes()) == key["binary_sha256"]
            and consume(cache, source, args.mode) == p, "changed during preload")
    check_tools(args.build / "kestrel-inspect", source)
    publish(receipt, encode(expected))
    return dict(reused=False, hash_ms=hash_ms, preload_and_check_ms=preload_ms, **result)


def run(args):
    start = time.monotonic()
    root = args.root = args.root.resolve(strict=True)
    refuse_converted(root)
    args.build = args.build.resolve(strict=True)
    inspector = args.build / "kestrel-inspect"
    hashes = recipe()
    with ExitStack() as stack:
        files = {}
        for name in hashes:
            path = root / name
            require(stat.S_ISREG(path.lstat().st_mode), f"not a regular file: {name}")
            files[name] = stack.enter_context(path.open("rb"))
        before = snapshot(root, files)
        if args.action == "scan":
            ts = scan(root, inspector)
            result = dict(tensors=len(ts), payload=TOTAL, scope="metadata-only")
        else:
            cache = args.cache = args.cache.resolve()
            require(cache != root and root not in cache.parents and cache not in root.parents,
                    "use a separate private cache")
            if args.action == "prepare":
                cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            info = cache.stat()
            require(info.st_uid == os.getuid() and not info.st_mode & 0o077, "private cache required")
            fd = os.open(cache, os.O_DIRECTORY | os.O_RDONLY)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for path in cache.iterdir():
                s = path.lstat()
                require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1, f"unsafe cache entry: {path}")
            marker = cache / ".kestrel-weights-v1"
            if args.action == "prepare" and not any(cache.iterdir()):
                publish(marker, REPO.encode())
            require(marker.is_file() and marker.read_bytes() == REPO.encode(),
                    "use an empty or previously initialized Kestrel weights cache")
            source = dict(schema=1, repo=REPO, revision=REV, location=before, sha256=hashes,
                          tool_sha256=digest(Path(__file__).read_bytes()),
                          inspector_sha256=digest(inspector.read_bytes()))
            if args.action == "prepare":
                publish(cache / "validation.json", encode(dict(status="pending")))
                publish(cache / "model.lock", encode(dict(status="pending")))
                result = prepare(root, inspector, files, source, cache, args.mode)
            elif args.action == "budget":
                result = budget(args, files, source, inspector)
            else:
                result = verify(args, files, source, args.build / "kestrel-sm120")
        require(before == snapshot(root, files), "source changed")
    return dict(result, elapsed_ms=elapsed(start))


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("scan", "prepare", "budget", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--mode", choices=("A", "B", "C"), default="A")
    parser.add_argument("--immutable", action="store_true", help="trusted immutable snapshot only")
    parser.add_argument("--reuse", action="store_true", help="only check a previous GPU receipt")
    for name in ("context", "slots", "extra-bytes", "reserve-bytes"):
        parser.add_argument("--" + name, type=int)
    args = parser.parse_args(argv)
    sizing = (args.context, args.slots, args.extra_bytes, args.reserve_bytes)
    if args.action == "budget":
        if (args.mode != "A" or None in sizing or not 1 <= args.context <= 262144
                or args.slots < 1 or min(args.extra_bytes, args.reserve_bytes) < 0):
            parser.error("budget needs mode A, --context, --slots, --extra-bytes and --reserve-bytes")
    elif any(x is not None for x in sizing):
        parser.error("capacity options require budget")
    if args.action != "scan" and not args.cache:
        parser.error("--cache required")
    if args.action != "verify" and (args.reuse or args.immutable):
        parser.error("--reuse and --immutable require verify")
    return run(args)


if __name__ == "__main__":
    try:
        print(json.dumps(main(sys.argv[1:]), allow_nan=False))
    except (OSError, ValueError, OverflowError, subprocess.CalledProcessError) as exc:
        sys.exit(f"weights: {exc}")
