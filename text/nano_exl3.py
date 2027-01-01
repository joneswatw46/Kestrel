"""Nano EXL3 directory checks and startup plan. Additive Nano path; Muse is untouched."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import layout as layout_id  # noqa: E402

KERNEL = "kestrel-basalt/mistral5/exl3-mixed"
KERNEL_UNIFORM = "kestrel-basalt/mistral5/exl3"
MAPPING = "nano-exl3-mul1"
REPO = "turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3"
KERNELS = {
    "experts": "basalt.mistral5.exl3",
    "projections": "basalt.mistral5.exl3",
    "gdp": "basalt.mistral5.exl3",
    "output": "basalt.mistral5.exl3",
    "restore": "none",
}
REQUIRED = (
    "config.json",
    "quantization_config.json",
    "model.safetensors.index.json",
    "tekken.json",
)
PLAN_FILES = ("model.lock", "model.kir", "execution.kplan")


class NanoExl3Error(ValueError):
    """The path is not a usable Nano EXL3 directory."""


def looks_like_nano_exl3_dir(path: Path) -> bool:
    root = Path(path)
    if not root.is_dir():
        return False
    manifest = root / "kestrel.manifest"
    if manifest.is_file():
        try:
            packed = json.loads(manifest.read_text())
        except (OSError, json.JSONDecodeError):
            return False
        return isinstance(packed, dict) and packed.get("family") == "nano-exl3"
    if (root / "params.json").is_file():
        return False
    if not all((root / name).is_file() for name in REQUIRED):
        return False
    try:
        head = (root / "quantization_config.json").read_bytes()[:256].decode("utf-8", "replace")
    except OSError:
        return False
    return '"quant_method"' in head and "exl3" in head


def refuse_basalt(path: Path) -> None:
    text = str(path)
    if text.endswith(".basalt") or ".basalt/" in text or path.name.endswith(".basalt"):
        raise NanoExl3Error("refusing .basalt pack")
    if path.is_dir():
        if (path / "model.basalt").exists():
            raise NanoExl3Error("refusing .basalt pack")
        for entry in path.iterdir():
            if entry.name.endswith(".basalt"):
                raise NanoExl3Error("refusing .basalt pack")


def require_nano_exl3_dir(path: str | Path) -> Path:
    root = Path(path)
    refuse_basalt(root)
    if not root.is_dir():
        raise NanoExl3Error("model directory missing")
    if not looks_like_nano_exl3_dir(root):
        raise NanoExl3Error("not a Nano EXL3 directory")
    shards = [p for p in root.iterdir() if p.name.startswith("model-") and p.name.endswith(".safetensors")]
    if not shards:
        raise NanoExl3Error("missing Nano EXL3 safetensors shard")
    refuse_basalt(root)
    return root.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def named_files(root: Path) -> list[str]:
    names = list(REQUIRED)
    names.extend(sorted(p.name for p in root.iterdir()
                        if p.name.startswith("model-") and p.name.endswith(".safetensors")))
    return names


def hash_files(root: Path) -> dict[str, str]:
    names = named_files(root)
    if not names:
        return {}
    workers = min(8, len(names))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        digests = list(pool.map(lambda name: _sha256(root / name), names))
    return dict(zip(names, digests))


def _file_identity(path: Path) -> dict[str, int]:
    info = path.stat()
    return dict(dev=info.st_dev, ino=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def _identities(root: Path) -> dict[str, dict[str, int]]:
    return {name: _file_identity(root / name) for name in named_files(root)}


def _timestamps_are_coarse(identities: dict[str, dict[str, int]]) -> bool:
    for row in identities.values():
        if int(row["mtime_ns"]) % 1_000_000_000 == 0 and int(row["ctime_ns"]) % 1_000_000_000 == 0:
            return True
    return False


def _read_receipt(plan_dir: Path, root: Path, names: list[str]) -> dict | None:
    path = plan_dir / "hash.receipt"
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict) or obj.get("schema") != 1:
        return None
    if obj.get("root") != str(root.resolve()):
        return None
    files = obj.get("files")
    if not isinstance(files, dict) or set(files) != set(names):
        return None
    return files


def write_hash_receipt(plan_dir: Path, root: Path, hashes: dict[str, str],
                       identities: dict[str, dict[str, int]]) -> None:
    files = {name: dict(identities[name], sha256=hashes[name]) for name in hashes}
    payload = json.dumps(dict(schema=1, root=str(root.resolve()), files=files),
                         sort_keys=True, separators=(",", ":")).encode()
    tmp = plan_dir / "hash.receipt.tmp"
    tmp.write_bytes(payload)
    tmp.replace(plan_dir / "hash.receipt")


def exl3_digests(root: Path, plan_dir: Path) -> tuple[dict[str, str], bool, dict[str, dict[str, int]]]:
    """Reuse hash.receipt when EXL3 file identity is unchanged."""
    names = named_files(root)
    identities = _identities(root)
    started = time.perf_counter()
    if not _timestamps_are_coarse(identities):
        recorded = _read_receipt(plan_dir, root, names)
        if recorded is not None:
            hashes = {}
            reused = True
            for name in names:
                row = recorded.get(name)
                if not isinstance(row, dict) or any(row.get(key) != identities[name][key] for key in identities[name]):
                    reused = False
                    break
                sha = row.get("sha256")
                if not isinstance(sha, str) or len(sha) != 64:
                    reused = False
                    break
                hashes[name] = sha
            if reused:
                print(f"kestrel-plan: receipt reused {(time.perf_counter() - started) * 1000:.3f} ms",
                      file=sys.stderr)
                return hashes, True, identities
    hashes = hash_files(root)
    after = _identities(root)
    if after != identities:
        raise NanoExl3Error("source changed during hash")
    print(f"kestrel-plan: rehashed {(time.perf_counter() - started) * 1000:.3f} ms", file=sys.stderr)
    return hashes, False, identities


def _plan_dir(root: Path, cache: Path | None) -> Path:
    if cache is None:
        return root
    return Path(cache)


def _has_plan(path: Path) -> bool:
    return all((path / name).is_file() for name in PLAN_FILES)


def _kernel_for(root: Path) -> str:
    try:
        cfg = json.loads((root / "quantization_config.json").read_text())
    except (OSError, json.JSONDecodeError):
        return KERNEL
    bits = cfg.get("bits")
    if isinstance(bits, (int, float)) and abs(float(bits) - round(float(bits))) < 1e-9:
        return KERNEL_UNIFORM
    return KERNEL


def _authoritative_plan_dir(root: Path, cache: Path | None) -> Path | None:
    if _has_plan(root):
        return root
    if cache is not None and _has_plan(cache):
        return cache
    return None


def _missing_layout_id(dest: Path) -> bool:
    try:
        plan = json.loads((dest / "execution.kplan").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    defaults = plan.get("defaults") if isinstance(plan, dict) else None
    return not isinstance(plan, dict) or not plan.get("layout_id") or not isinstance(defaults, dict) or not defaults.get("layout_id")


def create_plan(root: Path, cache_dir: str | Path | None, *, pin_official: bool,
                unpinned: bool = False, dest: Path | None = None) -> Path:
    root = require_nano_exl3_dir(root)
    cache = Path(cache_dir) if cache_dir else None
    dest = Path(dest) if dest is not None else _plan_dir(root, cache)
    dest.mkdir(parents=True, exist_ok=True)
    refuse_basalt(dest)
    identities = _identities(root)
    hashes = hash_files(root)
    if _identities(root) != identities:
        raise NanoExl3Error("source changed during hash")
    index = json.loads((root / "model.safetensors.index.json").read_text())
    weight_map = index.get("weight_map") or {}
    tensors = []
    for name in sorted(weight_map):
        tensors.append({
            "name": name,
            "shard": weight_map[name],
            "format": "EXL3" if name.endswith((".trellis", ".suh", ".svh", ".mul1", ".signs")) else "native",
        })
    load_order = [t["name"] for t in tensors]
    source_order = named_files(root)
    layout = layout_id.nano_exl3_layout_template(
        source_order=source_order,
        load_order=load_order,
        tensor_formats={t["name"]: t["format"] for t in tensors},
    )
    identity = layout_id.layout_id(layout)
    kir = {
        "format": "kestrel.kir.v1",
        "family": "mistral5",
        "mapping": MAPPING,
        "content_id": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "tensors": tensors,
        "load_order": load_order,
        "source_order": source_order,
        "layout": layout,
        "layout_id": identity,
    }
    kir_raw = json.dumps(kir, separators=(",", ":"), sort_keys=True).encode()
    lock = {
        "repo": REPO,
        "revision": "sc_3.12bpw",
        "files": hashes,
        "ir_sha256": hashlib.sha256(kir_raw).hexdigest(),
        "format": "exl3",
        "codebook": "mul1",
    }
    if unpinned:
        lock["unpinned"] = True
    lock_raw = json.dumps(lock, separators=(",", ":"), sort_keys=True).encode()
    kernel = _kernel_for(root)
    plan = {
        "revision": "sc_3.12bpw",
        "sm": 120,
        "tp": 1,
        "rank": 0,
        "kernel": kernel,
        "kernels": dict(KERNELS),
        "mapping": MAPPING,
        "layout": layout,
        "layout_id": identity,
        "mode": "A",
        "values": "native",
        "lock_sha256": hashlib.sha256(lock_raw).hexdigest(),
    }
    plan["defaults"] = layout_id.make_kplan_defaults(plan)
    (dest / "model.lock").write_bytes(lock_raw)
    (dest / "model.kir").write_bytes(kir_raw)
    (dest / "execution.kplan").write_bytes(json.dumps(plan, separators=(",", ":"), sort_keys=True).encode())
    try:
        write_hash_receipt(dest, root, hashes, identities)
    except OSError:
        pass
    _ = pin_official
    return dest


def verify_plan(root: Path, cache_dir: str | Path | None, *, pin_official: bool,
                unpinned: bool = False) -> Path:
    root = require_nano_exl3_dir(root)
    cache = Path(cache_dir) if cache_dir else None
    dest = _authoritative_plan_dir(root, cache)
    if dest is None:
        raise NanoExl3Error("missing model.lock, model.kir, or execution.kplan")
    refuse_basalt(dest)
    if unpinned:
        from text.plan import refuse_unpinned_official_cache
        refuse_unpinned_official_cache(root, cache)
    lock = json.loads((dest / "model.lock").read_text())
    marked = lock.get("unpinned") is True
    if pin_official and marked:
        raise NanoExl3Error("unpinned plan cannot be used by a pinned launch")
    if unpinned and not marked:
        raise NanoExl3Error("pinned plan cannot be used by an unpinned launch")
    from text.plan import remember_process_verify, try_reuse_process_verify

    identities_now = _identities(root)
    cached = try_reuse_process_verify(root, cache, pin_official, None, identities_now, unpinned)
    if cached is not None and cached.get("hashes") and not _timestamps_are_coarse(identities_now):
        hashes = dict(cached["hashes"])
        reused = True
        identities = identities_now
        print("kestrel-plan: process verify reused", file=sys.stderr)
    else:
        hashes, reused, identities = exl3_digests(root, dest)
    if lock.get("files") != hashes:
        raise NanoExl3Error("hash mismatch: Nano EXL3 files")
    expected_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if lock.get("format") != "exl3" or lock.get("codebook") != "mul1":
        raise NanoExl3Error("model.lock is not the Nano EXL3 mul1 format")
    if _missing_layout_id(dest):
        create_plan(root, cache_dir, pin_official=pin_official, unpinned=marked, dest=dest)
        lock = json.loads((dest / "model.lock").read_text())
    kir = json.loads((dest / "model.kir").read_text())
    plan = json.loads((dest / "execution.kplan").read_text())
    if kir.get("content_id") != expected_id:
        raise NanoExl3Error("hash mismatch: model.kir content_id")
    kir_raw = (dest / "model.kir").read_bytes()
    if lock.get("ir_sha256") != hashlib.sha256(kir_raw).hexdigest():
        raise NanoExl3Error("hash mismatch: model.kir")
    if kir.get("mapping") != MAPPING:
        raise NanoExl3Error("model.kir mapping is not nano-exl3-mul1")
    layout = kir.get("layout")
    if not isinstance(layout, dict) or plan.get("layout") != layout:
        raise NanoExl3Error("execution.kplan layout identity does not match model.kir")
    identity = layout_id.layout_id(layout)
    if kir.get("layout_id") != identity or plan.get("layout_id") != identity:
        raise NanoExl3Error("layout identity mismatch: layout_id")
    kernel = plan.get("kernel")
    kernels = plan.get("kernels") or {}
    if kernel not in (KERNEL, KERNEL_UNIFORM):
        raise NanoExl3Error("execution.kplan kernel names are not the native EXL3 path")
    if any(kernels.get(k) != v for k, v in KERNELS.items()):
        raise NanoExl3Error("execution.kplan kernel names are not the native EXL3 path")
    if isinstance(kernel, str) and "mxfp8" in kernel:
        raise NanoExl3Error("execution.kplan kernel names refuse MXFP8 rewrite")
    defaults = plan.get("defaults") or {}
    if defaults.get("kernel") != kernel or defaults.get("mapping") != MAPPING or defaults.get("rewrite") != "none":
        raise NanoExl3Error("execution.kplan defaults are not the native EXL3 path")
    if defaults.get("layout_id") != identity:
        raise NanoExl3Error("execution.kplan layout default does not match the plan")
    try:
        layout_id.read_kplan_defaults(plan)
    except layout_id.LayoutError as exc:
        raise NanoExl3Error(str(exc)) from exc
    lock_raw = (dest / "model.lock").read_bytes()
    if plan.get("lock_sha256") != hashlib.sha256(lock_raw).hexdigest():
        raise NanoExl3Error("hash mismatch: model.lock")
    if _identities(root) != identities:
        raise NanoExl3Error("source changed during hash")
    if not reused:
        try:
            write_hash_receipt(dest, root, hashes, identities)
        except OSError:
            pass
    remember_process_verify(root, cache, pin_official, None, dest, identities, hashes, unpinned=unpinned)
    _ = pin_official
    return dest


def ensure_plan(root: Path, cache_dir: str | Path | None, *, pin_official: bool,
                unpinned: bool = False) -> Path:
    root = require_nano_exl3_dir(root)
    cache = Path(cache_dir) if cache_dir else None
    if _authoritative_plan_dir(root, cache) is not None:
        return verify_plan(root, cache_dir, pin_official=pin_official, unpinned=unpinned)
    return create_plan(root, cache_dir, pin_official=pin_official, unpinned=unpinned)


def autotune_format_key(root: Path) -> list[str]:
    """Format and file hashes for the autotune identity of a Nano EXL3 directory."""
    plan_dir = _authoritative_plan_dir(root, None) or root
    hashes, _reused, _identities = exl3_digests(root, plan_dir)
    return ["exl3", "mul1", KERNEL] + [f"{name}:{digest}" for name, digest in hashes.items()]
