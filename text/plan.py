"""Product gate for model.lock, model.kir, and execution.kplan."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

from text.official import OFFICIAL, OfficialDirError, refuse_basalt

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import layout as layout_id  # noqa: E402
import weights as weights_tool  # noqa: E402

REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REV = "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"
KERNEL = "kestrel-basalt/mistral5/bf16-mxfp4"
KERNELS = {
    "experts": "basalt.mistral5.mxfp4",
    "projections": "basalt.mistral5.bf16",
    "gdp": "basalt.mistral5.bf16",
    "output": "basalt.mistral5.bf16",
    "restore": "official.qscale_weight",
}
PLAN_FILES = ("model.lock", "model.kir", "execution.kplan")
MANIFEST = Path(__file__).resolve().parents[1] / "tests" / "sm120.sha256"


class PlanError(OfficialDirError):
    """The intermediate layer is missing or does not match the model directory."""


def encode(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise PlanError("duplicate JSON field")
    return fields


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def official_hashes() -> dict[str, str]:
    rows = {}
    for line in MANIFEST.read_text().splitlines():
        sha, name = line.split()
        rows[name] = sha
    if set(rows) != set(OFFICIAL):
        raise PlanError("unknown recipe manifest")
    return rows


def default_cache() -> Path | None:
    env = os.environ.get("KESTREL_CACHE")
    return Path(env) if env else None


def _has_plan(directory: Path) -> bool:
    return directory.is_dir() and all((directory / name).is_file() for name in PLAN_FILES)


def find_plan_dir(model_dir: Path, cache_dir: Path | None) -> Path:
    if _has_plan(model_dir):
        return model_dir
    if cache_dir is not None and _has_plan(cache_dir):
        return cache_dir
    for name in PLAN_FILES:
        in_model = (model_dir / name).is_file()
        in_cache = cache_dir is not None and (cache_dir / name).is_file()
        if not in_model and not in_cache:
            raise PlanError(f"missing {name}")
    raise PlanError("missing model.lock, model.kir, or execution.kplan")


def _plan_file_present(model_dir: Path, cache_dir: Path | None, name: str) -> bool:
    if (model_dir / name).is_file():
        return True
    return cache_dir is not None and (cache_dir / name).is_file()


def plan_complete(model_dir: Path, cache_dir: Path | None) -> bool:
    return _has_plan(model_dir) or (cache_dir is not None and _has_plan(cache_dir))


def any_plan_file(model_dir: Path, cache_dir: Path | None) -> bool:
    return any(_plan_file_present(model_dir, cache_dir, name) for name in PLAN_FILES)


def find_inspect(given: str | Path | None = None) -> Path:
    if given:
        path = Path(given)
        if path.is_file():
            return path
        raise PlanError(f"kestrel-inspect is missing: {path}")
    env = os.environ.get("KESTREL_INSPECT")
    if env:
        return find_inspect(env)
    root = Path(__file__).resolve().parents[1]
    for candidate in (root / "build" / "kestrel-inspect", root / "kestrel-inspect"):
        if candidate.is_file():
            return candidate
    which = shutil.which("kestrel-inspect")
    if which:
        return Path(which)
    raise PlanError("kestrel-inspect is missing")


def _writable_dir(path: Path) -> bool:
    return path.is_dir() and os.access(path, os.W_OK)


def plan_write_dir(model_dir: Path, cache_dir: Path | None) -> Path:
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if not _writable_dir(cache_dir):
            raise PlanError("cache directory is not writable")
        return cache_dir
    if _writable_dir(model_dir):
        return model_dir
    raise PlanError("model directory is read-only; pass --cache")


STAGING_PREFIX = ".kestrel-first-load-"


def _publish(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        os.replace(handle.name, path)
    except BaseException:
        handle.close()
        Path(handle.name).unlink(missing_ok=True)
        raise


def _remove_plan_files(directory: Path) -> None:
    for name in PLAN_FILES:
        (directory / name).unlink(missing_ok=True)


def _cleanup_staging(directory: Path) -> None:
    if not directory.is_dir():
        return
    for path in directory.glob(STAGING_PREFIX + "*"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def _publish_plan_set(dest: Path, files: dict[str, bytes]) -> None:
    """Write the three plan files to a staging directory, then rename them into dest."""
    if any((dest / name).is_file() for name in PLAN_FILES):
        raise PlanError("incomplete or existing plan files must be verified, not rewritten")
    _cleanup_staging(dest)
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=dest))
    try:
        for name in PLAN_FILES:
            _publish(staging / name, files[name])
        if any((dest / name).is_file() for name in PLAN_FILES):
            raise PlanError("incomplete or existing plan files must be verified, not rewritten")
        for name in PLAN_FILES:
            os.replace(staging / name, dest / name)
    except BaseException:
        if not all((dest / name).is_file() for name in PLAN_FILES):
            _remove_plan_files(dest)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def create_startup_plan(model_dir: str | Path, cache_dir: str | Path | None = None,
                        *, pin_official: bool = True, inspect: str | Path | None = None,
                        mode: str = "A") -> Path:
    """Measure the checkpoint and write model.lock / model.kir / execution.kplan."""
    root = Path(model_dir)
    refuse_basalt(root)
    if not root.is_dir():
        raise PlanError("model directory missing")
    for name in OFFICIAL:
        if not (root / name).is_file():
            raise PlanError(f"missing official file: {name}")
    refuse_basalt(root)

    cache = Path(cache_dir) if cache_dir else default_cache()
    actual = {name: hash_file(root / name) for name in OFFICIAL}
    if pin_official:
        expected = official_hashes()
        for name, sha in actual.items():
            if sha != expected[name]:
                raise PlanError(f"unverified copy: SHA-256 mismatch: {name}")

    inspector = find_inspect(inspect)
    dest = plan_write_dir(root, cache)
    refuse_basalt(dest)

    try:
        with ExitStack() as stack:
            files = {name: stack.enter_context((root / name).open("rb")) for name in OFFICIAL}
            tensors = weights_tool.scan(root, str(inspector), official=pin_official)
            layout = layout_id.measure_layout(root, tensors)
            pairing = layout["mxfp4"]["nibble_pairing"]
            for row in tensors.values():
                if row["encoding"] == "MXFP4-E2M1":
                    row["nibble_pairing"] = pairing
            layout_id.bind_tensor_formats(layout_id.read_params(root), tensors, layout)
            mapping = layout_id.select_mapping(layout)
            samples = weights_tool.deep(root, str(inspector), files, tensors)
            source = dict(schema=1, repo=REPO, revision=REV, sha256=actual)
            ir = weights_tool.model_ir(source, tensors, layout)
            lock = dict(source, ir_sha256=digest(ir), checked_shapes=samples)
            lock_raw = encode(lock)
            plan = weights_tool.plan(lock, mode, layout)
            if plan.get("mapping") != mapping["name"]:
                raise PlanError("layout identity mismatch: no engine mapping for measured layout")
            layout_id.require_layout_identity(json.loads(ir), plan)
            layout_id.require_tensor_formats(json.loads(ir), plan)
            layout_id.read_kplan_defaults(plan)
    except PlanError:
        raise
    except layout_id.LayoutError as exc:
        raise PlanError(f"layout identity mismatch: {exc}") from exc
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise PlanError(str(exc)) from exc

    dest_had_plan = any((dest / name).is_file() for name in PLAN_FILES)
    try:
        _publish_plan_set(dest, {
            "model.kir": ir,
            "model.lock": lock_raw,
            "execution.kplan": encode(plan),
        })
        return verify_startup_plan(root, cache, pin_official=pin_official)
    except BaseException:
        if not dest_had_plan:
            _remove_plan_files(dest)
        raise


def ensure_startup_plan(model_dir: str | Path, cache_dir: str | Path | None = None,
                        *, pin_official: bool = True, inspect: str | Path | None = None) -> Path:
    """Create the intermediate layer on first load, otherwise verify only."""
    root = Path(model_dir)
    refuse_basalt(root)
    if not root.is_dir():
        raise PlanError("model directory missing")
    for name in OFFICIAL:
        if not (root / name).is_file():
            raise PlanError(f"missing official file: {name}")
    refuse_basalt(root)
    cache = Path(cache_dir) if cache_dir else default_cache()
    if plan_complete(root, cache) or any_plan_file(root, cache):
        return verify_startup_plan(root, cache, pin_official=pin_official)
    return create_startup_plan(root, cache, pin_official=pin_official, inspect=inspect)


def _load(path: Path) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    try:
        obj = json.loads(raw, object_pairs_hook=unique_fields)
    except PlanError:
        raise
    except json.JSONDecodeError as exc:
        raise PlanError(f"{path.name}: {exc}") from exc
    if not isinstance(obj, dict):
        raise PlanError(f"{path.name} is not an object")
    return raw, obj


def verify_startup_plan(model_dir: str | Path, cache_dir: str | Path | None = None,
                        *, pin_official: bool = True) -> Path:
    root = Path(model_dir)
    refuse_basalt(root)
    if not root.is_dir():
        raise PlanError("model directory missing")
    for name in OFFICIAL:
        if not (root / name).is_file():
            raise PlanError(f"missing official file: {name}")
    refuse_basalt(root)

    cache = Path(cache_dir) if cache_dir else default_cache()
    plan_dir = find_plan_dir(root, cache)
    refuse_basalt(plan_dir)

    actual = {name: hash_file(root / name) for name in OFFICIAL}
    if pin_official:
        expected = official_hashes()
        for name, sha in actual.items():
            if sha != expected[name]:
                raise PlanError(f"unverified copy: SHA-256 mismatch: {name}")

    lock_raw, lock = _load(plan_dir / "model.lock")
    kir_raw, kir = _load(plan_dir / "model.kir")
    plan_raw, plan = _load(plan_dir / "execution.kplan")

    if lock.get("revision") != REV or ("repo" in lock and lock.get("repo") != REPO):
        raise PlanError("wrong revision")
    if lock.get("ir_sha256") != digest(kir_raw):
        raise PlanError("hash mismatch: model.kir")
    locked = lock.get("sha256")
    if not isinstance(locked, dict) or set(locked) != set(OFFICIAL):
        raise PlanError("model.lock sha256 must name the seven official files")
    for name, sha in actual.items():
        if locked.get(name) != sha:
            raise PlanError(f"hash mismatch: {name}")
        if pin_official and locked.get(name) != official_hashes()[name]:
            raise PlanError(f"unverified copy: SHA-256 mismatch: {name}")
    if kir.get("content_id") != digest(encode(actual)):
        raise PlanError("hash mismatch: model.kir content_id")

    if plan.get("revision") != REV:
        raise PlanError("wrong revision")
    if plan.get("sm") != 120:
        raise PlanError("execution.kplan is not SM120")
    if plan.get("rank") != 0:
        raise PlanError("execution.kplan rank is not 0")
    if plan.get("tp") != 1:
        raise PlanError("execution.kplan tp is not 1")
    kernel = plan.get("kernel")
    kernels = plan.get("kernels")
    if kernel != KERNEL or not isinstance(kernels, dict) or any(kernels.get(k) != v for k, v in KERNELS.items()):
        raise PlanError("execution.kplan kernel names are not the native BF16/MXFP4 path")
    if isinstance(kernel, str) and "mxfp8" in kernel:
        raise PlanError("execution.kplan kernel names refuse MXFP8 rewrite")
    if plan.get("lock_sha256") != digest(lock_raw):
        raise PlanError("hash mismatch: model.lock")
    if plan.get("mode") not in ("A", "B", "C"):
        raise PlanError("execution.kplan mode is invalid")
    if "values" in plan and plan.get("values") != "native":
        raise PlanError("execution.kplan values must stay native")
    try:
        mapping = layout_id.require_layout_identity(kir, plan)
        layout_id.require_tensor_formats(kir, plan)
        defaults = layout_id.read_kplan_defaults(plan)
    except layout_id.LayoutError as exc:
        raise PlanError(f"layout identity mismatch: {exc}") from exc
    if mapping["rewrite"] != "none" or defaults.get("rewrite") != "none":
        raise PlanError("layout identity refuses MXFP8 rewrite")
    return plan_dir


def write_fixture_plan(model_dir: str | Path, cache_dir: str | Path | None = None, mode: str = "A") -> Path:
    """Write lock/kir/kplan for an official-like directory. CPU tests only."""
    root = Path(model_dir)
    dest = Path(cache_dir) if cache_dir else root
    dest.mkdir(parents=True, exist_ok=True)
    hashes = {name: hash_file(root / name) for name in OFFICIAL}
    tensors = layout_id.official_fixture_tensors()
    names = list(tensors)
    layout = layout_id.official_layout_template(source_order=names, load_order=names)
    layout_id.bind_tensor_formats({}, tensors, layout)
    identity = layout_id.layout_id(layout)
    mapping = layout_id.select_mapping(layout)
    ir = encode(dict(schema=1, content_id=digest(encode(hashes)),
                     group_values=layout["group_values"], nibble_order="low-first",
                     layout=layout, layout_id=identity,
                     load_order=layout["load_order"], source_order=layout["source_order"],
                     tensors=tensors))
    lock = dict(schema=1, repo=REPO, revision=REV, sha256=hashes, ir_sha256=digest(ir))
    lock_raw = encode(lock)
    plan = dict(schema=1, lock_sha256=digest(lock_raw), sm=120, tp=1, rank=0,
                revision=REV, kernel=KERNEL, kernels=dict(KERNELS),
                mode=mode, index_cache=mode != "A", values="native",
                mx_scales="CuTe-128x4", page_cache=mode == "C",
                layout=layout, layout_id=identity, mapping=mapping["name"])
    plan["defaults"] = layout_id.make_kplan_defaults(plan)
    (dest / "model.kir").write_bytes(ir)
    (dest / "model.lock").write_bytes(lock_raw)
    (dest / "execution.kplan").write_bytes(encode(plan))
    return dest
