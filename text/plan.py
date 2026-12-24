"""Product gate for model.lock, model.kir, and execution.kplan."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

from text.official import OFFICIAL, OfficialDirError, refuse_basalt

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import layout as layout_id  # noqa: E402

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
