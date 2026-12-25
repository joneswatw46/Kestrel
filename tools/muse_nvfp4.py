"""Official Muse Glimmer 1.5 30B NVFP4 directory, mixed formats, and plan records.

The official checkpoint is mixed per tensor: MLP NVFP4, attention/embed/head
W4A16_NVFP4, vision MXFP8 plus W4A16_NVFP4, and BF16 leftovers. Unknown formats
and layout mismatches fail before GPU load. Product startup still refuses .basalt.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
REV = "10be8b0abc62ea899ac715f7d9ad29517b203604"
KERNEL = "kestrel-basalt/museglimmer/nvfp4-mixed"
MAPPING = "official-muse-nvfp4-mixed"
RECIPE = "muse-glimmer-nvfp4"
HASH_RECEIPT = "hash.receipt"
KERNELS = {
    "mlp": "basalt.museglimmer.nvfp4",
    "attention": "basalt.museglimmer.w4a16-nvfp4",
    "embed": "basalt.museglimmer.w4a16-nvfp4",
    "output": "basalt.museglimmer.w4a16-nvfp4",
    "vision_mxfp8": "basalt.museglimmer.mxfp8",
    "vision_w4a16": "basalt.museglimmer.w4a16-nvfp4",
    "rewrite": "none",
}

MUSE_OFFICIAL = (
    "config.json",
    "hf_quant_config.json",
    "qat_quantization_spec.json",
    "model.safetensors.index.json",
    "model-00001-of-00005.safetensors",
    "model-00002-of-00005.safetensors",
    "model-00003-of-00005.safetensors",
    "model-00004-of-00005.safetensors",
    "model-00005-of-00005.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)

# Official revision 10be8b0abc62ea899ac715f7d9ad29517b203604 file pins.
MUSE_OFFICIAL_SHA256 = {
    "config.json": "9d3946613433099a0ef754071e75d04ffec69cc844d839bd2c91602bc9fa869e",
    "hf_quant_config.json": "40ee23b2b9371dd31100261f0e070316a8b95f3e7675224fc7716bebe1fc87d8",
    "qat_quantization_spec.json": "aac15dad631f6ffce224498f9621789baa22209c10be31049cac835bb39d32bf",
    "model.safetensors.index.json": "a2fa2095e1b2ee844f0f03075c9672191a03893433689fe7b1b77197707e309a",
    "model-00001-of-00005.safetensors": "577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc",
    "model-00002-of-00005.safetensors": "902df414111bb503977d1f9b37543d4bd4e97790344dfe4729e61f0952cb383d",
    "model-00003-of-00005.safetensors": "e7f1b594a42bf44e5777fd34736b5825ce87b7625dbc70d1577d95623d8dfddd",
    "model-00004-of-00005.safetensors": "8d18a0b35eaf0d2d4a0cb6d1bc4a5b5642e4659ae7e1e5b275006110d1aa8b4b",
    "model-00005-of-00005.safetensors": "331a47e37b049a1bc10e1c37bcc30ae8558046618ec048a491d5fac7f3fad32b",
    "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
    "tokenizer_config.json": "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f",
}

IMPLEMENTED_FORMATS = {
    "NVFP4": "nvfp4-e2m1-block16",
    "W4A16_NVFP4": "w4a16-nvfp4-block16",
    "MXFP8": "mxfp8-e4m3-block32",
    "BF16": "bf16-native",
    "F32": "f32-native",
}

NVFP4_LAYOUT = {
    "element_format": "fp4_e2m1",
    "block_size": 16,
    "block_scale_format": "fp8_e4m3fn",
    "block_scale": "weight_scale",
    "global_scale": "weight_scale_2",
    "activation": "nvfp4",
    "activation_scale": "input_scale",
}
W4A16_LAYOUT = {
    "element_format": "fp4_e2m1",
    "block_size": 16,
    "block_scale_format": "fp8_e4m3fn",
    "block_scale": "weight_scale",
    "global_scale": "weight_scale_2",
    "activation": "bf16",
}
MXFP8_LAYOUT = {
    "element_format": "fp8_e4m3",
    "block_size": 32,
    "block_scale_format": "e8m0",
    "block_scale": "weight_scale_inv",
    "activation": "bf16",
}

QUANT_ALGOS = {"NVFP4", "W4A16_NVFP4", "MXFP8"}


class MuseError(ValueError):
    """Official Muse NVFP4 directory or mixed layout is not usable."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise MuseError(message)


def looks_like_muse_dir(path: str | Path) -> bool:
    root = Path(path)
    return root.is_dir() and (root / "hf_quant_config.json").is_file() and (
        root / "config.json").is_file()


def is_muse_nvfp4_dir(path: str | Path) -> bool:
    root = Path(path)
    if not looks_like_muse_dir(root):
        return False
    return all((root / name).is_file() for name in MUSE_OFFICIAL)


def require_muse_nvfp4_dir(path: str | Path) -> Path:
    root = Path(path)
    if not root.is_dir():
        raise MuseError("model directory missing")
    for name in MUSE_OFFICIAL:
        if not (root / name).is_file():
            raise MuseError(f"missing official Muse NVFP4 file: {name}")
    return root


def _load_json(path: Path) -> dict:
    try:
        obj = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise MuseError(f"{path.name}: {exc}") from exc
    _require(isinstance(obj, dict), f"{path.name} is not an object")
    return obj


def read_quant_config(root: Path) -> dict:
    hf = _load_json(root / "hf_quant_config.json")
    quant = hf.get("quantization")
    _require(isinstance(quant, dict), "hf_quant_config.json missing quantization")
    return quant


def expected_role_format(name: str) -> str | None:
    if name.endswith(".mlp.gate_proj") or name.endswith(".mlp.up_proj") or name.endswith(".mlp.down_proj"):
        if "language_model.layers." in name:
            return "NVFP4"
    if ".self_attn." in name and name.startswith("model.language_model.layers."):
        return "W4A16_NVFP4"
    if name in ("model.language_model.embed_tokens", "lm_head"):
        return "W4A16_NVFP4"
    if name.endswith(".mlp.fc1") and "vision_tower.layers." in name:
        return "W4A16_NVFP4"
    if "vision_tower.layers." in name and (
            ".attn." in name or name.endswith(".mlp.fc2")):
        return "MXFP8"
    return None


def _read_safetensors_header(path: Path) -> dict[str, dict]:
    with path.open("rb") as fh:
        prefix = fh.read(8)
        _require(len(prefix) == 8, f"invalid safetensors header: {path.name}")
        header = int.from_bytes(prefix, "little")
        _require(0 < header <= 100_000_000, f"invalid safetensors header: {path.name}")
        raw = fh.read(header)
        _require(len(raw) == header, f"short safetensors header: {path.name}")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MuseError(f"safetensors JSON: {path.name}: {exc}") from exc
    _require(isinstance(obj, dict), f"safetensors JSON: {path.name} is not an object")
    base = 8 + header
    live = {}
    for name, row in obj.items():
        if name == "__metadata__":
            continue
        _require(isinstance(row, dict), f"safetensors tensor {name} is not an object")
        dtype = row.get("dtype")
        shape = row.get("shape")
        offs = row.get("data_offsets")
        _require(isinstance(dtype, str) and dtype, f"missing dtype: {name}")
        _require(isinstance(shape, list), f"missing shape: {name}")
        _require(isinstance(offs, list) and len(offs) == 2, f"missing data_offsets: {name}")
        start, end = int(offs[0]), int(offs[1])
        _require(end >= start, f"invalid data_offsets: {name}")
        live[name] = {
            "shard": path.name,
            "dtype": dtype,
            "shape": [int(d) for d in shape],
            "offset": base + start,
            "size": end - start,
        }
    return live


def index_muse_shards(root: Path) -> tuple[dict[str, dict], list[str]]:
    live: dict[str, dict] = {}
    source_order: list[str] = []
    for i in range(1, 6):
        name = f"model-{i:05d}-of-00005.safetensors"
        shard_live = _read_safetensors_header(root / name)
        for tensor, rec in shard_live.items():
            _require(tensor not in live, f"duplicate official tensor: {tensor}")
            live[tensor] = rec
            source_order.append(tensor)
    _require(live, "official Muse shards contain no tensors")
    return live, source_order


def bind_muse_formats(root: Path) -> tuple[dict, dict]:
    """Return layout identity and per-tensor records for the mixed Muse NVFP4 layout."""
    config = _load_json(root / "config.json")
    _require(config.get("model_type") == "muse_glimmer", "config.json is not muse_glimmer")
    architectures = config.get("architectures") or []
    _require("MuseGlimmerForConditionalGeneration" in architectures,
             "config.json architecture is not MuseGlimmerForConditionalGeneration")
    cfg_quant = config.get("quantization_config") or {}
    _require(cfg_quant.get("quant_algo") == "MIXED_PRECISION",
             "unknown format MIXED_PRECISION required")

    spec = _load_json(root / "qat_quantization_spec.json")
    exported = spec.get("exported_weight_dtype")
    _require(exported == "ModelOpt MIXED_PRECISION (NVFP4 + W4A16_NVFP4 + MXFP8)",
             f"unknown format {exported}")

    quant = read_quant_config(root)
    algo = quant.get("quant_algo")
    _require(algo == "MIXED_PRECISION", f"unknown format {algo}")
    _require(quant.get("kv_cache_quant_algo") is None,
             "layout identity mismatch: kv_cache_quant_algo must stay unset")
    layers = quant.get("quantized_layers")
    _require(isinstance(layers, dict) and layers, "hf_quant_config.json missing quantized_layers")
    exclude = quant.get("exclude_modules") or []
    _require(isinstance(exclude, list), "exclude_modules must be a list")

    index = _load_json(root / "model.safetensors.index.json")
    weight_map = index.get("weight_map")
    _require(isinstance(weight_map, dict) and weight_map, "model.safetensors.index.json missing weight_map")

    live, source_order = index_muse_shards(root)
    _require(set(live) == set(weight_map), "safetensors inventory does not match the index")
    for name, shard in weight_map.items():
        _require(live[name]["shard"] == shard, f"layout identity mismatch: {name} shard")

    tensors: dict[str, dict] = {}
    seen = set()

    def add_tensor(name: str, fmt: str, dtype: str, layout: dict) -> None:
        _require(fmt in IMPLEMENTED_FORMATS, f"unknown format {fmt} on {name}")
        rec = live.get(name)
        _require(rec is not None, f"missing official tensor: {name}")
        _require(rec["dtype"] == dtype, f"layout identity mismatch: {name} dtype is {rec['dtype']}, expected {dtype}")
        tensors[name] = {
            "format": fmt,
            "encoding": fmt,
            "dtype": rec["dtype"],
            "shard": rec["shard"],
            "shape": list(rec["shape"]),
            "offset": rec["offset"],
            "size": rec["size"],
            "layout_path": IMPLEMENTED_FORMATS[fmt],
            "layout": dict(layout),
        }
        seen.add(fmt)

    for module, row in layers.items():
        _require(isinstance(row, dict), f"quantized layer {module} is not an object")
        fmt = row.get("quant_algo")
        _require(isinstance(fmt, str) and fmt, f"unknown format on {module}")
        _require(fmt in QUANT_ALGOS, f"unknown format {fmt} on {module}")
        expected = expected_role_format(module)
        if expected is not None:
            _require(fmt == expected,
                     f"layout identity mismatch: {module} is {fmt}, expected {expected}")
        group = row.get("group_size")
        if fmt in ("NVFP4", "W4A16_NVFP4"):
            _require(group == 16, f"layout identity mismatch: {module} group_size is not 16")
            layout = NVFP4_LAYOUT if fmt == "NVFP4" else W4A16_LAYOUT
            add_tensor(module + ".weight", fmt, "U8", layout)
            scale = module + ".weight_scale"
            scale2 = module + ".weight_scale_2"
            _require(scale in weight_map, f"layout identity mismatch: missing {scale}")
            _require(scale2 in weight_map, f"layout identity mismatch: missing {scale2}")
            add_tensor(scale, fmt, "F8_E4M3",
                       {"scale_placement": "sidecar", "role": "block_scale"})
            add_tensor(scale2, fmt, "F32",
                       {"scale_placement": "sidecar", "role": "global_scale"})
            if fmt == "NVFP4":
                inp = module + ".input_scale"
                _require(inp in weight_map, f"layout identity mismatch: missing {inp}")
                add_tensor(inp, "NVFP4", "F32",
                           {"scale_placement": "sidecar", "role": "input_scale"})
        elif fmt == "MXFP8":
            _require(group == 32, f"layout identity mismatch: {module} MXFP8 group_size is not 32")
            add_tensor(module + ".weight", "MXFP8", "F8_E4M3", MXFP8_LAYOUT)
            inv = module + ".weight_scale_inv"
            _require(inv in weight_map, f"layout identity mismatch: missing MXFP8 scale {inv}")
            add_tensor(inv, "MXFP8", "U8",
                       {"scale_placement": "sidecar", "role": "mxfp8_scale_inv"})

    for module in exclude:
        weight = module if module.endswith(".weight") else module + ".weight"
        name = weight if weight in weight_map else module
        if name in weight_map or module in weight_map:
            add_tensor(name if name in weight_map else module, "BF16", "BF16", {"rewrite": "none"})

    for name, shard in weight_map.items():
        if name in tensors:
            tensors[name]["shard"] = shard
            continue
        if name.endswith((".weight_scale", ".weight_scale_2", ".input_scale", ".weight_scale_inv")):
            raise MuseError(f"layout identity mismatch: unpaired scale tensor {name}")
        dtype = live[name]["dtype"]
        if dtype == "F32":
            add_tensor(name, "F32", "F32", {"rewrite": "none"})
        else:
            add_tensor(name, "BF16", "BF16", {"rewrite": "none"})

    _require("NVFP4" in seen, "mixed Muse checkpoint is missing NVFP4 MLP tensors")
    _require("W4A16_NVFP4" in seen, "mixed Muse checkpoint is missing W4A16_NVFP4 tensors")
    _require("MXFP8" in seen, "mixed Muse checkpoint is missing MXFP8 vision tensors")
    _require("BF16" in seen, "mixed Muse checkpoint is missing BF16 tensors")

    tensor_formats = {
        name: {"format": row["format"], "layout_path": row["layout_path"], "layout": row["layout"]}
        for name, row in tensors.items()
    }
    layout = {
        "recipe": RECIPE,
        "rewrite": "none",
        "mixed": True,
        "formats": sorted(seen),
        "nvfp4": dict(NVFP4_LAYOUT),
        "w4a16_nvfp4": dict(W4A16_LAYOUT),
        "mxfp8": dict(MXFP8_LAYOUT),
        "tensor_formats": tensor_formats,
        "source_order": source_order,
        "load_order": source_order,
    }
    return layout, tensors


def require_muse_tensor_formats(kir: dict, plan: dict) -> None:
    _require(kir.get("recipe") == RECIPE, "model.kir recipe is not official Muse NVFP4")
    layout = kir.get("layout") or {}
    _require(layout.get("recipe") == RECIPE, "layout recipe is not official Muse NVFP4")
    tensors = kir.get("tensors")
    _require(isinstance(tensors, dict) and tensors, "model.kir missing per-tensor formats")
    recorded = layout.get("tensor_formats")
    _require(isinstance(recorded, dict) and recorded, "layout missing per-tensor formats")
    _require(set(recorded) == set(tensors), "per-tensor format inventory does not match tensors")
    formats = set()
    for name, row in tensors.items():
        fmt = row.get("format")
        _require(fmt in IMPLEMENTED_FORMATS, f"unknown format {fmt} on {name}")
        encoding = row.get("encoding")
        if encoding:
            _require(encoding == fmt and encoding in IMPLEMENTED_FORMATS,
                     f"unknown format {encoding} on {name}")
        path = row.get("layout_path")
        _require(path == IMPLEMENTED_FORMATS[fmt],
                 f"tensor {name} layout path does not match format {fmt}")
        ident = recorded.get(name) or {}
        _require(ident.get("format") == fmt and ident.get("layout_path") == path,
                 f"tensor {name} format record disagrees with layout identity")
        role = (row.get("layout") or {}).get("role")
        if fmt in ("NVFP4", "W4A16_NVFP4") and role not in (
                "block_scale", "global_scale", "input_scale"):
            _require((row.get("layout") or {}).get("block_size") == 16,
                     f"layout identity mismatch: {name} block_size is not 16")
        if fmt == "MXFP8" and role != "mxfp8_scale_inv":
            _require((row.get("layout") or {}).get("block_size") == 32,
                     f"layout identity mismatch: {name} MXFP8 block_size is not 32")
        formats.add(fmt)
    _require(layout.get("formats") == sorted(formats),
             "layout format list does not match per-tensor formats")
    _require("NVFP4" in formats and "W4A16_NVFP4" in formats and "MXFP8" in formats,
             "mixed Muse checkpoint is missing NVFP4, W4A16_NVFP4, or MXFP8")
    plan_layout = plan.get("layout") or {}
    _require(plan_layout.get("tensor_formats") == recorded,
             "execution.kplan per-tensor formats do not match model.kir")
    _require(plan.get("kernel") == KERNEL, "execution.kplan kernel is not the Muse NVFP4 mixed path")
    _require(plan.get("mapping") == MAPPING, "execution.kplan mapping is not official Muse NVFP4")
    _require((plan.get("defaults") or {}).get("rewrite") == "none",
             "execution.kplan defaults refuse load-time rewrite")
    kernel = str(plan.get("kernel", ""))
    _require("rewrite" not in kernel, "execution.kplan refuses load-time rewrite")


def make_kplan_defaults(plan: dict) -> dict:
    return {
        "sm": 120,
        "tp": 1,
        "rank": 0,
        "context": "sm120-tp1-rank0",
        "kernel": plan["kernel"],
        "kernels": dict(plan["kernels"]),
        "mapping": plan["mapping"],
        "layout_id": plan["layout_id"],
        "values": "native",
        "rewrite": "none",
        "mode": plan["mode"],
        "vision": False,
        "tools": False,
        "dflash": False,
    }


def hash_muse_files(root: Path) -> dict[str, str]:
    hashes, _identities = hash_muse_files_with_identity(root)
    return hashes


def hash_muse_files_with_identity(root: Path) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    from text.plan import file_identity, hash_file

    identities = {name: file_identity(root / name) for name in MUSE_OFFICIAL}
    hashes = {name: hash_file(root / name) for name in MUSE_OFFICIAL}
    after = {name: file_identity(root / name) for name in MUSE_OFFICIAL}
    _require(after == identities, "source changed during hash")
    return hashes, identities


def _receipt_row_matches(row, identity: dict[str, int]) -> str | None:
    if not isinstance(row, dict):
        return None
    for key, value in identity.items():
        if row.get(key) != value:
            return None
    sha = row.get("sha256")
    if not isinstance(sha, str) or len(sha) != 64:
        return None
    return sha


def read_muse_hash_receipt(plan_dir: Path, root: Path) -> dict | None:
    from text.plan import unique_fields

    path = Path(plan_dir) / HASH_RECEIPT
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict) or obj.get("schema") != 1:
        return None
    if obj.get("root") != str(Path(root).resolve()):
        return None
    files = obj.get("files")
    if not isinstance(files, dict) or set(files) != set(MUSE_OFFICIAL):
        return None
    return files


def muse_digests(root: Path, plan_dir: Path | None = None
                 ) -> tuple[dict[str, str], bool, dict[str, dict[str, int]]]:
    """Reuse a later-load receipt when the official Muse file identity is unchanged."""
    from text.plan import file_identity

    root = Path(root)
    identities = {name: file_identity(root / name) for name in MUSE_OFFICIAL}
    if plan_dir is not None:
        recorded = read_muse_hash_receipt(Path(plan_dir), root)
        if recorded is not None:
            hashes = {}
            reused = True
            for name in MUSE_OFFICIAL:
                sha = _receipt_row_matches(recorded.get(name), identities[name])
                if sha is None:
                    reused = False
                    break
                hashes[name] = sha
            if reused:
                return hashes, True, identities
    hashes, hashed_identities = hash_muse_files_with_identity(root)
    return hashes, False, hashed_identities


def store_muse_hash_receipt(plan_dir: Path, root: Path, hashes: dict[str, str],
                            identities: dict[str, dict[str, int]]) -> None:
    from text.plan import PlanError, _publish, encode, file_identity

    root = Path(root).resolve()
    current = {name: file_identity(root / name) for name in MUSE_OFFICIAL}
    if current != identities:
        raise PlanError("source changed during hash")
    files = {name: dict(identities[name], sha256=hashes[name]) for name in MUSE_OFFICIAL}
    try:
        _publish(Path(plan_dir) / HASH_RECEIPT, encode(dict(schema=1, root=str(root), files=files)))
    except OSError:
        current = {name: file_identity(root / name) for name in MUSE_OFFICIAL}
        if current != identities:
            raise PlanError("source changed during hash")
        return


def pin_muse_official(hashes: dict[str, str]) -> None:
    for name, expected in MUSE_OFFICIAL_SHA256.items():
        _require(hashes.get(name) == expected, f"unverified copy: SHA-256 mismatch: {name}")


def create_muse_plan(model_dir: str | Path, cache_dir: str | Path | None = None,
                     *, pin_official: bool = True, mode: str = "A"):
    from text.official import refuse_basalt
    from text.plan import (
        PLAN_FILES, PlanError, _plan_lock, _publish_plan_set, _remove_plan_files,
        any_plan_file, default_cache, digest, encode, plan_write_dir,
    )

    root = Path(model_dir)
    refuse_basalt(root)
    require_muse_nvfp4_dir(root)
    refuse_basalt(root)
    cache = Path(cache_dir) if cache_dir else default_cache()
    dest = plan_write_dir(root, cache)
    refuse_basalt(dest)
    hashes = hash_muse_files(root)
    if pin_official:
        pin_muse_official(hashes)
    try:
        layout, tensors = bind_muse_formats(root)
        identity = digest(encode(layout))
        source = dict(schema=1, repo=REPO, revision=REV, sha256=hashes, recipe=RECIPE)
        ir = encode(dict(schema=1, recipe=RECIPE, content_id=digest(encode(hashes)),
                         layout=layout, layout_id=identity,
                         load_order=layout["load_order"], source_order=layout["source_order"],
                         tensors=tensors))
        lock = dict(source, ir_sha256=digest(ir))
        lock_raw = encode(lock)
        plan = dict(schema=1, lock_sha256=digest(lock_raw), sm=120, tp=1, rank=0,
                    revision=REV, repo=REPO, recipe=RECIPE, kernel=KERNEL,
                    kernels=dict(KERNELS), mode=mode, values="native", rewrite="none",
                    layout=layout, layout_id=identity, mapping=MAPPING)
        plan["defaults"] = make_kplan_defaults(plan)
        require_muse_tensor_formats(json.loads(ir), plan)
    except MuseError as exc:
        raise PlanError(str(exc)) from exc

    with _plan_lock(dest):
        if any((dest / name).is_file() for name in PLAN_FILES) or any_plan_file(root, cache):
            return verify_muse_plan(root, cache, pin_official=pin_official)
        published: list[str] = []
        try:
            published = _publish_plan_set(dest, {
                "model.kir": ir,
                "model.lock": lock_raw,
                "execution.kplan": encode(plan),
            })
            return verify_muse_plan(root, cache, pin_official=pin_official)
        except BaseException:
            _remove_plan_files(dest, published)
            raise


def verify_muse_plan(model_dir: str | Path, cache_dir: str | Path | None = None,
                     *, pin_official: bool = True):
    from text.official import refuse_basalt
    from text.plan import PlanError, _load, default_cache, digest, encode, find_plan_dir

    root = Path(model_dir)
    refuse_basalt(root)
    require_muse_nvfp4_dir(root)
    refuse_basalt(root)
    cache = Path(cache_dir) if cache_dir else default_cache()
    plan_dir = find_plan_dir(root, cache)
    refuse_basalt(plan_dir)
    hashes, reused, identities = muse_digests(root, plan_dir)
    if pin_official:
        pin_muse_official(hashes)
    lock_raw, lock = _load(plan_dir / "model.lock")
    kir_raw, kir = _load(plan_dir / "model.kir")
    plan_raw, plan = _load(plan_dir / "execution.kplan")
    if lock.get("revision") != REV or lock.get("repo") != REPO:
        raise PlanError("wrong revision")
    if lock.get("ir_sha256") != digest(kir_raw):
        raise PlanError("hash mismatch: model.kir")
    locked = lock.get("sha256")
    if not isinstance(locked, dict) or set(locked) != set(MUSE_OFFICIAL):
        raise PlanError("model.lock sha256 must name the official Muse NVFP4 files")
    for name, sha in hashes.items():
        if locked.get(name) != sha:
            raise PlanError(f"hash mismatch: {name}")
    if kir.get("content_id") != digest(encode(hashes)):
        raise PlanError("hash mismatch: model.kir content_id")
    layout = kir.get("layout")
    if not isinstance(layout, dict) or kir.get("layout_id") != digest(encode(layout)):
        raise PlanError("layout identity mismatch: model.kir layout_id")
    if plan.get("layout_id") != kir.get("layout_id") or plan.get("layout") != layout:
        raise PlanError("layout identity mismatch: execution.kplan layout does not match model.kir")
    if plan.get("revision") != REV:
        raise PlanError("wrong revision")
    if plan.get("sm") != 120 or plan.get("rank") != 0 or plan.get("tp") != 1:
        raise PlanError("execution.kplan is not SM120 TP1 rank 0")
    if plan.get("lock_sha256") != digest(lock_raw):
        raise PlanError("hash mismatch: model.lock")
    if plan.get("rewrite") != "none" or plan.get("values") != "native":
        raise PlanError("execution.kplan refuses load-time rewrite")
    try:
        require_muse_tensor_formats(kir, plan)
        import layout as layout_id
        defaults = plan.get("defaults") or {}
        if not isinstance(defaults, dict):
            raise layout_id.LayoutError("execution.kplan missing kernel/layout/context defaults")
        if defaults.get("sm") != 120 or defaults.get("tp") != 1 or defaults.get("rank") != 0:
            raise layout_id.LayoutError("execution.kplan defaults are not SM120 TP1 rank 0")
        if defaults.get("values") != "native" or defaults.get("rewrite") != "none":
            raise layout_id.LayoutError("execution.kplan defaults refuse MXFP8 rewrite")
        if defaults.get("context") != "sm120-tp1-rank0":
            raise layout_id.LayoutError("execution.kplan context default is not sm120-tp1-rank0")
        if defaults.get("mapping") != plan.get("mapping"):
            raise layout_id.LayoutError("execution.kplan mapping default does not match the plan")
        if defaults.get("layout_id") != plan.get("layout_id"):
            raise layout_id.LayoutError("execution.kplan layout default does not match the plan")
        if defaults.get("kernel") != plan.get("kernel"):
            raise layout_id.LayoutError("execution.kplan kernel default does not match the plan")
        selected = layout_id.select_kplan_kernel(defaults)
        if selected.get("family") != "museglimmer":
            raise layout_id.LayoutError("unimplemented kernel default: " + str(defaults.get("kernel")))
    except MuseError as exc:
        raise PlanError(f"layout identity mismatch: {exc}") from exc
    except ValueError as exc:
        raise PlanError(str(exc)) from exc
    from text.plan import file_identity
    current = {name: file_identity(root / name) for name in MUSE_OFFICIAL}
    if current != identities:
        raise PlanError("source changed during hash")
    if not reused:
        store_muse_hash_receipt(plan_dir, root, hashes, identities)
    return plan_dir


def ensure_muse_plan(model_dir: str | Path, cache_dir: str | Path | None = None,
                     *, pin_official: bool = True):
    from text.official import refuse_basalt
    from text.plan import any_plan_file, default_cache, plan_complete

    root = Path(model_dir)
    refuse_basalt(root)
    require_muse_nvfp4_dir(root)
    refuse_basalt(root)
    cache = Path(cache_dir) if cache_dir else default_cache()
    if plan_complete(root, cache) or any_plan_file(root, cache):
        return verify_muse_plan(root, cache, pin_official=pin_official)
    return create_muse_plan(root, cache, pin_official=pin_official)
