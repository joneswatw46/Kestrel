"""Measured weight-layout identity for model.kir / execution.kplan.

The same encoding name can hide a different nibble pairing, scale placement,
restore contract, concat order, or expert blob. Mixed quantization is recorded
per tensor. Prepare records what the checkpoint actually uses. The engine then
selects a mapping from those records, and only when every tensor has an
implemented format and a matching layout path.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

# Official Nano mapping used by the current SM120 engine. Later quants add rows.
OFFICIAL_MAPPING = "official-nano-mxfp4-low-nibble"
REMAP_HIGH_NIBBLE = "remap-mxfp4-high-nibble"

CONCAT_TEMPLATES = (
    {"dest": "sdsa.attn_qkv", "sources": [
        "attention.wq.weight", "attention.wk.weight", "attention.wv.weight"]},
    {"dest": "sdsa.idx_kw", "sources": [
        "attention.indexer.wk.weight", "attention.indexer.weights_proj.weight"]},
    {"dest": "gdp.gdp_in", "sources": [
        "attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
        "attention.wo_gate.weight"]},
    {"dest": "gdp.gdp_ab", "sources": [
        "attention.w_decay.weight", "attention.w_beta.weight"]},
    {"dest": "gdp.gdp_conv", "sources": [
        "attention.q_conv1d.weight", "attention.k_conv1d.weight",
        "attention.v_conv1d.weight"]},
)

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


class LayoutError(ValueError):
    """Layout identity is missing, unmeasured, or has no engine mapping."""


def encode(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def layout_id(layout: dict) -> str:
    return digest(encode(layout))


def nano_exl3_layout_template(*, source_order=None, load_order=None, tensor_formats=None) -> dict:
    """Canonical Nano EXL3 identity. layout_id is the SHA-256 of this object."""
    source = list(source_order or [])
    load = list(load_order or source)
    formats = dict(tensor_formats or {})
    return {
        "codebook": "mul1",
        "format": "exl3",
        "load_order": load,
        "mapping": "nano-exl3-mul1",
        "restore": "none",
        "rewrite": "none",
        "source_order": source,
        "tensor_formats": formats,
    }


def official_layout_template(*, source_order=None, load_order=None) -> dict:
    """Canonical official Nano identity. Fixture plans bind to this mapping."""
    source = list(source_order or [])
    load = list(load_order or source)
    return {
        "concat_order": [dict(item) for item in CONCAT_TEMPLATES],
        "expert_blob": {
            "block_bytes": 17,
            "nibble_layout": "ggml-split",
            "role_appearance": ["w1", "w2"],
            "roles": ["w1", "w2"],
            "scale_placement": "block-start",
        },
        "group_axis": 1,
        "group_values": 32,
        "load_order": load,
        "mxfp4": {
            "encoding": "MXFP4-E2M1",
            "nibble_layout": "adjacent",
            "nibble_pairing": "low-nibble-even",
            "scale_dtype": "UE8M0",
            "scale_placement": "sidecar",
        },
        "restore": {
            "contract": "official.qscale_weight",
            "group_axis": 1,
            "group_values": 32,
            "math": "div-e4m3-mul",
            "output": "BF16",
            "scale_dtype": "F32-pow2",
            "scale_placement": "sidecar",
        },
        "rewrite": "none",
        "source_order": source,
        "mixed": True,
        "formats": [
            "BF16",
            "BF16+FP8-qscale",
            "F32",
            "F32-pow2",
            "MXFP4-E2M1",
            "UE8M0",
        ],
    }


# Formats the current engine has implemented. Later quants add rows here.
IMPLEMENTED_FORMATS = {
    "MXFP4-E2M1": "mxfp4-adjacent-sidecar",
    "BF16+FP8-qscale": "qscale-restore-bf16",
    "BF16": "bf16-native",
    "F32": "f32-native",
    "UE8M0": "ue8m0-sidecar",
    "F32-pow2": "f32-pow2-sidecar",
}

UNKNOWN_FORMAT_MARKERS = (
    "nvfp4", "exl3", "mxfp8", "nf4", "fp4_e2m1", "q4_k", "iq4",
)


def official_fixture_tensors() -> dict:
    """Mixed official-like inventory for CPU fixture plans."""
    mx_layout = {
        "nibble_layout": "adjacent",
        "nibble_pairing": "low-nibble-even",
        "scale_placement": "sidecar",
        "group_values": 32,
        "group_axis": 1,
    }
    restore_layout = {
        "contract": "official.qscale_weight",
        "math": "div-e4m3-mul",
        "output": "BF16",
        "scale_placement": "sidecar",
        "group_values": 32,
        "group_axis": 1,
    }
    rows = {
        "layers.0.experts.0.w1.weight": ("MXFP4-E2M1", "U8", mx_layout),
        "layers.0.experts.0.w1.weight_scale": ("UE8M0", "U8", {"scale_placement": "sidecar"}),
        "layers.0.experts.0.w2.weight": ("MXFP4-E2M1", "U8", mx_layout),
        "layers.0.experts.0.w2.weight_scale": ("UE8M0", "U8", {"scale_placement": "sidecar"}),
        "layers.1.attention.wq.weight": ("BF16+FP8-qscale", "BF16", restore_layout),
        "layers.1.attention.wq.qscale_weight": ("F32-pow2", "F32", {"scale_placement": "sidecar"}),
        "layers.0.attention.wq.weight": ("BF16", "BF16", {"rewrite": "none"}),
        "norm.weight": ("F32", "F32", {"rewrite": "none"}),
        "output.weight": ("BF16", "BF16", {"rewrite": "none"}),
    }
    tensors = {}
    offset = 128
    for name, (fmt, dtype, layout) in rows.items():
        size = 16 if dtype != "BF16" else 32
        tensors[name] = {
            "shard": "consolidated-00001-of-00004.safetensors",
            "dtype": dtype,
            "shape": [8] if dtype != "BF16" else [4, 4],
            "offset": offset,
            "size": size,
            "encoding": fmt,
            "format": fmt,
            "layout_path": IMPLEMENTED_FORMATS[fmt],
            "layout": dict(layout),
        }
        offset += size
    return tensors


def _require(ok, message):
    if not ok:
        raise LayoutError(message)


def read_params(root: Path) -> dict:
    raw = (root / "params.json").read_bytes()
    obj = json.loads(raw)
    _require(isinstance(obj, dict), "params.json is not an object")
    return obj


def shard_names(root: Path) -> list[str]:
    names = sorted(p.name for p in root.glob("consolidated-*-of-*.safetensors"))
    _require(names, "no consolidated shards")
    return names


def read_header_order(path: Path) -> list[str]:
    with path.open("rb") as f:
        prefix = f.read(8)
        _require(len(prefix) == 8, f"truncated shard header: {path.name}")
        header_len = struct.unpack("<Q", prefix)[0]
        _require(0 < header_len <= 100_000_000, f"invalid header length: {path.name}")
        header = json.loads(f.read(header_len))
    _require(isinstance(header, dict), f"safetensors header is not an object: {path.name}")
    return [name for name in header if name != "__metadata__"]


def measure_source_order(root: Path) -> list[str]:
    order = []
    seen = set()
    for shard in shard_names(root):
        for name in read_header_order(root / shard):
            _require(name not in seen, f"duplicate tensor in source order: {name}")
            seen.add(name)
            order.append(name)
    _require(order, "source order is empty")
    return order


def _declared_pairing(params: dict) -> str | None:
    blobs = [params, params.get("quantization") or {}, params.get("moe") or {},
             params.get("converted") or {}]
    keys = ("nibble_pairing", "mxfp4_nibble_order", "nibble_order")
    found = []
    for blob in blobs:
        if not isinstance(blob, dict):
            continue
        for key in keys:
            value = blob.get(key)
            if value is None:
                continue
            found.append(str(value))
    if not found:
        return None
    _require(len(set(found)) == 1, "conflicting declared nibble pairing")
    value = found[0]
    aliases = {
        "low-first": "low-nibble-even",
        "low-nibble-even": "low-nibble-even",
        "high-first": "high-nibble-even",
        "high-nibble-even": "high-nibble-even",
    }
    _require(value in aliases, f"unsupported nibble pairing declaration: {value}")
    return aliases[value]


def _group_from_shapes(weight_shape, scale_shape, packed_mxfp4: bool) -> tuple[int, int]:
    _require(len(weight_shape) == 2 and len(scale_shape) == 2, "scaled tensors must be rank-2")
    _require(weight_shape[0] == scale_shape[0], "scale rows do not match weight rows")
    logical_cols = weight_shape[1] * (2 if packed_mxfp4 else 1)
    _require(scale_shape[1] > 0 and logical_cols % scale_shape[1] == 0,
             "scale columns do not divide the logical weight width")
    group = logical_cols // scale_shape[1]
    _require(group > 0, "measured group size is empty")
    return group, 1


def measure_groups(tensors: dict) -> dict:
    mx_groups = set()
    restore_groups = set()
    mx_axes = set()
    restore_axes = set()
    mx_scale_place = set()
    restore_scale_place = set()
    for name, row in tensors.items():
        encoding = row.get("encoding")
        scale_name = row.get("scale") or ""
        if encoding == "MXFP4-E2M1":
            _require(scale_name and scale_name in tensors, f"missing MXFP4 scale: {name}")
            scale = tensors[scale_name]
            group, axis = _group_from_shapes(row["shape"], scale["shape"], True)
            mx_groups.add(group)
            mx_axes.add(axis)
            mx_scale_place.add("sidecar" if scale_name.endswith(".weight_scale")
                               or scale_name.endswith("_scale") else "unknown")
            _require(scale.get("dtype") == "U8", f"MXFP4 scale dtype is not U8: {scale_name}")
        elif encoding == "BF16+FP8-qscale":
            _require(scale_name and scale_name in tensors, f"missing qscale: {name}")
            scale = tensors[scale_name]
            group, axis = _group_from_shapes(row["shape"], scale["shape"], False)
            restore_groups.add(group)
            restore_axes.add(axis)
            restore_scale_place.add("sidecar" if scale_name.endswith(".qscale_weight") else "unknown")
            _require(scale.get("dtype") == "F32", f"qscale dtype is not F32: {scale_name}")
    _require(len(mx_groups) == 1, "MXFP4 group size is missing or inconsistent")
    _require(len(mx_axes) == 1, "MXFP4 group axis is missing or inconsistent")
    _require(mx_scale_place == {"sidecar"}, "MXFP4 scales are not sidecar tensors")
    if restore_groups:
        _require(len(restore_groups) == 1, "restore group size is inconsistent")
        _require(len(restore_axes) == 1, "restore group axis is inconsistent")
        _require(restore_scale_place == {"sidecar"}, "qscale tensors are not sidecar")
    return {
        "mx_group": next(iter(mx_groups)),
        "mx_axis": next(iter(mx_axes)),
        "restore_group": next(iter(restore_groups)) if restore_groups else next(iter(mx_groups)),
        "restore_axis": next(iter(restore_axes)) if restore_axes else next(iter(mx_axes)),
    }


def decode_mxfp4(packed: bytes, scales: bytes, pairing: str, group_values: int = 32) -> list[float]:
    _require(group_values == 32, "CPU decode currently measures 32-value MXFP4 groups")
    _require(len(packed) * 2 == len(scales) * group_values, "packed MXFP4 length mismatch")
    _require(pairing in ("low-nibble-even", "high-nibble-even"), f"unknown pairing {pairing}")
    even_shift = 0 if pairing == "low-nibble-even" else 4
    odd_shift = 4 - even_shift
    out = []
    for group, scale in enumerate(scales):
        for i in range(group_values):
            shift = even_shift if i % 2 == 0 else odd_shift
            code = (packed[group * 16 + i // 2] >> shift) & 15
            out.append(math.ldexp(E2M1[code], scale - 127))
    return out


def swap_nibbles(packed: bytes) -> bytes:
    return bytes(((b & 0x0F) << 4) | (b >> 4) for b in packed)


def measure_nibble_pairing(params: dict, packed: bytes, scales: bytes) -> dict:
    _require(packed and scales, "MXFP4 sample is empty")
    low = decode_mxfp4(packed, scales, "low-nibble-even")
    high = decode_mxfp4(packed, scales, "high-nibble-even")
    declared = _declared_pairing(params)
    pairing = declared or "low-nibble-even"
    def probe_digest(values: list[float]) -> str:
        raw = bytearray()
        for value in values:
            if math.isfinite(value):
                raw.extend(struct.pack("<d", value))
            else:
                raw.extend(b"nonfinite")
        return digest(bytes(raw))

    chosen = low if pairing == "low-nibble-even" else high
    other = high if pairing == "low-nibble-even" else low
    return {
        "nibble_layout": "adjacent",
        "nibble_pairing": pairing,
        "pairing_probe": {
            "low_nibble_even_sha256": probe_digest(low),
            "high_nibble_even_sha256": probe_digest(high),
            "selected_sha256": probe_digest(chosen),
            "pairings_differ": low != high,
        },
        "selected_equals_alternate": chosen == other,
    }


def measure_restore(params: dict, groups: dict) -> dict:
    quant = params.get("quantization") or {}
    qformat = quant.get("qformat_weight")
    _require(qformat == "fp8_e4m3", "restore contract requires fp8_e4m3 qscale weights")
    _require(quant.get("qscheme_weight") == "BLOCK", "restore contract requires BLOCK qscheme")
    block_in = quant.get("block_size_in")
    _require(block_in == groups["restore_group"],
             "params block_size_in does not match measured qscale groups")
    return {
        "contract": "official.qscale_weight",
        "group_axis": groups["restore_axis"],
        "group_values": groups["restore_group"],
        "math": "div-e4m3-mul",
        "output": "BF16",
        "scale_dtype": "F32-pow2",
        "scale_placement": "sidecar",
    }


def measure_expert_blob(tensors: dict, source_order: list[str] | None = None) -> dict:
    names = source_order or list(tensors)
    seen = []
    for name in names:
        if ".experts." not in name:
            continue
        if name.endswith(".w1.weight") and "w1" not in seen:
            seen.append("w1")
        if name.endswith(".w2.weight") and "w2" not in seen:
            seen.append("w2")
    _require(seen, "could not measure expert blob roles")
    # Engine blob is [up=w1 | down=w2] when both roles exist. A partial fixture
    # records the roles that are actually present.
    roles = ["w1", "w2"] if set(seen) == {"w1", "w2"} else list(seen)
    return {
        "block_bytes": 17,
        "nibble_layout": "ggml-split",
        "roles": roles,
        "role_appearance": seen,
        "scale_placement": "block-start",
    }


def _layer_prefixes(params: dict) -> list[tuple[str, str]]:
    pattern = params.get("hybrid_layer_pattern")
    n_layers = params.get("n_layers")
    if not isinstance(pattern, str) or not isinstance(n_layers, int) or len(pattern) != n_layers:
        return []
    rows = []
    for i, letter in enumerate(pattern):
        rows.append((f"layers.{i}.", letter))
    if isinstance(params.get("mtp"), dict) and params["mtp"].get("n_layers"):
        rows.append(("mtp_layers.0.", "*"))
    return rows


def measure_concat_order(params: dict, tensors: dict) -> list[dict]:
    measured = []
    prefixes = _layer_prefixes(params)
    if not prefixes:
        # Incomplete fixture params: keep templates whose sources exist.
        for tmpl in CONCAT_TEMPLATES:
            if all(src in tensors or any(name.endswith(src) for name in tensors)
                   for src in tmpl["sources"]):
                measured.append(dict(tmpl))
        return measured or [dict(item) for item in CONCAT_TEMPLATES]
    for prefix, letter in prefixes:
        if letter == "*":
            measured.append({
                "dest": prefix + "attn_qkv",
                "sources": [prefix + s for s in CONCAT_TEMPLATES[0]["sources"]],
            })
            measured.append({
                "dest": prefix + "idx_kw",
                "sources": [prefix + s for s in CONCAT_TEMPLATES[1]["sources"]],
            })
        elif letter == "M":
            measured.append({
                "dest": prefix + "gdp_in",
                "sources": [prefix + s for s in CONCAT_TEMPLATES[2]["sources"]],
            })
            measured.append({
                "dest": prefix + "gdp_ab",
                "sources": [prefix + s for s in CONCAT_TEMPLATES[3]["sources"]],
            })
            measured.append({
                "dest": prefix + "gdp_conv",
                "sources": [prefix + s for s in CONCAT_TEMPLATES[4]["sources"]],
            })
    present = []
    for recipe in measured:
        if all(src in tensors for src in recipe["sources"]):
            present.append(recipe)
    return present or measured


def measure_load_order(params: dict, tensors: dict, source_order: list[str]) -> list[str]:
    prefixes = _layer_prefixes(params)
    if not prefixes:
        return list(source_order)
    load = []
    seen = set()

    def add(name):
        if name in tensors and name not in seen:
            seen.add(name)
            load.append(name)

    for prefix, letter in prefixes:
        if letter == "-":
            add(prefix + "ffn_norm.weight")
            add(prefix + "ffn.ffn.w1.weight")
            add(prefix + "ffn.ffn.w2.weight")
        else:
            add(prefix + "attention_norm.weight")
            if letter == "M":
                for src in CONCAT_TEMPLATES[2]["sources"] + CONCAT_TEMPLATES[3]["sources"] + CONCAT_TEMPLATES[4]["sources"]:
                    add(prefix + src)
                add(prefix + "attention.wo.weight")
            elif letter == "*":
                for src in CONCAT_TEMPLATES[0]["sources"]:
                    add(prefix + src)
                add(prefix + "attention.wo.weight")
                add(prefix + "attention.indexer.wq_b.weight")
                for src in CONCAT_TEMPLATES[1]["sources"]:
                    add(prefix + src)
        if letter in "ME*":
            add(prefix + "gate.weight")
            n_expert = ((params.get("moe") or {}).get("num_experts"))
            if isinstance(n_expert, int):
                for expert in range(n_expert):
                    add(f"{prefix}experts.{expert}.w1.weight")
                    add(f"{prefix}experts.{expert}.w2.weight")
    for name in ("norm.weight", "tok_embeddings.weight", "output.weight"):
        add(name)
    for name in source_order:
        add(name)
    return load


def _sample_mxfp4(root: Path, tensors: dict) -> tuple[bytes, bytes]:
    name = next(n for n, row in tensors.items() if row.get("encoding") == "MXFP4-E2M1")
    row = tensors[name]
    scale = tensors[row["scale"]]

    def read(item):
        path = root / item["shard"]
        with path.open("rb") as f:
            f.seek(item["offset"])
            data = f.read(item["size"])
        _require(len(data) == item["size"], f"short read: {name}")
        return data

    packed, scales = read(row), read(scale)
    # Probe the first group of the first row so pairing decode is cheap.
    return packed[:16], scales[:1]


def measure_layout(root: Path, tensors: dict) -> dict:
    params = read_params(root)
    source_order = measure_source_order(root)
    _require(set(source_order) == set(tensors), "source order does not cover the tensor inventory")
    groups = measure_groups(tensors)
    packed, scales = _sample_mxfp4(root, tensors)
    pairing = measure_nibble_pairing(params, packed, scales)
    restore = measure_restore(params, groups)
    expert = measure_expert_blob(tensors, source_order)
    concat = measure_concat_order(params, tensors)
    load_order = measure_load_order(params, tensors, source_order)
    moe = params.get("moe") or {}
    _require(moe.get("experts_fake_quant") == "mxfp4", "expert encoding is not mxfp4")
    layout = {
        "concat_order": concat,
        "expert_blob": expert,
        "group_axis": groups["mx_axis"],
        "group_values": groups["mx_group"],
        "load_order": load_order,
        "mxfp4": {
            "encoding": "MXFP4-E2M1",
            "nibble_layout": pairing["nibble_layout"],
            "nibble_pairing": pairing["nibble_pairing"],
            "pairing_probe": pairing["pairing_probe"],
            "scale_dtype": "UE8M0",
            "scale_placement": "sidecar",
        },
        "restore": restore,
        "rewrite": "none",
        "source_order": source_order,
    }
    return layout


def select_mapping(layout: dict) -> dict:
    """Choose the engine mapping from a recorded layout identity."""
    _require(isinstance(layout, dict), "layout identity missing")
    mx = layout.get("mxfp4") or {}
    restore = layout.get("restore") or {}
    blob = layout.get("expert_blob") or {}
    _require(layout.get("rewrite") == "none", "layout rewrite is not native")
    _require(mx.get("encoding") == "MXFP4-E2M1", "recorded expert encoding is not MXFP4-E2M1")
    _require(mx.get("nibble_layout") == "adjacent", "recorded nibble layout is not adjacent")
    _require(mx.get("scale_placement") == "sidecar", "recorded MXFP4 scales are not sidecar")
    _require(mx.get("scale_dtype") == "UE8M0", "recorded MXFP4 scale dtype is not UE8M0")
    _require(layout.get("group_values") == 32 and layout.get("group_axis") == 1,
             "recorded MXFP4 group geometry is not 32 along axis 1")
    _require(restore.get("contract") == "official.qscale_weight",
             "recorded restore contract is not official.qscale_weight")
    _require(restore.get("math") == "div-e4m3-mul" and restore.get("output") == "BF16",
             "recorded restore math is not qscale restore to BF16")
    _require(restore.get("scale_placement") == "sidecar" and restore.get("group_values") == 32,
             "recorded restore scale placement/group does not match the engine")
    _require(blob.get("roles") == ["w1", "w2"], "recorded expert blob roles are not w1|w2")
    _require(blob.get("scale_placement") == "block-start" and blob.get("block_bytes") == 17,
             "recorded expert blob packing is not ggml MXFP4-17")
    _require(blob.get("nibble_layout") == "ggml-split",
             "recorded expert blob nibble layout is not ggml-split")
    pairing = mx.get("nibble_pairing")
    if pairing == "low-nibble-even":
        mapping = OFFICIAL_MAPPING
        remap = False
    elif pairing == "high-nibble-even":
        mapping = REMAP_HIGH_NIBBLE
        remap = True
    else:
        raise LayoutError(f"no engine mapping for nibble pairing {pairing!r}")
    concat = layout.get("concat_order")
    _require(isinstance(concat, list) and concat, "concat order is missing")
    _require(isinstance(layout.get("source_order"), list) and layout["source_order"],
             "source/tensor order is missing")
    _require(isinstance(layout.get("load_order"), list) and layout["load_order"],
             "load order is missing")
    return {
        "name": mapping,
        "nibble_pairing": pairing,
        "remap_nibbles": remap,
        "restore": "official.qscale_weight",
        "rewrite": "none",
        "expert_roles": ["w1", "w2"],
        "group_values": 32,
    }


def require_layout_identity(kir: dict, plan: dict) -> dict:
    layout = kir.get("layout")
    plan_layout = plan.get("layout")
    _require(isinstance(layout, dict), "model.kir missing layout identity")
    _require(isinstance(plan_layout, dict), "execution.kplan missing layout identity")
    _require(layout == plan_layout, "execution.kplan layout identity does not match model.kir")
    recorded = kir.get("layout_id")
    plan_id = plan.get("layout_id")
    expect = layout_id(layout)
    _require(recorded == expect, "model.kir layout_id does not match layout")
    _require(plan_id == expect, "execution.kplan layout_id does not match layout")
    mapping = select_mapping(layout)
    _require(plan.get("mapping") == mapping["name"],
             "execution.kplan mapping does not match the recorded layout")
    # Top-level leftovers from the old stamp must not disagree with the identity.
    if "nibble_order" in kir:
        aliases = {"low-first": "low-nibble-even", "high-first": "high-nibble-even"}
        stamped = aliases.get(kir["nibble_order"], kir["nibble_order"])
        _require(stamped == layout["mxfp4"]["nibble_pairing"],
                 "model.kir nibble_order disagrees with measured layout")
    if "group_values" in kir:
        _require(kir["group_values"] == layout["group_values"],
                 "model.kir group_values disagrees with measured layout")
    return mapping


def map_mxfp4_bytes(packed: bytes, mapping: dict) -> bytes:
    if mapping.get("remap_nibbles"):
        return swap_nibbles(packed)
    return packed


def _declared_unknown_format(params: dict) -> str | None:
    blobs = [params, params.get("quantization") or {}, params.get("moe") or {},
             params.get("converted") or {}]
    keys = ("qformat_weight", "experts_fake_quant", "quant_method", "format",
            "weight_format", "quantization")
    found = []
    for blob in blobs:
        if isinstance(blob, str):
            found.append(blob)
            continue
        if not isinstance(blob, dict):
            continue
        for key in keys:
            value = blob.get(key)
            if isinstance(value, str):
                found.append(value)
    for value in found:
        lowered = value.casefold()
        for marker in UNKNOWN_FORMAT_MARKERS:
            if marker in lowered:
                return value
    return None


def tensor_format(name: str, row: dict) -> str:
    fmt = row.get("format")
    encoding = row.get("encoding")
    if isinstance(encoding, str) and encoding:
        _require(encoding in IMPLEMENTED_FORMATS, f"unknown format {encoding} on {name}")
        if isinstance(fmt, str) and fmt:
            _require(encoding == fmt, f"unknown format {encoding} on {name}")
    chosen = fmt or encoding or row.get("dtype")
    _require(isinstance(chosen, str) and chosen, f"tensor {name} is missing a format")
    return chosen


def layout_path_for(fmt: str, layout: dict) -> str:
    _require(fmt in IMPLEMENTED_FORMATS, f"unknown format {fmt}")
    if fmt == "MXFP4-E2M1":
        pairing = ((layout.get("mxfp4") or {}).get("nibble_pairing")
                   or "low-nibble-even")
        if pairing == "high-nibble-even":
            return "mxfp4-adjacent-sidecar-high-nibble"
        _require(pairing == "low-nibble-even", f"no layout path for MXFP4 pairing {pairing}")
        return "mxfp4-adjacent-sidecar"
    return IMPLEMENTED_FORMATS[fmt]


def bind_tensor_formats(params: dict, tensors: dict, layout: dict) -> dict:
    unknown = _declared_unknown_format(params)
    _require(unknown is None, f"unknown format {unknown}")
    moe = params.get("moe") or {}
    if "experts_fake_quant" in moe:
        _require(moe.get("experts_fake_quant") == "mxfp4",
                 f"unknown format {moe.get('experts_fake_quant')}")
    quant = params.get("quantization") or {}
    if "qformat_weight" in quant:
        _require(quant.get("qformat_weight") == "fp8_e4m3",
                 f"unknown format {quant.get('qformat_weight')}")
    seen = set()
    tensor_formats = {}
    for name, row in tensors.items():
        fmt = tensor_format(name, row)
        _require(fmt in IMPLEMENTED_FORMATS, f"unknown format {fmt} on {name}")
        encoding = row.get("encoding")
        if isinstance(encoding, str) and encoding:
            _require(encoding in IMPLEMENTED_FORMATS and encoding == fmt,
                     f"unknown format {encoding} on {name}")
        path = layout_path_for(fmt, layout)
        recorded_layout = {}
        if fmt == "MXFP4-E2M1":
            recorded_layout = {
                "nibble_layout": layout["mxfp4"]["nibble_layout"],
                "nibble_pairing": layout["mxfp4"]["nibble_pairing"],
                "scale_placement": layout["mxfp4"]["scale_placement"],
                "group_values": layout["group_values"],
                "group_axis": layout["group_axis"],
            }
        elif fmt == "BF16+FP8-qscale":
            recorded_layout = {
                "contract": layout["restore"]["contract"],
                "math": layout["restore"]["math"],
                "output": layout["restore"]["output"],
                "scale_placement": layout["restore"]["scale_placement"],
                "group_values": layout["restore"]["group_values"],
                "group_axis": layout["restore"]["group_axis"],
            }
        elif fmt in ("UE8M0", "F32-pow2"):
            recorded_layout = {"scale_placement": "sidecar"}
        else:
            recorded_layout = {"rewrite": "none"}
        row["format"] = fmt
        row["layout_path"] = path
        row["layout"] = recorded_layout
        tensor_formats[name] = {"format": fmt, "layout_path": path, "layout": recorded_layout}
        seen.add(fmt)
    _require(seen, "checkpoint has no tensor formats")
    layout["mixed"] = len(seen) > 1
    layout["formats"] = sorted(seen)
    layout["tensor_formats"] = tensor_formats
    return layout


def require_tensor_formats(kir: dict, plan: dict) -> None:
    tensors = kir.get("tensors")
    _require(isinstance(tensors, dict) and tensors, "model.kir missing per-tensor formats")
    layout = kir.get("layout") or {}
    recorded = layout.get("tensor_formats")
    _require(isinstance(recorded, dict) and recorded, "layout missing per-tensor formats")
    _require(set(recorded) == set(tensors), "per-tensor format inventory does not match tensors")
    formats = set()
    for name, row in tensors.items():
        _require(isinstance(row, dict), f"tensor {name} is not an object")
        fmt = tensor_format(name, row)
        _require(fmt in IMPLEMENTED_FORMATS, f"unknown format {fmt} on {name}")
        encoding = row.get("encoding")
        if isinstance(encoding, str) and encoding:
            _require(encoding in IMPLEMENTED_FORMATS and encoding == fmt,
                     f"unknown format {encoding} on {name}")
        path = row.get("layout_path")
        expect_path = layout_path_for(fmt, layout)
        _require(path == expect_path, f"tensor {name} layout path does not match format {fmt}")
        ident = recorded.get(name) or {}
        _require(ident.get("format") == fmt and ident.get("layout_path") == path,
                 f"tensor {name} format record disagrees with layout identity")
        if fmt == "MXFP4-E2M1":
            tensor_layout = row.get("layout") or {}
            mx = layout.get("mxfp4") or {}
            _require(tensor_layout.get("nibble_pairing") == mx.get("nibble_pairing"),
                     f"tensor {name} nibble pairing does not match layout identity")
            _require(tensor_layout.get("scale_placement") == mx.get("scale_placement"),
                     f"tensor {name} scale placement does not match layout identity")
        if fmt == "BF16+FP8-qscale":
            tensor_layout = row.get("layout") or {}
            restore = layout.get("restore") or {}
            _require(tensor_layout.get("math") == restore.get("math"),
                     f"tensor {name} restore math does not match layout identity")
        formats.add(fmt)
    _require(layout.get("formats") == sorted(formats),
             "layout format list does not match per-tensor formats")
    plan_layout = plan.get("layout") or {}
    _require(plan_layout.get("tensor_formats") == recorded,
             "execution.kplan per-tensor formats do not match model.kir")
    # Official Nano is mixed: MXFP4 experts, qscale projections, native BF16/F32.
    observed_mixed = len(formats) > 1
    if "mixed" in layout:
        _require(layout.get("mixed") is observed_mixed,
                 "layout mixed flag does not match per-tensor formats")
    if observed_mixed:
        _require("MXFP4-E2M1" in formats, "mixed checkpoint is missing MXFP4 experts")
        _require("BF16" in formats or "BF16+FP8-qscale" in formats,
                 "mixed checkpoint is missing BF16 tensors")


def select_kplan_kernel(defaults: dict) -> dict:
    """Select the implemented kernel path named by kplan defaults. No autotuner."""
    _require(isinstance(defaults, dict), "execution.kplan missing kernel/layout/context defaults")
    kernel = defaults.get("kernel")
    kernels = defaults.get("kernels")
    _require(defaults.get("rewrite") == "none", "execution.kplan defaults refuse MXFP8 rewrite")
    if kernel == "kestrel-basalt/mistral5/bf16-mxfp4":
        _require(isinstance(kernels, dict) and kernels.get("experts") == "basalt.mistral5.mxfp4"
                 and kernels.get("projections") == "basalt.mistral5.bf16"
                 and kernels.get("gdp") == "basalt.mistral5.bf16"
                 and kernels.get("output") == "basalt.mistral5.bf16"
                 and kernels.get("restore") == "official.qscale_weight",
                 "unimplemented kernel default: " + str(kernel))
        return {"family": "mistral5", "kernel": kernel, "kernels": dict(kernels)}
    if kernel in ("kestrel-basalt/mistral5/exl3-mixed", "kestrel-basalt/mistral5/exl3"):
        _require(isinstance(kernels, dict) and kernels.get("experts") == "basalt.mistral5.exl3"
                 and kernels.get("projections") == "basalt.mistral5.exl3"
                 and kernels.get("gdp") == "basalt.mistral5.exl3"
                 and kernels.get("output") == "basalt.mistral5.exl3"
                 and kernels.get("restore") == "none",
                 "unimplemented kernel default: " + str(kernel))
        return {"family": "mistral5", "kernel": kernel, "kernels": dict(kernels)}
    if kernel == "kestrel-basalt/museglimmer/nvfp4-mixed":
        _require(isinstance(kernels, dict) and kernels.get("mlp") == "basalt.museglimmer.nvfp4"
                 and kernels.get("attention") == "basalt.museglimmer.w4a16-nvfp4"
                 and kernels.get("embed") == "basalt.museglimmer.w4a16-nvfp4"
                 and kernels.get("output") == "basalt.museglimmer.w4a16-nvfp4"
                 and kernels.get("vision_mxfp8") == "basalt.museglimmer.mxfp8"
                 and kernels.get("vision_w4a16") == "basalt.museglimmer.w4a16-nvfp4"
                 and kernels.get("rewrite") == "none",
                 "unimplemented kernel default: " + str(kernel))
        return {"family": "museglimmer", "kernel": kernel, "kernels": dict(kernels)}
    raise LayoutError("unimplemented kernel default: " + str(kernel))


def read_kplan_defaults(plan: dict) -> dict:
    """Read kernel/layout/context defaults from execution.kplan. No autotuner."""
    _require(isinstance(plan, dict), "execution.kplan is not an object")
    defaults = plan.get("defaults")
    _require(isinstance(defaults, dict), "execution.kplan missing kernel/layout/context defaults")
    _require(defaults.get("sm") == 120 and defaults.get("tp") == 1 and defaults.get("rank") == 0,
             "execution.kplan defaults are not SM120 TP1 rank 0")
    _require(defaults.get("values") == "native" and defaults.get("rewrite") == "none",
             "execution.kplan defaults refuse MXFP8 rewrite")
    _require(defaults.get("context") == "sm120-tp1-rank0",
             "execution.kplan context default is not sm120-tp1-rank0")
    kernel = defaults.get("kernel")
    kernels = defaults.get("kernels")
    if kernel in ("kestrel-basalt/mistral5/exl3-mixed", "kestrel-basalt/mistral5/exl3"):
        _require(isinstance(kernels, dict) and kernels.get("experts") == "basalt.mistral5.exl3"
                 and kernels.get("projections") == "basalt.mistral5.exl3"
                 and kernels.get("gdp") == "basalt.mistral5.exl3"
                 and kernels.get("output") == "basalt.mistral5.exl3"
                 and kernels.get("restore") == "none",
                 "execution.kplan kernel defaults are not the native EXL3 path")
    else:
        _require(kernel == "kestrel-basalt/mistral5/bf16-mxfp4",
                 "execution.kplan kernel default is not the native BF16/MXFP4 path")
        _require(isinstance(kernels, dict) and kernels.get("experts") == "basalt.mistral5.mxfp4"
                 and kernels.get("projections") == "basalt.mistral5.bf16"
                 and kernels.get("gdp") == "basalt.mistral5.bf16"
                 and kernels.get("output") == "basalt.mistral5.bf16"
                 and kernels.get("restore") == "official.qscale_weight",
                 "execution.kplan kernel defaults are not the native mixed path")
    mapping = plan.get("mapping")
    _require(isinstance(mapping, str) and mapping,
             "execution.kplan mapping default is missing")
    _require(defaults.get("mapping") == mapping,
             "execution.kplan mapping default does not match the plan")
    _require(defaults.get("layout_id") == plan.get("layout_id"),
             "execution.kplan layout default does not match the plan")
    _require("mxfp8" not in str(defaults.get("kernel", "")),
             "execution.kplan defaults refuse MXFP8 rewrite")
    select_kplan_kernel(defaults)
    return defaults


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
    }
