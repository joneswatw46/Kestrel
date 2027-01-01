"""Standalone, self-verifying .kestrel model directories.

A .kestrel pack keeps official precision (no MXFP8 rewrite). Conversion writes
realized dense/expert images plus config, tokenizer, sampling, and plan files.
It does not copy the original safetensors shards. Source identity and content
hashes are recorded, and the pack is published only when complete.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import struct
import tempfile
from pathlib import Path

from text.official import OFFICIAL, OfficialDirError, refuse_basalt
from text import nano_exl3

import sys

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import muse_nvfp4  # noqa: E402

FORMAT_NAME = "kestrel"
FORMAT_VERSION = 2
LEGACY_FORMAT_VERSION = 1
WEIGHTS_INDEX_MAGIC = "kestrel-weights-v2"
MANIFEST_NAME = "kestrel.manifest"
RECEIPT_NAME = "hash.receipt"
PLAN_FILES = ("model.lock", "model.kir", "execution.kplan")
PARTIAL_SUFFIX = ".partial"
ASSISTANT_DIR = "assistant"
DENSE_IMAGE = "native-dense.bin"
EXPERT_IMAGE = "native-experts.bin"
MUSE_DENSE_IMAGE = "muse-native-dense.bin"
ASSISTANT_IMAGE = "native-assistant.bin"

SIDECAR_NAMES = (
    "params.json",
    "tekken.json",
    "config.json",
    "quantization_config.json",
    "hf_quant_config.json",
    "qat_quantization_spec.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "README.md",
    "consolidated.safetensors.index.json",
    "model.safetensors.index.json",
    "kestrel-source.json",
)
WEIGHT_INDEX_NAMES = {
    "consolidated.safetensors.index.json",
    "model.safetensors.index.json",
}

SAMPLING_VALUE_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
)
SAMPLING_TOKEN_KEYS = ("eos_token_id", "bos_token_id", "pad_token_id")
SAMPLING_LIMIT_KEYS = ("max_new_tokens",)
PRESET_HINTS = ("thinking", "non-thinking", "non_thinking", "instruct", "chat")

_PROCESS_VERIFIED: dict[str, dict] = {}


class KestrelPackError(OfficialDirError):
    """The .kestrel pack is missing, incomplete, or failed verification."""


def encode(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_identity(path: Path) -> dict[str, int]:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise KestrelPackError(f"not a regular file: {path.name}")
    return dict(dev=info.st_dev, ino=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def timestamps_are_coarse(identities: dict[str, dict[str, int]]) -> bool:
    for row in identities.values():
        if int(row["mtime_ns"]) % 1_000_000_000 == 0 and int(row["ctime_ns"]) % 1_000_000_000 == 0:
            return True
    return False


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise KestrelPackError("duplicate JSON field")
    return fields


def is_kestrel_name(path: str | Path) -> bool:
    return Path(path).name.endswith(".kestrel")


def is_kestrel_dir(path: str | Path) -> bool:
    root = Path(path)
    if (root / MANIFEST_NAME).is_file():
        return True
    return root.is_dir() and is_kestrel_name(root)


def family_of_source(root: Path) -> str:
    if muse_nvfp4.looks_like_muse_dir(root):
        return "muse-nvfp4"
    if nano_exl3.looks_like_nano_exl3_dir(root):
        return "nano-exl3"
    if all((root / name).is_file() for name in OFFICIAL):
        return "nano-mxfp4"
    raise KestrelPackError("not a convertible source directory")


def source_file_names(root: Path, family: str) -> list[str]:
    names: list[str] = []
    if family == "muse-nvfp4":
        names.extend(muse_nvfp4.MUSE_OFFICIAL)
    elif family == "nano-exl3":
        names.extend(nano_exl3.REQUIRED)
        for path in sorted(root.iterdir()):
            if path.name.startswith("model-") and path.name.endswith(".safetensors"):
                names.append(path.name)
    else:
        names.extend(OFFICIAL)
    for extra in SIDECAR_NAMES:
        if extra not in names and (root / extra).is_file():
            names.append(extra)
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name not in names:
            if path.suffix in {".safetensors", ".json", ".jinja", ".txt", ".md"}:
                if path.name not in PLAN_FILES and path.name not in {MANIFEST_NAME, RECEIPT_NAME}:
                    names.append(path.name)
    missing = [name for name in names if not (root / name).is_file()]
    if missing:
        raise KestrelPackError(f"missing source file: {missing[0]}")
    return names


def assistant_file_names(assistant: Path) -> list[str]:
    names = list(muse_nvfp4.ASSISTANT_OFFICIAL)
    for extra in SIDECAR_NAMES:
        if extra not in names and (assistant / extra).is_file():
            names.append(extra)
    missing = [name for name in muse_nvfp4.ASSISTANT_OFFICIAL if not (assistant / name).is_file()]
    if missing:
        raise KestrelPackError(f"missing assistant file: {missing[0]}")
    return names


def _read_safetensors_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as handle:
        raw = handle.read(8)
        if len(raw) != 8:
            raise KestrelPackError(f"short safetensors header: {path.name}")
        header_len = struct.unpack("<Q", raw)[0]
        if header_len == 0 or header_len > 100_000_000:
            raise KestrelPackError(f"invalid safetensors header: {path.name}")
        text = handle.read(header_len)
        if len(text) != header_len:
            raise KestrelPackError(f"short safetensors JSON: {path.name}")
    try:
        header = json.loads(text)
    except json.JSONDecodeError as exc:
        raise KestrelPackError(f"safetensors JSON: {path.name}: {exc}") from exc
    if not isinstance(header, dict):
        raise KestrelPackError(f"safetensors JSON is not an object: {path.name}")
    return 8 + header_len, header


def _iter_shard_tensors(root: Path, shard_name: str):
    path = root / shard_name
    base, header = _read_safetensors_header(path)
    for name, entry in header.items():
        if name == "__metadata__" or not isinstance(entry, dict):
            continue
        offsets = entry.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) < 2:
            raise KestrelPackError(f"missing data_offsets: {name}")
        start, end = int(offsets[0]), int(offsets[1])
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        if not isinstance(dtype, str) or not isinstance(shape, list):
            raise KestrelPackError(f"missing dtype or shape: {name}")
        yield name, path, base + start, end - start, dtype, [int(dim) for dim in shape]


def _shape_text(shape: list[int]) -> str:
    if not shape:
        return "-"
    return ",".join(str(dim) for dim in shape)


def _weight_shards(root: Path, family: str) -> list[str]:
    if family == "nano-mxfp4":
        return [name for name in OFFICIAL if name.endswith(".safetensors")]
    if family == "muse-nvfp4":
        return [name for name in muse_nvfp4.MUSE_OFFICIAL if name.endswith(".safetensors")]
    return sorted(
        path.name for path in root.iterdir()
        if path.name.startswith("model-") and path.name.endswith(".safetensors")
    )


def _is_expert_tensor(name: str) -> bool:
    return ".experts." in name or name.startswith("experts.")


def _write_image(dest: Path, rows: list[tuple[str, Path, int, int, str, list[int]]], identity: str) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    idx_path = Path(str(dest) + ".idx")
    mapping_path = Path(str(dest) + ".mapping")
    offset = 0
    index_lines = [f"{WEIGHTS_INDEX_MAGIC} {dest.name}"]
    with tmp.open("wb") as out:
        for name, shard, start, size, dtype, shape in rows:
            if " " in name or " " in dtype:
                raise KestrelPackError(f"tensor name cannot be packed: {name}")
            with shard.open("rb") as handle:
                handle.seek(start)
                remaining = size
                while remaining:
                    chunk = handle.read(min(remaining, 8 << 20))
                    if not chunk:
                        raise KestrelPackError(f"short read while realizing {name}")
                    out.write(chunk)
                    remaining -= len(chunk)
            index_lines.append(f"{name} {offset} {size} {dtype} {_shape_text(shape)}")
            offset += size
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, dest)
    idx_tmp = idx_path.with_name(idx_path.name + ".tmp")
    idx_tmp.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    os.replace(idx_tmp, idx_path)
    mapping_path.write_text(identity + "\n", encoding="utf-8")


def realize_weight_images(root: Path, family: str, content_id: str,
                          assistant: Path | None = None) -> list[str]:
    """Write realized dense/expert images from official-precision source tensors."""
    dest_root = root
    return _realize_weight_images(root, dest_root, family, content_id, assistant)


def _realize_weight_images(source: Path, dest_root: Path, family: str, content_id: str,
                           assistant: Path | None = None) -> list[str]:
    written: list[str] = []
    dense_rows: list[tuple[str, Path, int, int, str, list[int]]] = []
    expert_rows: list[tuple[str, Path, int, int, str, list[int]]] = []
    for shard in _weight_shards(source, family):
        path = source / shard
        if not path.is_file():
            raise KestrelPackError(f"missing source file: {shard}")
        for name, shard_path, start, size, dtype, shape in _iter_shard_tensors(source, shard):
            row = (name, shard_path, start, size, dtype, shape)
            if family != "muse-nvfp4" and _is_expert_tensor(name):
                expert_rows.append(row)
            else:
                dense_rows.append(row)
    if not dense_rows and not expert_rows:
        raise KestrelPackError("source shards contain no tensors")
    dense_name = MUSE_DENSE_IMAGE if family == "muse-nvfp4" else DENSE_IMAGE
    identity = f"kestrel-realized-v2\n{family}\n{content_id}\n"
    if not dense_rows:
        raise KestrelPackError("source shards contain no dense tensors")
    _write_image(dest_root / dense_name, dense_rows, identity)
    written.extend([dense_name, dense_name + ".idx", dense_name + ".mapping"])
    if family != "muse-nvfp4":
        if not expert_rows:
            raise KestrelPackError("source shards contain no expert tensors")
        _write_image(dest_root / EXPERT_IMAGE, expert_rows, identity)
        written.extend([EXPERT_IMAGE, EXPERT_IMAGE + ".idx", EXPERT_IMAGE + ".mapping"])
    if assistant is not None:
        shard = assistant / "model.safetensors"
        if not shard.is_file():
            raise KestrelPackError("missing assistant file: model.safetensors")
        assistant_rows = list(_iter_shard_tensors(assistant, "model.safetensors"))
        if not assistant_rows:
            raise KestrelPackError("assistant shard contains no tensors")
        _write_image(dest_root / ASSISTANT_IMAGE, assistant_rows, identity + "assistant\n")
        written.extend([ASSISTANT_IMAGE, ASSISTANT_IMAGE + ".idx", ASSISTANT_IMAGE + ".mapping"])
    return written


def pack_metadata_names(root: Path, family: str) -> list[str]:
    """Source files that stay in a converted-only pack. Weight shards stay out."""
    names = []
    for name in source_file_names(root, family):
        if name.endswith(".safetensors") or name in WEIGHT_INDEX_NAMES:
            continue
        names.append(name)
    return names


def assistant_metadata_names(assistant: Path) -> list[str]:
    names = []
    for name in assistant_file_names(assistant):
        if name.endswith(".safetensors") or name in WEIGHT_INDEX_NAMES:
            continue
        names.append(name)
    if "config.json" not in names:
        raise KestrelPackError("missing assistant file: config.json")
    return names


def read_packed_index(pack: Path, image: str) -> dict[str, dict]:
    path = pack / (image + ".idx")
    image_path = pack / image
    if not path.is_file() or not image_path.is_file():
        raise KestrelPackError(f"incomplete .kestrel pack: missing {image}")
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != f"{WEIGHTS_INDEX_MAGIC} {image}":
        raise KestrelPackError(f"packed weight index is not {WEIGHTS_INDEX_MAGIC}: {image}")
    size = image_path.stat().st_size
    tensors = {}
    for line in lines[1:]:
        parts = line.split()
        if len(parts) != 5:
            raise KestrelPackError(f"packed weight index is invalid: {image}")
        name, offset_s, bytes_s, dtype, shape_s = parts
        offset, nbytes = int(offset_s), int(bytes_s)
        if offset < 0 or nbytes < 0 or offset + nbytes > size:
            raise KestrelPackError(f"packed weight index is out of range: {name}")
        shape = [] if shape_s == "-" else [int(dim) for dim in shape_s.split(",")]
        if name in tensors:
            raise KestrelPackError(f"packed weight index repeats {name}")
        tensors[name] = dict(image=image, offset=offset, bytes=nbytes, dtype=dtype, shape=shape)
    if not tensors:
        raise KestrelPackError(f"packed weight index is empty: {image}")
    return tensors


def read_packed_tensor(pack: Path, record: dict) -> bytes:
    path = pack / record["image"]
    with path.open("rb") as handle:
        handle.seek(record["offset"])
        data = handle.read(record["bytes"])
    if len(data) != record["bytes"]:
        raise KestrelPackError(f"short read of packed tensor in {record['image']}")
    return data


def load_packed_tensors(pack: str | Path) -> dict[str, dict]:
    """Index converted-only pack tensors. Does not open original safetensors."""
    root = Path(pack)
    manifest = read_manifest(root)
    family = manifest.get("family")
    tensors: dict[str, dict] = {}
    if family == "muse-nvfp4":
        tensors.update(read_packed_index(root, MUSE_DENSE_IMAGE))
    else:
        tensors.update(read_packed_index(root, DENSE_IMAGE))
        tensors.update(read_packed_index(root, EXPERT_IMAGE))
    if manifest.get("assistant"):
        for name, record in read_packed_index(root, ASSISTANT_IMAGE).items():
            if name in tensors:
                raise KestrelPackError(f"packed weight index repeats {name}")
            tensors[name] = record
    return tensors


def _copy_file(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def _documented_presets(root: Path) -> dict:
    """Copy sampling presets that official README or chat templates actually name."""
    presets: dict[str, dict] = {}
    texts: list[tuple[str, str]] = []
    for name in ("README.md", "chat_template.json", "chat_template.jinja",
                 "tokenizer_config.json", "generation_config.json"):
        path = root / name
        if path.is_file():
            try:
                texts.append((name, path.read_text(encoding="utf-8", errors="replace")))
            except OSError:
                continue
    key_re = re.compile(
        r"(temperature|top_p|top_k|min_p|repetition_penalty|presence_penalty|"
        r"frequency_penalty|max_new_tokens)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
        re.IGNORECASE,
    )
    for source, text in texts:
        lowered = text.lower()
        for hint in PRESET_HINTS:
            if hint not in lowered:
                continue
            window = []
            for match in re.finditer(re.escape(hint), lowered):
                start = max(0, match.start() - 240)
                end = min(len(text), match.end() + 240)
                window.append(text[start:end])
            values = {}
            for chunk in window:
                for key, raw in key_re.findall(chunk):
                    number = float(raw) if "." in raw else int(raw)
                    values[key.lower()] = number
            if values:
                presets[hint.replace("-", "_")] = {"source": source, "values": values}
    return presets


def _sampling_values_from_object(config: dict) -> dict:
    defaults: dict = {}
    for key in SAMPLING_VALUE_KEYS + SAMPLING_LIMIT_KEYS:
        if key in config and config[key] is not None:
            defaults[key] = config[key]
    for key in SAMPLING_TOKEN_KEYS:
        if key in config and config[key] is not None:
            defaults[key] = config[key]
    if config.get("do_sample") is False:
        defaults["temperature"] = 0
        defaults["do_sample"] = False
    elif "do_sample" in config:
        defaults["do_sample"] = config["do_sample"]
    return defaults


def _sidecar_sampling(root: Path) -> tuple[dict, dict] | None:
    """Read official sampling from kestrel-source.json. Never invent values."""
    path = root / "kestrel-source.json"
    if not path.is_file():
        return None
    raw = path.read_bytes()
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise KestrelPackError(f"kestrel-source.json: {exc}") from exc
    if not isinstance(obj, dict):
        raise KestrelPackError("kestrel-source.json must be a JSON object")
    block = obj.get("sampling")
    if block is None:
        block = obj.get("generation_config")
    if block is None:
        block = obj
    if not isinstance(block, dict):
        raise KestrelPackError("kestrel-source.json sampling must be an object")
    values = _sampling_values_from_object(block)
    provenance = {
        "file": "kestrel-source.json",
        "sha256": digest(raw),
    }
    if "provenance" in block:
        provenance["sampling"] = block["provenance"]
    elif "provenance" in obj:
        provenance["sampling"] = obj["provenance"]
    if "upstream" in obj:
        provenance["upstream"] = obj["upstream"]
    return values, provenance


def materialize_generation_config(root: Path) -> None:
    """Keep a verbatim generation_config.json, or write one from official sidecar values."""
    path = root / "generation_config.json"
    if path.is_file():
        return
    sidecar = _sidecar_sampling(root)
    if sidecar is None:
        return
    values, _provenance = sidecar
    if not values:
        return
    path.write_bytes(encode(values) + b"\n")


def build_sampling_section(root: Path) -> dict:
    path = root / "generation_config.json"
    sidecar = _sidecar_sampling(root)
    if not path.is_file():
        return {"present": False, "source": None, "sha256": None, "defaults": {},
                "presets": {}, "provenance": None}
    raw = path.read_bytes()
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise KestrelPackError(f"generation_config.json: {exc}") from exc
    if not isinstance(config, dict):
        raise KestrelPackError("generation_config.json must be a JSON object")
    defaults = _sampling_values_from_object(config)
    if not defaults:
        return {"present": False, "source": "generation_config.json", "sha256": digest(raw),
                "defaults": {}, "presets": _documented_presets(root), "provenance": None}
    provenance = None
    if sidecar is not None:
        provenance = sidecar[1]
    return {
        "present": True,
        "source": "generation_config.json",
        "sha256": digest(raw),
        "defaults": defaults,
        "presets": _documented_presets(root),
        "provenance": provenance,
    }


def _validate_packed_sampling(defaults: dict) -> None:
    from text.engine import sampling_from_generation_config, finite_number, whole_int

    sampling_from_generation_config(defaults)
    for key in ("repetition_penalty", "presence_penalty", "frequency_penalty"):
        if key in defaults and defaults[key] is not None:
            finite_number(defaults[key], key)
    for key in ("max_new_tokens", "eos_token_id", "bos_token_id", "pad_token_id"):
        if key in defaults and defaults[key] is not None:
            if isinstance(defaults[key], list):
                for item in defaults[key]:
                    whole_int(item, key)
            else:
                whole_int(defaults[key], key)


def sampling_defaults_from_manifest(manifest: dict, family: str) -> dict:
    from text.engine import default_sampling

    sampling = default_sampling("muse" if family == "muse-nvfp4" else "nano")
    section = manifest.get("sampling") or {}
    if not section.get("present"):
        return sampling
    packed = section.get("defaults") or {}
    _validate_packed_sampling(packed)
    for key in ("temperature", "top_p", "min_p"):
        if key in packed and packed[key] is not None:
            sampling[key] = packed[key]
    for key in ("top_k", "seed"):
        if key in packed and packed[key] is not None:
            sampling[key] = packed[key]
    for key in ("repetition_penalty", "presence_penalty", "frequency_penalty",
                "max_new_tokens", "eos_token_id", "bos_token_id", "pad_token_id"):
        if key in packed and packed[key] is not None:
            sampling[key] = packed[key]
    return sampling


def _hash_tree(root: Path, names: list[str]) -> dict[str, str]:
    hashes = {}
    for name in names:
        path = root / name
        if not path.is_file():
            raise KestrelPackError(f"missing file: {name}")
        hashes[name] = hash_file(path)
    return hashes


def _content_names(root: Path) -> list[str]:
    names = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel in {MANIFEST_NAME, RECEIPT_NAME} or Path(rel).name.startswith("."):
            continue
        if rel.endswith(".tmp") or rel.endswith(".partial"):
            continue
        names.append(rel)
    return names


def write_receipt(root: Path, hashes: dict[str, str]) -> None:
    files = {}
    identities = {}
    for name, sha in hashes.items():
        ident = file_identity(root / name)
        identities[name] = ident
        files[name] = dict(ident, sha256=sha)
    payload = encode(dict(schema=1, root=str(root.resolve()), files=files))
    (root / RECEIPT_NAME).write_bytes(payload)


def _receipt_hashes(root: Path, names: list[str]) -> dict[str, str] | None:
    path = root / RECEIPT_NAME
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
    except (OSError, ValueError, json.JSONDecodeError, KestrelPackError):
        return None
    if not isinstance(obj, dict) or obj.get("schema") != 1:
        return None
    files = obj.get("files")
    if not isinstance(files, dict) or set(files) != set(names):
        return None
    identities = {name: file_identity(root / name) for name in names}
    if timestamps_are_coarse(identities):
        return None
    hashes = {}
    for name in names:
        row = files.get(name)
        if not isinstance(row, dict):
            return None
        ident = identities[name]
        if any(row.get(key) != ident[key] for key in ident):
            return None
        sha = row.get("sha256")
        if not isinstance(sha, str) or len(sha) != 64:
            return None
        hashes[name] = sha
    return hashes


def read_manifest(root: Path) -> dict:
    path = Path(root) / MANIFEST_NAME
    if not path.is_file():
        raise KestrelPackError("missing kestrel.manifest")
    try:
        obj = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
    except json.JSONDecodeError as exc:
        raise KestrelPackError(f"kestrel.manifest: {exc}") from exc
    if not isinstance(obj, dict):
        raise KestrelPackError("kestrel.manifest is not an object")
    return obj


def pack_identity(root: Path) -> str:
    manifest = read_manifest(root)
    content = manifest.get("content_id")
    if not isinstance(content, str) or len(content) != 64:
        raise KestrelPackError("kestrel.manifest missing content_id")
    return content


def verify_kestrel_pack(pack_dir: str | Path, *, source_dir: str | Path | None = None,
                        assistant_dir: str | Path | None = None,
                        unpinned: bool = False, pin_official: bool = True,
                        check_pin: bool = True) -> dict:
    """Verify format version, required files, and content hashes. Fail closed."""
    root = Path(pack_dir)
    refuse_basalt(root)
    if not root.is_dir():
        raise KestrelPackError("model directory missing")
    if not (root / MANIFEST_NAME).is_file():
        raise KestrelPackError("incomplete .kestrel pack: missing kestrel.manifest")
    cache_key = str(root.resolve())
    identities = {}
    try:
        names_for_ident = [MANIFEST_NAME] + _content_names(root)
        identities = {name: file_identity(root / name) for name in names_for_ident if (root / name).is_file()}
    except KestrelPackError:
        identities = {}
    cached = _PROCESS_VERIFIED.get(cache_key)
    if (cached and identities and cached.get("identities") == identities
            and not timestamps_are_coarse(identities)):
        manifest = cached["manifest"]
    else:
        manifest = read_manifest(root)
        if manifest.get("format") != FORMAT_NAME:
            raise KestrelPackError("wrong .kestrel format")
        version = manifest.get("format_version")
        if version not in (LEGACY_FORMAT_VERSION, FORMAT_VERSION):
            raise KestrelPackError(f"wrong .kestrel format version: {version}")
        if manifest.get("rewrite") != "none" or manifest.get("precision") != "official":
            raise KestrelPackError(".kestrel pack must keep official precision")
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise KestrelPackError("kestrel.manifest missing content hashes")
        dense_name = DENSE_IMAGE if manifest.get("family") != "muse-nvfp4" else MUSE_DENSE_IMAGE
        required = list(PLAN_FILES) + [dense_name]
        if manifest.get("family") != "muse-nvfp4":
            required.append(EXPERT_IMAGE)
        if manifest.get("assistant"):
            required.append(ASSISTANT_IMAGE)
        if version == FORMAT_VERSION:
            required.extend(name + ".idx" for name in list(required) if name.endswith(".bin"))
        for name in required:
            if name not in files:
                raise KestrelPackError(f"incomplete .kestrel pack: missing {name}")
        live_names = _content_names(root)
        if version == FORMAT_VERSION:
            for name in live_names:
                if name.endswith(".safetensors") or Path(name).name in WEIGHT_INDEX_NAMES:
                    raise KestrelPackError(
                        "converted-only .kestrel pack must not contain original weight files")
            load_packed_tensors(root)
        if set(live_names) != set(files):
            missing = sorted(set(files) - set(live_names))
            extra = sorted(set(live_names) - set(files))
            if missing:
                raise KestrelPackError(f"missing file: {missing[0]}")
            raise KestrelPackError(f"unexpected file in .kestrel pack: {extra[0]}")
        reused = _receipt_hashes(root, live_names)
        actual = reused if reused is not None else _hash_tree(root, live_names)
        for name, sha in files.items():
            if actual.get(name) != sha:
                raise KestrelPackError(f"hash mismatch: {name}")
        sampling = manifest.get("sampling")
        if not isinstance(sampling, dict) or "present" not in sampling:
            raise KestrelPackError("kestrel.manifest missing sampling section")
        live_sampling = build_sampling_section(root)
        if bool(sampling.get("present")) != bool(live_sampling.get("present")):
            raise KestrelPackError("sampling section does not match generation_config.json")
        if sampling.get("present"):
            source = sampling.get("source")
            sha = sampling.get("sha256")
            if source != "generation_config.json" or not isinstance(sha, str):
                raise KestrelPackError("sampling source is not generation_config.json")
            if files.get("generation_config.json") != sha:
                raise KestrelPackError("hash mismatch: generation_config.json")
            if not (root / "generation_config.json").is_file():
                raise KestrelPackError("missing file: generation_config.json")
            if hash_file(root / "generation_config.json") != sha and reused is None:
                raise KestrelPackError("hash mismatch: generation_config.json")
            if sampling.get("defaults") != live_sampling.get("defaults"):
                raise KestrelPackError("sampling defaults do not match generation_config.json")
            _validate_packed_sampling(sampling.get("defaults") or {})
        content_id = digest(encode({"files": files, "source": manifest.get("source"),
                                    "sampling": sampling, "family": manifest.get("family")}))
        if manifest.get("content_id") != content_id:
            raise KestrelPackError("hash mismatch: content_id")
        if reused is None:
            try:
                write_receipt(root, actual)
            except OSError:
                # Hashes already matched. A read-only pack can still load.
                pass
        _PROCESS_VERIFIED[cache_key] = dict(manifest=manifest, identities={
            name: file_identity(root / name) for name in [MANIFEST_NAME] + live_names
        })
    if source_dir is not None:
        _check_source_unchanged(Path(source_dir), manifest, assistant_dir)
    packed_assistant = root / ASSISTANT_DIR
    if manifest.get("assistant") and not packed_assistant.is_dir():
        raise KestrelPackError("packed assistant directory is missing")
    marked_unpinned = manifest.get("unpinned") is True
    if check_pin and marked_unpinned and not unpinned:
        raise KestrelPackError("unpinned plan cannot be used by a pinned launch")
    if check_pin and unpinned and not marked_unpinned:
        raise KestrelPackError("pinned plan cannot be used by an unpinned launch")
    return manifest


def _source_hashes(root: Path, family: str) -> dict[str, str]:
    return {name: hash_file(root / name) for name in source_file_names(root, family)
            if (root / name).is_file()}


def _check_source_unchanged(source: Path, manifest: dict,
                            assistant_dir: str | Path | None) -> None:
    if not source.is_dir():
        return
    recorded = (manifest.get("source") or {}).get("files")
    if not isinstance(recorded, dict):
        raise KestrelPackError("kestrel.manifest missing source identity")
    family = manifest.get("family")
    try:
        live_family = family_of_source(source)
    except KestrelPackError:
        live_family = None
    if live_family is not None and live_family != family:
        raise KestrelPackError("source family does not match the .kestrel pack")
    for name, sha in recorded.items():
        path = source / name
        if not path.is_file():
            raise KestrelPackError(f"source changed: missing {name}")
        if hash_file(path) != sha:
            raise KestrelPackError(f"source changed: {name}")
    if manifest.get("assistant"):
        assistant = Path(assistant_dir) if assistant_dir else None
        recorded_assistant = (manifest.get("source") or {}).get("assistant_files") or {}
        if assistant is not None and assistant.is_dir():
            live_assistant = {name: hash_file(assistant / name)
                              for name in assistant_file_names(assistant)}
            for name, sha in recorded_assistant.items():
                if live_assistant.get(name) != sha:
                    raise KestrelPackError(f"source changed: assistant {name}")


def _publish_dir(staging: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise KestrelPackError("refusing to overwrite an existing .kestrel pack")
    os.replace(staging, dest)


def convert_to_kestrel(source_dir: str | Path, dest_dir: str | Path, *,
                       cache_dir: str | Path | None = None,
                       assistant_dir: str | Path | None = None,
                       pin_official: bool = True, unpinned: bool = False,
                       inspect: str | Path | None = None,
                       require_inventory: bool | None = None) -> Path:
    """Write a complete .kestrel pack. Publish only when finished."""
    from text.plan import PlanError, ensure_startup_plan

    source = Path(source_dir)
    dest = Path(dest_dir)
    refuse_basalt(source)
    refuse_basalt(dest)
    if dest.suffix == ".basalt" or dest.name.endswith(".basalt"):
        raise KestrelPackError("refusing .basalt pack")
    if not is_kestrel_name(dest) and dest.suffix != ".kestrel":
        if not str(dest).endswith(".kestrel"):
            raise KestrelPackError("conversion destination must end with .kestrel")
    if dest.is_dir() and (dest / MANIFEST_NAME).is_file():
        manifest = verify_kestrel_pack(dest, source_dir=source, assistant_dir=assistant_dir,
                                       unpinned=unpinned, pin_official=pin_official and not unpinned)
        if bool(manifest.get("unpinned")) != bool(unpinned):
            raise KestrelPackError("existing .kestrel pack pin mode does not match this conversion")
        if pin_official and manifest.get("unpinned"):
            raise KestrelPackError("unpinned plan cannot be used by a pinned launch")
        if assistant_dir and not manifest.get("assistant"):
            raise KestrelPackError("existing .kestrel pack does not contain the requested assistant")
        if assistant_dir and manifest.get("assistant"):
            recorded = (manifest.get("source") or {}).get("assistant_files") or {}
            assistant = Path(assistant_dir)
            for name, sha in recorded.items():
                if not (assistant / name).is_file() or hash_file(assistant / name) != sha:
                    raise KestrelPackError(f"source changed: assistant {name}")
        return dest
    if dest.exists() and not dest.is_dir():
        raise KestrelPackError("conversion destination is not a directory")
    if dest.is_dir() and any(dest.iterdir()) and not (dest / MANIFEST_NAME).is_file():
        raise KestrelPackError("partial .kestrel output refused")

    family = family_of_source(source)
    assistant = Path(assistant_dir) if assistant_dir else None
    if assistant is not None:
        refuse_basalt(assistant)
        if family != "muse-nvfp4":
            raise KestrelPackError("--assistant is only valid with an official Muse directory")
    source_names = source_file_names(source, family)
    source_hashes = {name: hash_file(source / name) for name in source_names}
    assistant_hashes = {}
    if assistant is not None:
        assistant_hashes = {name: hash_file(assistant / name)
                            for name in assistant_file_names(assistant)}

    staging = dest.with_name(dest.name + PARTIAL_SUFFIX)
    expected_id = digest(encode({"source": source_hashes, "assistant": assistant_hashes}))
    metadata_names = pack_metadata_names(source, family)
    assistant_meta = assistant_metadata_names(assistant) if assistant is not None else []
    resume = False
    if staging.is_dir():
        marker = staging / ".source-id"
        copied = staging / ".copy-complete"
        realized = staging / ".realize-complete"
        if (marker.is_file() and copied.is_file() and realized.is_file()
                and marker.read_text(encoding="utf-8").strip() == expected_id):
            missing = [name for name in metadata_names if not (staging / name).is_file()]
            if assistant is not None:
                missing.extend(
                    f"{ASSISTANT_DIR}/{name}" for name in assistant_meta
                    if not (staging / ASSISTANT_DIR / name).is_file())
            dense_name = MUSE_DENSE_IMAGE if family == "muse-nvfp4" else DENSE_IMAGE
            if not (staging / dense_name).is_file() or not (staging / (dense_name + ".idx")).is_file():
                missing.append(dense_name)
            if family != "muse-nvfp4" and (
                    not (staging / EXPERT_IMAGE).is_file()
                    or not (staging / (EXPERT_IMAGE + ".idx")).is_file()):
                missing.append(EXPERT_IMAGE)
            if assistant is not None and (
                    not (staging / ASSISTANT_IMAGE).is_file()
                    or not (staging / (ASSISTANT_IMAGE + ".idx")).is_file()):
                missing.append(ASSISTANT_IMAGE)
            resume = not missing
        elif marker.is_file() and marker.read_text(encoding="utf-8").strip() != expected_id:
            raise KestrelPackError("partial .kestrel output refused")
        else:
            resume = False
    if dest.is_dir() and not any(dest.iterdir()):
        dest.rmdir()

    if not resume:
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        (staging / ".source-id").write_text(expected_id, encoding="utf-8")
        for name in metadata_names:
            _copy_file(source / name, staging / name)
        if assistant is not None:
            for name in assistant_meta:
                _copy_file(assistant / name, staging / ASSISTANT_DIR / name)
        (staging / ".copy-complete").write_text("1\n", encoding="utf-8")

    try:
        plan_dir = ensure_startup_plan(
            source, staging,
            pin_official=pin_official, inspect=inspect,
            assistant_dir=str(assistant) if assistant else None,
            unpinned=unpinned,
            require_inventory=pin_official if require_inventory is None else require_inventory,
        )
    except PlanError as exc:
        raise KestrelPackError(str(exc)) from exc
    for name in PLAN_FILES + (RECEIPT_NAME,):
        src = Path(plan_dir) / name
        if src.is_file() and not (staging / name).is_file():
            _copy_file(src, staging / name)
        elif (source / name).is_file() and not (staging / name).is_file():
            _copy_file(source / name, staging / name)
    missing_plan = [name for name in PLAN_FILES if not (staging / name).is_file()]
    if missing_plan:
        raise KestrelPackError(f"incomplete .kestrel pack: missing {missing_plan[0]}")

    materialize_generation_config(staging)
    sampling = build_sampling_section(staging)
    content_seed = digest(encode(source_hashes))
    if not resume or not (staging / ".realize-complete").is_file():
        _realize_weight_images(source, staging, family, content_seed, assistant)
        (staging / ".realize-complete").write_text("1\n", encoding="utf-8")
    (staging / ".source-id").unlink(missing_ok=True)
    (staging / ".copy-complete").unlink(missing_ok=True)
    (staging / ".realize-complete").unlink(missing_ok=True)

    files = _hash_tree(staging, _content_names(staging))
    source_block = {
        "family": family,
        "files": source_hashes,
        "unpinned": bool(unpinned),
    }
    if assistant_hashes:
        source_block["assistant_files"] = assistant_hashes
    manifest = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "family": family,
        "precision": "official",
        "rewrite": "none",
        "unpinned": bool(unpinned),
        "assistant": bool(assistant_hashes),
        "source": source_block,
        "sampling": sampling,
        "files": files,
    }
    manifest["content_id"] = digest(encode({
        "files": files, "source": source_block, "sampling": sampling, "family": family,
    }))
    (staging / MANIFEST_NAME).write_bytes(encode(manifest))
    write_receipt(staging, files)
    verify_kestrel_pack(staging, unpinned=unpinned, pin_official=pin_official and not unpinned)
    _publish_dir(staging, dest)
    write_receipt(dest, files)
    _PROCESS_VERIFIED.pop(str(staging.resolve()), None)
    return dest


def prepare_kestrel_load(model_dir: str | Path | None, cache_dir: str | Path | None,
                         *, source_dir: str | Path | None = None,
                         assistant_dir: str | Path | None = None,
                         unpinned: bool = False, pin_official: bool = True) -> tuple[Path, dict]:
    """Resolve a standalone .kestrel load and verify it before GPU."""
    pack = None
    source = Path(source_dir) if source_dir else None
    if model_dir and is_kestrel_dir(model_dir):
        pack = Path(model_dir)
    elif cache_dir and is_kestrel_dir(cache_dir) and (Path(cache_dir) / MANIFEST_NAME).is_file():
        pack = Path(cache_dir)
        if model_dir and not is_kestrel_dir(model_dir):
            source = Path(model_dir)
    if pack is None:
        raise KestrelPackError("not a .kestrel pack")
    assistant = assistant_dir
    manifest = verify_kestrel_pack(pack, source_dir=source, assistant_dir=assistant,
                                   unpinned=unpinned, pin_official=pin_official)
    packed_assistant = pack / ASSISTANT_DIR
    if manifest.get("assistant") and packed_assistant.is_dir() and not assistant:
        os.environ["KESTREL_ASSISTANT"] = str(packed_assistant.resolve())
    return pack, manifest


def maybe_convert_on_first_load(source_dir: str | Path, cache_dir: str | Path | None, *,
                                assistant_dir: str | Path | None = None,
                                pin_official: bool = True, unpinned: bool = False,
                                inspect: str | Path | None = None,
                                convert: bool = False) -> Path | None:
    """Convert when the cache path is a .kestrel pack or conversion was requested."""
    if cache_dir is None:
        return None
    cache = Path(cache_dir)
    if not (convert or is_kestrel_name(cache)):
        return None
    if is_kestrel_dir(source_dir):
        return Path(source_dir)
    return convert_to_kestrel(
        source_dir, cache, assistant_dir=assistant_dir,
        pin_official=pin_official, unpinned=unpinned, inspect=inspect,
    )
