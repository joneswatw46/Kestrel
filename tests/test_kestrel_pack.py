#!/usr/bin/env python3
"""CPU checks for standalone .kestrel packs. No GPU or official weights."""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

import first_load_fixture as nano_fixture  # noqa: E402
from muse_assistant_fixture import DFLASH_TARGET_LAYERS, write_assistant_fixture  # noqa: E402
from nano_exl3 import _exl3_matrix, _safetensors, _write_hf_exl3_dir  # noqa: E402
from test_muse_nvfp4 import write_muse_fixture  # noqa: E402
from text.engine import load_startup_sampling  # noqa: E402
from text.kestrel_pack import (  # noqa: E402
    KestrelPackError, convert_to_kestrel, load_packed_tensors, read_packed_tensor,
    verify_kestrel_pack,
)
from text.plan import PlanError, verify_startup_plan  # noqa: E402
from text.server import parse_sampling as server_parse_sampling  # noqa: E402
from text.tekken import Tekken  # noqa: E402
from text.template import encode_chat  # noqa: E402
from test_text_service import write_tekken  # noqa: E402

INSPECT = Path(sys.argv[1]).resolve()
LAUNCH = Path(sys.argv[2]).resolve()
WEIGHTS = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None


def run_launch(args, extra_env=None):
    env = os.environ.copy()
    env["KESTREL_INSPECT"] = str(INSPECT)
    env.pop("KESTREL_UNPINNED_WEIGHTS", None)
    env.pop("KESTREL_PYTHON", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run([LAUNCH, *args], text=True, capture_output=True, env=env)


def expect_fail(result, needle, label):
    text = result.stderr + result.stdout
    if result.returncode == 0 or needle not in text:
        raise SystemExit(f"{label}: {result}")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_standalone_serve(pack: Path) -> None:
    """Acceptance: serve from the pack alone after the source directory is gone."""
    port = free_port()
    env = os.environ.copy()
    env["KESTREL_INSPECT"] = str(INSPECT)
    env["KESTREL_TEXT_SERVICE"] = str(ROOT / "text" / "server.py")
    proc = subprocess.Popen(
        [LAUNCH, "--model-dir", str(pack), "--mock-engine", "--host", "127.0.0.1",
         "--port", str(port), "--script", "hello"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        deadline = time.time() + 8
        last = None
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.3) as resp:
                    if resp.status == 200:
                        break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = exc
                time.sleep(0.05)
        else:
            proc.kill()
            out, err = proc.communicate(timeout=2)
            raise SystemExit(f"standalone .kestrel serve failed: {last}\n{out}\n{err}")
        body = json.dumps({
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 4,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode())
        if "choices" not in payload:
            raise SystemExit(f"standalone serve must complete a chat turn: {payload}")
    finally:
        proc.terminate()
        try:
            proc.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=2)


WEIGHT_IMAGES = (
    "native-dense.bin",
    "native-experts.bin",
    "muse-native-dense.bin",
    "native-assistant.bin",
)


def _original_weight_names(names) -> list[str]:
    return sorted(
        name for name in names
        if name.endswith(".safetensors") or name.endswith(".safetensors.index.json")
    )


def assert_no_original_weights(pack: Path) -> None:
    """Requirement 1: manifest and file listing contain no original-format weights."""
    manifest = json.loads((pack / "kestrel.manifest").read_text())
    listed = list(manifest.get("files") or {})
    live = [path.relative_to(pack).as_posix() for path in pack.rglob("*") if path.is_file()]
    leftovers = _original_weight_names(listed) + _original_weight_names(live)
    if leftovers:
        raise SystemExit(f"converted pack still has original-format weights: {leftovers}")


def assert_weight_budget(pack: Path) -> None:
    """Requirement 2: packed weight bytes stay within 1.1x of the tensor payloads."""
    packed = load_packed_tensors(pack)
    if not packed:
        raise SystemExit("converted-only pack has no tensors")
    tensor_bytes = 0
    seen_ranges: dict[str, list[tuple[int, int, str]]] = {}
    for name, record in packed.items():
        tensor_bytes += record["bytes"]
        start, end = record["offset"], record["offset"] + record["bytes"]
        for other_start, other_end, other_name in seen_ranges.setdefault(record["image"], []):
            if start < other_end and other_start < end:
                raise SystemExit(f"duplicate tensor data: {name} overlaps {other_name}")
        seen_ranges[record["image"]].append((start, end, name))
    weight_bytes = sum((pack / name).stat().st_size for name in WEIGHT_IMAGES if (pack / name).is_file())
    if tensor_bytes <= 0:
        raise SystemExit("converted tensors have no bytes")
    if weight_bytes > tensor_bytes * 1.1:
        raise SystemExit(
            f"pack weight bytes {weight_bytes} exceed 1.1x converted tensor bytes {tensor_bytes}")
    if weight_bytes != tensor_bytes:
        raise SystemExit(
            f"packed images must store each tensor once: images {weight_bytes} tensors {tensor_bytes}")


def assert_loads_without_source(pack: Path, source: Path, *extra_args: str) -> None:
    """Requirement 3: load succeeds after the original model directory is gone."""
    if source.exists():
        raise SystemExit(f"original model dir must be absent before load: {source}")
    loaded = run_launch(["--model-dir", str(pack), "--mock-engine", "--check", *extra_args])
    if loaded.returncode != 0:
        raise SystemExit(f"pack load failed with original model dir absent: {loaded}")


def assert_converted_only(pack: Path, source_tensors: dict[str, bytes] | None = None,
                         *, unpinned: bool = False) -> None:
    assert_no_original_weights(pack)
    manifest = verify_kestrel_pack(pack, pin_official=False, unpinned=unpinned)
    if manifest.get("format_version") != 2:
        raise SystemExit(f"new packs must be format version 2: {manifest.get('format_version')}")
    packed = load_packed_tensors(pack)
    if not packed:
        raise SystemExit("converted-only pack has no tensors")
    assert_weight_budget(pack)
    if source_tensors is not None:
        missing = sorted(set(source_tensors) - set(packed))
        extra = sorted(set(packed) - set(source_tensors))
        if missing:
            raise SystemExit(f"packed tensors missing {missing[0]}")
        if extra:
            raise SystemExit(f"packed tensors include unexpected {extra[0]}")
        for name, payload in source_tensors.items():
            got = read_packed_tensor(pack, packed[name])
            if got != payload:
                raise SystemExit(f"packed tensor bytes differ: {name}")
    if WEIGHTS is not None:
        name = next(iter(packed))
        checked = subprocess.run([WEIGHTS, str(pack), name], text=True, capture_output=True)
        if checked.returncode != 0:
            raise SystemExit(f"C++ packed loader failed: {checked}")


def _write_uniform_exl3_fixture(root: Path) -> None:
    (root / "config.json").write_text(json.dumps({
        "model_type": "nemochonk",
        "text_config": {"hidden_size": 3072, "hybrid_layer_pattern": "M-"},
        "vision_config": {"hidden_size": 2048},
    }))
    (root / "quantization_config.json").write_text(json.dumps({
        "quant_method": "exl3", "bits": 3.12, "codebook": "mul1", "head_bits": 4,
    }))
    tensors = {}
    _exl3_matrix(tensors, "lm_head", 256, 3072)
    _exl3_matrix(tensors, "model.language_model.layers.0.ffn.experts.0.w1", 256, 256)
    _exl3_matrix(tensors, "model.language_model.layers.0.ffn.experts.0.w2", 256, 256)
    shard = "model-00001-of-00001.safetensors"
    _safetensors(root / shard, tensors)
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: shard for name in tensors},
    }))
    (root / "tekken.json").write_text("{}")


def _write_mixed_exl3_fixture(root: Path) -> None:
    _write_hf_exl3_dir(root)
    shard = root / "model-00001-of-00001.safetensors"
    raw = shard.read_bytes()
    import struct
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + header_len])
    base = 8 + header_len
    tensors = {}
    for name, entry in header.items():
        if name == "__metadata__" or not isinstance(entry, dict):
            continue
        start, end = entry["data_offsets"]
        tensors[name] = (entry["dtype"], entry["shape"], raw[base + start:base + end])
    # Mixed-rate v8: one expert uses a different supported trellis width.
    name = "model.language_model.layers.2.ffn.experts.1.w1.trellis"
    dtype, shape, _payload = tensors[name]
    mixed_shape = [shape[0], shape[1], 32]
    tensors[name] = (dtype, mixed_shape, b"\0" * (shape[0] * shape[1] * 32 * 2))
    _safetensors(shard, tensors)
    (root / "quantization_config.json").write_text(json.dumps({
        "quant_method": "exl3", "bits": 3.12, "codebook": "mul1", "head_bits": 4,
    }))


def source_tensor_bytes(root: Path, shards: list[str]) -> dict[str, bytes]:
    import struct
    found = {}
    for shard in shards:
        path = root / shard
        raw = path.read_bytes()
        header_len = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:8 + header_len])
        base = 8 + header_len
        for name, entry in header.items():
            if name == "__metadata__" or not isinstance(entry, dict):
                continue
            start, end = entry["data_offsets"]
            found[name] = raw[base + start:base + end]
    return found


def convert(source, dest, **kwargs):
    os.environ["KESTREL_INSPECT"] = str(INSPECT)
    kwargs.setdefault("pin_official", False)
    return convert_to_kestrel(source, dest, **kwargs)


def main() -> None:
    os.environ["KESTREL_INSPECT"] = str(INSPECT)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)

        nano = base / "nano"
        nano_fixture.write(nano)
        write_tekken(nano / "tekken.json")
        (nano / "chat_template.json").write_text(json.dumps({"name": "tekken-v15"}))
        (nano / "processor_config.json").write_text(json.dumps({"image": True}))
        (nano / "generation_config.json").write_text(json.dumps({
            "temperature": 0.7, "top_p": 0.9, "top_k": 40, "min_p": 0.02,
            "repetition_penalty": 1.05, "eos_token_id": 2, "bos_token_id": 1,
            "pad_token_id": 0, "max_new_tokens": 128,
        }))
        nano_pack = base / "nano.kestrel"
        nano_bytes = source_tensor_bytes(nano, list(nano_fixture.SHARDS))
        convert(nano, nano_pack)
        manifest = verify_kestrel_pack(nano_pack)
        if manifest["family"] != "nano-mxfp4" or manifest["format_version"] != 2:
            raise SystemExit(f"nano pack identity: {manifest}")
        assert_converted_only(nano_pack, nano_bytes)
        if not (nano_pack / "native-dense.bin").is_file() or not (nano_pack / "native-experts.bin").is_file():
            raise SystemExit("nano pack must contain realized dense and expert images")
        if manifest["sampling"]["present"] is not True:
            raise SystemExit("nano pack must record generation_config sampling")
        if manifest["sampling"]["defaults"]["temperature"] != 0.7:
            raise SystemExit(f"packed sampling defaults: {manifest['sampling']}")
        convert(nano, nano_pack)  # idempotent

        shutil.rmtree(nano)
        if nano.exists():
            raise SystemExit("acceptance gate requires the original directory to be gone")
        assert_loads_without_source(nano_pack, nano)
        verify_startup_plan(nano_pack, pin_official=False)
        for required in ("tekken.json", "chat_template.json", "params.json",
                         "processor_config.json", "generation_config.json",
                         "model.lock", "model.kir", "execution.kplan"):
            if not (nano_pack / required).is_file():
                raise SystemExit(f"standalone pack missing {required}")
        tok = Tekken(nano_pack / "tekken.json")
        ids = encode_chat(tok, [{"role": "user", "content": "Hi"}])
        if not ids:
            raise SystemExit("packed tokenizer and chat template must encode a turn")
        sampling = load_startup_sampling(nano_pack, "nano")
        if sampling.get("temperature") != 0.7 or sampling.get("top_p") != 0.9:
            raise SystemExit(f"serve defaults must come from the pack: {sampling}")
        overridden = server_parse_sampling({"temperature": 0.2}, defaults=sampling)
        if overridden["temperature"] != 0.2 or overridden["top_p"] != 0.9:
            raise SystemExit(f"request override must win: {overridden}")
        run_standalone_serve(nano_pack)

        cache_only = run_launch(["--cache", str(nano_pack), "--mock-engine", "--check"])
        if cache_only.returncode != 0:
            raise SystemExit(f"--cache .kestrel with no source dir must load: {cache_only}")

        tampered = base / "tampered.kestrel"
        shutil.copytree(nano_pack, tampered)
        dense = tampered / "native-dense.bin"
        dense.write_bytes(dense.read_bytes() + b"x")
        bad = run_launch(["--model-dir", str(tampered), "--mock-engine", "--check"])
        expect_fail(bad, "hash mismatch", "tampered realized image must refuse")

        missing = base / "missing.kestrel"
        shutil.copytree(nano_pack, missing)
        (missing / "tekken.json").unlink()
        gone = run_launch(["--model-dir", str(missing), "--mock-engine", "--check"])
        expect_fail(gone, "missing file", "missing packed file must refuse")

        versioned = base / "version.kestrel"
        shutil.copytree(nano_pack, versioned)
        obj = json.loads((versioned / "kestrel.manifest").read_text())
        obj["format_version"] = 99
        (versioned / "kestrel.manifest").write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")))
        wrong = run_launch(["--model-dir", str(versioned), "--mock-engine", "--check"])
        expect_fail(wrong, "wrong .kestrel format version", "wrong version must refuse")

        sampling_bad = base / "sampling.kestrel"
        shutil.copytree(nano_pack, sampling_bad)
        cfg = sampling_bad / "generation_config.json"
        cfg.write_text(cfg.read_text() + " ")
        sampling_fail = run_launch(["--model-dir", str(sampling_bad), "--mock-engine", "--check"])
        expect_fail(sampling_fail, "hash mismatch", "sampling file hash mismatch must refuse")

        defaults_bad = base / "defaults.kestrel"
        shutil.copytree(nano_pack, defaults_bad)
        man = json.loads((defaults_bad / "kestrel.manifest").read_text())
        man["sampling"]["defaults"]["temperature"] = 0.1
        (defaults_bad / "kestrel.manifest").write_bytes(
            json.dumps(man, sort_keys=True, separators=(",", ":")).encode())
        defaults_fail = run_launch(["--model-dir", str(defaults_bad), "--mock-engine", "--check"])
        expect_fail(defaults_fail, "sampling defaults do not match",
                    "edited manifest sampling must refuse")

        nano_assistant = run_launch(["--model-dir", str(nano_pack), "--assistant", str(base),
                                     "--mock-engine", "--check"])
        expect_fail(nano_assistant, "--assistant is only valid",
                    "Nano pack must refuse --assistant")

        nano2 = base / "nano2"
        nano_fixture.write(nano2)
        (nano2 / "generation_config.json").write_text(json.dumps({"temperature": 0.8}))
        pack2 = base / "nano2.kestrel"
        convert(nano2, pack2)
        (nano2 / "tekken.json").write_text('{"changed": true}')
        changed = run_launch(["--model-dir", str(nano2), "--cache", str(pack2),
                              "--mock-engine", "--check"])
        expect_fail(changed, "source changed", "changed source must not serve a stale pack")
        (nano2 / "generation_config.json").unlink()
        missing_source = run_launch(["--model-dir", str(nano2), "--cache", str(pack2),
                                     "--mock-engine", "--check"])
        expect_fail(missing_source, "source changed", "missing source file must refuse a stale pack")

        absent = base / "absent"
        nano_fixture.write(absent)
        absent_pack = base / "absent.kestrel"
        convert(absent, absent_pack)
        absent_manifest = verify_kestrel_pack(absent_pack)
        if absent_manifest["sampling"]["present"] is not False:
            raise SystemExit("missing generation_config.json must record sampling absent")
        if (absent_pack / "generation_config.json").is_file():
            raise SystemExit("absent sampling must not invent generation_config.json")
        absent_sampling = load_startup_sampling(absent_pack, "nano")
        if absent_sampling != {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}:
            raise SystemExit(f"absent sampling must keep family defaults: {absent_sampling}")

        sidecar = base / "sidecar"
        nano_fixture.write(sidecar)
        (sidecar / "kestrel-source.json").write_text(json.dumps({
            "upstream": ["official/nano"],
            "sampling": {
                "temperature": 0.55, "top_p": 0.85, "top_k": 20,
                "provenance": "official model card",
            },
        }))
        sidecar_pack = base / "sidecar.kestrel"
        convert(sidecar, sidecar_pack)
        sidecar_manifest = verify_kestrel_pack(sidecar_pack)
        if sidecar_manifest["sampling"]["defaults"].get("temperature") != 0.55:
            raise SystemExit(f"sidecar sampling must be packed: {sidecar_manifest['sampling']}")
        written = json.loads((sidecar_pack / "generation_config.json").read_text())
        if written.get("temperature") != 0.55 or "invented" in written:
            raise SystemExit(f"converter must write official sidecar sampling: {written}")
        if sidecar_manifest["sampling"]["provenance"]["file"] != "kestrel-source.json":
            raise SystemExit("sidecar provenance must be recorded")

        unpinned = base / "uncensored"
        nano_fixture.write(unpinned)
        write_tekken(unpinned / "tekken.json")
        unpinned_pack = base / "uncensored.kestrel"
        convert(unpinned, unpinned_pack, unpinned=True, pin_official=False,
                require_inventory=False)
        assert_converted_only(unpinned_pack, unpinned=True)
        shutil.rmtree(unpinned)
        assert_loads_without_source(unpinned_pack, unpinned, "--unpinned-weights",
                                    "--cache", str(unpinned_pack))
        serve_env = os.environ.copy()
        serve_env["KESTREL_INSPECT"] = str(INSPECT)
        serve_unpinned = subprocess.run(
            [sys.executable, "-B", str(ROOT / "text" / "server.py"),
             "--model-dir", str(unpinned_pack), "--unpinned-weights",
             "--cache", str(unpinned_pack), "--mock-engine", "--check"],
            text=True, capture_output=True, env=serve_env)
        if serve_unpinned.returncode != 0:
            raise SystemExit(f"unpinned .kestrel serve must accept --unpinned-weights: {serve_unpinned}")
        pinned_on_unpinned = run_launch(["--model-dir", str(unpinned_pack), "--mock-engine", "--check"])
        expect_fail(pinned_on_unpinned, "unpinned plan cannot be used by a pinned launch",
                    "unpinned pack must not load as official")
        renamed = base / "renamed-unpinned"
        shutil.copytree(unpinned_pack, renamed)
        renamed_load = run_launch(["--model-dir", str(renamed), "--unpinned-weights",
                                   "--mock-engine", "--check"])
        if renamed_load.returncode != 0:
            raise SystemExit(f"renamed unpinned pack must load without --cache: {renamed_load}")

        exl3 = base / "exl3"
        exl3.mkdir()
        _write_uniform_exl3_fixture(exl3)
        (exl3 / "generation_config.json").write_text(json.dumps({"temperature": 0.6, "top_p": 0.95}))
        exl3_bytes = source_tensor_bytes(exl3, ["model-00001-of-00001.safetensors"])
        exl3_pack = base / "exl3.kestrel"
        convert(exl3, exl3_pack)
        assert_converted_only(exl3_pack, exl3_bytes)
        shutil.rmtree(exl3)
        assert_loads_without_source(exl3_pack, exl3)

        hf_exl3 = base / "hf-exl3"
        hf_exl3.mkdir()
        _write_hf_exl3_dir(hf_exl3)
        (hf_exl3 / "generation_config.json").write_text(json.dumps({"temperature": 0.6, "top_p": 0.95}))
        hf_pack = base / "hf-exl3.kestrel"
        hf_bytes = source_tensor_bytes(hf_exl3, ["model-00001-of-00001.safetensors"])
        convert(hf_exl3, hf_pack)
        assert_converted_only(hf_pack, hf_bytes)
        hf_manifest = verify_kestrel_pack(hf_pack, pin_official=False)
        if hf_manifest.get("family") != "nano-exl3":
            raise SystemExit(f"HF EXL3 pack family: {hf_manifest.get('family')}")
        dense_idx = (hf_pack / "native-dense.bin.idx").read_text()
        expert_idx = (hf_pack / "native-experts.bin.idx").read_text() if (hf_pack / "native-experts.bin.idx").is_file() else ""
        if "mixer.k_proj.trellis" not in dense_idx or "mixer.v_proj.trellis" not in dense_idx:
            raise SystemExit("HF EXL3 pack must realize GDP K/V projections")
        if "ffn.experts.0.w1.trellis" not in expert_idx and "ffn.experts.0.w1.trellis" not in dense_idx:
            raise SystemExit("HF EXL3 pack must realize expert tensors")
        if (hf_pack / "native-dense.bin").read_bytes().startswith(b"kestrel-realized-empty"):
            raise SystemExit("HF EXL3 pack must realize source tensors, not an empty placeholder")
        shutil.rmtree(hf_exl3)
        verify_kestrel_pack(hf_pack, pin_official=False)
        verify_startup_plan(hf_pack, pin_official=False)
        assert_loads_without_source(hf_pack, hf_exl3)
        hf_cache = run_launch(["--cache", str(hf_pack), "--mock-engine", "--check"])
        if hf_cache.returncode != 0:
            raise SystemExit(f"HF EXL3 --cache .kestrel with no source dir must load: {hf_cache}")

        mixed = base / "mixed-exl3"
        mixed.mkdir()
        _write_mixed_exl3_fixture(mixed)
        mixed_bytes = source_tensor_bytes(mixed, ["model-00001-of-00001.safetensors"])
        mixed_pack = base / "mixed-exl3.kestrel"
        convert(mixed, mixed_pack)
        assert_converted_only(mixed_pack, mixed_bytes)
        mixed_idx = (mixed_pack / "native-experts.bin.idx").read_text()
        if "ffn.experts.1.w1.trellis" not in mixed_idx or ",32" not in mixed_idx:
            raise SystemExit("mixed-rate EXL3 pack must keep the per-expert trellis shape")
        shutil.rmtree(mixed)
        assert_loads_without_source(mixed_pack, mixed)

        muse = base / "muse"
        write_muse_fixture(muse, layers=DFLASH_TARGET_LAYERS)
        assistant = base / "assistant"
        write_assistant_fixture(assistant, target_layers=DFLASH_TARGET_LAYERS)
        muse_pack = base / "muse.kestrel"
        muse_shards = sorted(path.name for path in muse.glob("model-*.safetensors"))
        muse_bytes = source_tensor_bytes(muse, muse_shards)
        muse_bytes.update(source_tensor_bytes(assistant, ["model.safetensors"]))
        convert(muse, muse_pack, assistant_dir=assistant)
        packed = verify_kestrel_pack(muse_pack)
        if not packed.get("assistant") or not (muse_pack / "assistant" / "config.json").is_file():
            raise SystemExit("Muse pack must include the assistant")
        if not (muse_pack / "native-assistant.bin").is_file():
            raise SystemExit("Muse pack must realize assistant tensors")
        if (muse_pack / "assistant" / "model.safetensors").is_file():
            raise SystemExit("Muse pack must not copy assistant safetensors")
        assert_converted_only(muse_pack, muse_bytes)
        shutil.rmtree(muse)
        shutil.rmtree(assistant)
        assert_loads_without_source(muse_pack, muse)

        legacy_src = base / "legacy-src"
        nano_fixture.write(legacy_src)
        write_tekken(legacy_src / "tekken.json")
        legacy = base / "legacy.kestrel"
        convert(legacy_src, legacy)
        for shard in nano_fixture.SHARDS:
            shutil.copy2(legacy_src / shard, legacy / shard)
        shutil.copy2(legacy_src / "consolidated.safetensors.index.json",
                     legacy / "consolidated.safetensors.index.json")
        from text.kestrel_pack import digest, encode, hash_file
        legacy_manifest = json.loads((legacy / "kestrel.manifest").read_text())
        legacy_manifest["format_version"] = 1
        files = {path.relative_to(legacy).as_posix(): hash_file(path)
                 for path in sorted(legacy.rglob("*"))
                 if path.is_file() and path.name not in {"kestrel.manifest", "hash.receipt"}
                 and not path.name.startswith(".")}
        legacy_manifest["files"] = files
        legacy_manifest["content_id"] = digest(encode({
            "files": files, "source": legacy_manifest.get("source"),
            "sampling": legacy_manifest.get("sampling"), "family": legacy_manifest.get("family"),
        }))
        (legacy / "kestrel.manifest").write_bytes(encode(legacy_manifest))
        (legacy / "hash.receipt").unlink()
        shutil.rmtree(legacy_src)
        legacy_ok = verify_kestrel_pack(legacy, pin_official=False)
        if legacy_ok.get("format_version") != 1:
            raise SystemExit("version 1 packs must still verify")
        if not (legacy / nano_fixture.SHARDS[0]).is_file():
            raise SystemExit("version 1 fixture must keep the original shards")
        legacy_load = run_launch(["--model-dir", str(legacy), "--mock-engine", "--check"])
        if legacy_load.returncode != 0:
            raise SystemExit(f"version 1 double-size pack must still load: {legacy_load}")

        basalt = base / "pack.basalt"
        basalt.mkdir()
        refused = run_launch(["--model-dir", str(basalt), "--mock-engine", "--check"])
        expect_fail(refused, "refusing .basalt pack", ".basalt must still be refused")
        nested = nano_pack / "model.basalt"
        nested.write_bytes(b"no")
        nested_run = run_launch(["--model-dir", str(nano_pack), "--mock-engine", "--check"])
        expect_fail(nested_run, "refusing .basalt pack", ".basalt inside a pack must refuse")
        nested.unlink()

        partial = base / "partial.kestrel"
        partial.mkdir()
        (partial / "model.lock").write_text("{}")
        try:
            convert(absent, partial)
        except (KestrelPackError, PlanError):
            pass
        else:
            raise SystemExit("partial .kestrel output must be refused")

        help_text = run_launch(["--help"])
        if help_text.returncode != 0 or "--convert-kestrel" not in help_text.stdout:
            raise SystemExit(f"help must list --convert-kestrel: {help_text}")

    print("PASS kestrel pack")


if __name__ == "__main__":
    main()
