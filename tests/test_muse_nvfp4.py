#!/usr/bin/env python3
"""CPU checks for official Muse NVFP4 detection, mixed formats, and reject gates."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import muse_nvfp4  # noqa: E402
from text.official import OfficialDirError, refuse_basalt, require_official_dir  # noqa: E402
from text.plan import (  # noqa: E402
    PLAN_FILES, PlanError, digest, encode, ensure_startup_plan, reset_process_verify_cache,
    verify_startup_plan,
)

LAUNCH = Path(sys.argv[1]).resolve()


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header = {}
    blobs = []
    offset = 0
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(payload)]}
        blobs.append(payload)
        offset += len(payload)
    raw = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def fixture_tensors() -> dict[str, tuple[str, list[int], bytes]]:
    h, ff, vocab, qd, kd = 256, 256, 128, 256, 128
    tensors: dict[str, tuple[str, list[int], bytes]] = {}

    def fp4(module: str, rows: int, k: int, nvfp4: bool) -> None:
        tensors[module + ".weight"] = ("U8", [rows, k // 2], bytes(rows * (k // 2)))
        tensors[module + ".weight_scale"] = ("F8_E4M3", [rows, k // 16], bytes(rows * (k // 16)))
        tensors[module + ".weight_scale_2"] = ("F32", [], struct.pack("<f", 1.0))
        if nvfp4:
            tensors[module + ".input_scale"] = ("F32", [], struct.pack("<f", 1.0))

    fp4("model.language_model.embed_tokens", vocab, h, False)
    fp4("lm_head", vocab, h, False)
    fp4("model.language_model.layers.0.mlp.gate_proj", ff, h, True)
    fp4("model.language_model.layers.0.mlp.up_proj", ff, h, True)
    fp4("model.language_model.layers.0.mlp.down_proj", h, ff, True)
    fp4("model.language_model.layers.0.self_attn.q_proj", qd, h, False)
    fp4("model.language_model.layers.0.self_attn.gate_proj", qd, h, False)
    fp4("model.language_model.layers.0.self_attn.k_proj", kd, h, False)
    fp4("model.language_model.layers.0.self_attn.v_proj", kd, h, False)
    fp4("model.language_model.layers.0.self_attn.o_proj", h, qd, False)
    fp4("model.vision_tower.layers.0.mlp.fc1", 128, 128, False)
    for name, rows, k in (
        ("model.vision_tower.layers.0.mlp.fc2", 128, 128),
        ("model.vision_tower.layers.0.attn.q_proj", 128, 128),
        ("model.vision_tower.layers.0.attn.k_proj", 128, 128),
        ("model.vision_tower.layers.0.attn.v_proj", 128, 128),
        ("model.vision_tower.layers.0.attn.proj", 128, 128),
    ):
        tensors[name + ".weight"] = ("F8_E4M3", [rows, k], bytes(rows * k))
        tensors[name + ".weight_scale_inv"] = ("U8", [rows, k // 32], bytes(rows * (k // 32)))
    tensors["model.language_model.norm.weight"] = ("BF16", [h], bytes(h * 2))
    tensors["model.language_model.layers.0.input_layernorm.weight"] = ("BF16", [h], bytes(h * 2))
    tensors["model.language_model.layers.0.post_attention_layernorm.weight"] = ("BF16", [h], bytes(h * 2))
    tensors["model.language_model.layers.0.pre_feedforward_layernorm.weight"] = ("BF16", [h], bytes(h * 2))
    tensors["model.language_model.layers.0.post_feedforward_layernorm.weight"] = ("BF16", [h], bytes(h * 2))
    tensors["model.vision_projection.weight"] = ("BF16", [h, h], bytes(h * h * 2))
    return tensors


def write_muse_fixture(root: Path, *, mutate=None, layers: int = 1) -> None:
    root.mkdir()
    if layers < 1:
        raise ValueError("Muse fixture needs at least one language layer")
    quantized = {
        "model.language_model.layers.0.mlp.gate_proj": {"quant_algo": "NVFP4", "group_size": 16},
        "model.language_model.layers.0.mlp.up_proj": {"quant_algo": "NVFP4", "group_size": 16},
        "model.language_model.layers.0.mlp.down_proj": {"quant_algo": "NVFP4", "group_size": 16},
        "model.language_model.layers.0.self_attn.q_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        "model.language_model.layers.0.self_attn.k_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        "model.language_model.layers.0.self_attn.v_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        "model.language_model.layers.0.self_attn.o_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        "model.language_model.layers.0.self_attn.gate_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        "model.language_model.embed_tokens": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        "lm_head": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        "model.vision_tower.layers.0.mlp.fc1": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
        "model.vision_tower.layers.0.mlp.fc2": {"quant_algo": "MXFP8", "group_size": 32},
        "model.vision_tower.layers.0.attn.q_proj": {"quant_algo": "MXFP8", "group_size": 32},
        "model.vision_tower.layers.0.attn.k_proj": {"quant_algo": "MXFP8", "group_size": 32},
        "model.vision_tower.layers.0.attn.v_proj": {"quant_algo": "MXFP8", "group_size": 32},
        "model.vision_tower.layers.0.attn.proj": {"quant_algo": "MXFP8", "group_size": 32},
    }
    payload = fixture_tensors()
    weight_map = {name: "model-00001-of-00005.safetensors" for name in payload}
    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "quantization_config": {"quant_algo": "MIXED_PRECISION", "quant_method": "modelopt"},
        "image_token_id": 1,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "num_hidden_layers": layers,
            "hidden_size": 256,
            "intermediate_size": 256,
            "vocab_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "sliding_window": 16,
            "layer_types": ["sliding_attention"] * layers,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 1.0,
            "output_multiplier": 1.0,
            "final_logit_softcapping": 1.0,
            "max_position_embeddings": 2048,
            "rope_parameters": {"rope_theta": 500000.0},
        },
    }
    hf_quant = {
        "producer": {"name": "modelopt", "version": "0.39.0"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "exclude_modules": [
                "model.vision_projection",
            ],
            "quantized_layers": quantized,
        },
    }
    spec = {
        "schema_version": "muse_glimmer_1_5_qat_spec_v1",
        "exported_weight_dtype": "ModelOpt MIXED_PRECISION (NVFP4 + W4A16_NVFP4 + MXFP8)",
    }
    files = {
        "config.json": config,
        "hf_quant_config.json": hf_quant,
        "qat_quantization_spec.json": spec,
        "model.safetensors.index.json": {"metadata": {"total_size": 1}, "weight_map": weight_map},
    }
    if mutate:
        mutate(files)
    for name, obj in files.items():
        (root / name).write_text(json.dumps(obj))
    write_safetensors(root / "model-00001-of-00005.safetensors", payload)
    for i in range(2, 6):
        write_safetensors(root / f"model-{i:05d}-of-00005.safetensors", {})
    (root / "tokenizer.json").write_text("{}")
    (root / "tokenizer_config.json").write_text("{}")


def run_launch(args):
    env = os.environ.copy()
    env.pop("KESTREL_PYTHON", None)
    return subprocess.run([LAUNCH, *args], text=True, capture_output=True, env=env)


def expect_fail(fn, needle: str, label: str) -> None:
    try:
        fn()
    except (PlanError, OfficialDirError, muse_nvfp4.MuseError) as exc:
        if needle not in str(exc):
            raise SystemExit(f"{label}: {exc}")
    else:
        raise SystemExit(f"{label}: unexpectedly succeeded")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        muse = base / "muse"
        write_muse_fixture(muse)
        require_official_dir(muse)
        dest = ensure_startup_plan(muse, pin_official=False)
        for name in PLAN_FILES:
            if not (dest / name).is_file():
                raise SystemExit(f"first load must write {name}")
        kir = json.loads((dest / "model.kir").read_text())
        formats = {row["format"] for row in kir["tensors"].values()}
        for needed in ("NVFP4", "W4A16_NVFP4", "MXFP8", "BF16"):
            if needed not in formats:
                raise SystemExit(f"KIR missing mixed format {needed}: {formats}")
        verify_startup_plan(muse, pin_official=False)
        if not (dest / "hash.receipt").is_file():
            raise SystemExit("Muse first load must write hash.receipt")
        import text.plan as plan_mod
        hash_calls: list[str] = []
        original_hash = plan_mod.hash_file

        def wrapped_hash(path):
            hash_calls.append(Path(path).name)
            return original_hash(path)

        hash_calls.clear()
        plan_mod.hash_file = wrapped_hash
        try:
            verify_startup_plan(muse, pin_official=False)
        finally:
            plan_mod.hash_file = original_hash
        if hash_calls:
            raise SystemExit(f"same process must skip a second Muse verify: {hash_calls}")
        reset_process_verify_cache()
        hash_calls.clear()
        plan_mod.hash_file = wrapped_hash
        try:
            verify_startup_plan(muse, pin_official=False)
        finally:
            plan_mod.hash_file = original_hash
        if hash_calls:
            raise SystemExit(f"later Muse verify must reuse hash.receipt: {hash_calls}")
        tok_cfg = muse / "tokenizer_config.json"
        original_cfg = tok_cfg.read_text()
        tok_cfg.write_text(original_cfg + "\n")
        hash_calls.clear()
        plan_mod.hash_file = wrapped_hash
        try:
            expect_fail(lambda: verify_startup_plan(muse, pin_official=False),
                        "hash mismatch", "changed Muse file must fail before GPU")
        finally:
            plan_mod.hash_file = original_hash
            tok_cfg.write_text(original_cfg)
        if "tokenizer_config.json" not in hash_calls:
            raise SystemExit(f"changed Muse identity must rehash: {hash_calls}")
        verify_startup_plan(muse, pin_official=False)
        launched = run_launch(["--model-dir", str(muse), "--mock-engine", "--check"])
        if launched.returncode != 0 or "intermediate plan verified" not in launched.stdout:
            raise SystemExit(f"launcher must accept Muse fixture after first load: {launched}")
        if "accepted official directory" in launched.stdout:
            raise SystemExit("Muse --check must not claim the Nano text service is ready")
        started = run_launch(["--model-dir", str(muse), "--mock-engine"])
        started_out = started.stderr + started.stdout
        if started.returncode == 0:
            raise SystemExit(f"Muse mock start with a broken tokenizer must refuse: {started}")
        if "tekken.json" in started_out or "[INST]" in started_out:
            raise SystemExit(f"Muse mock start must not use Nano Tekken: {started}")
        native = run_launch(["--model-dir", str(muse)])
        native_out = native.stderr + native.stdout
        if native.returncode == 0:
            raise SystemExit(f"fixture Muse start must not become a live service: {native}")
        if "tekken.json" in native_out or "Nano Tekken" in native_out:
            raise SystemExit(f"Muse start must not stay on Nano Tekken: {native}")
        live = kir["tensors"]["model.language_model.layers.0.mlp.gate_proj.weight"]
        if live["shape"] != [256, 128] or live["dtype"] != "U8" or live["size"] != 256 * 128:
            raise SystemExit(f"first load must record live safetensors identity: {live}")
        again = ensure_startup_plan(muse, pin_official=False)
        if again != dest:
            raise SystemExit("later load must reuse the first-load plan")

        unknown = base / "unknown"
        write_muse_fixture(unknown, mutate=lambda files: files["hf_quant_config.json"]["quantization"]
                           ["quantized_layers"].__setitem__(
                               "model.language_model.layers.0.mlp.gate_proj",
                               {"quant_algo": "EXL3", "group_size": 16}))
        expect_fail(lambda: ensure_startup_plan(unknown, pin_official=False),
                    "unknown format", "unknown format must fail")
        if any((unknown / name).is_file() for name in PLAN_FILES):
            raise SystemExit("unknown format must not write a passing plan")
        bad = run_launch(["--model-dir", str(unknown), "--mock-engine", "--check"])
        if bad.returncode == 0 or "unknown format" not in (bad.stderr + bad.stdout):
            raise SystemExit(f"launcher must reject unknown format: {bad}")

        mismatch = base / "mismatch"
        write_muse_fixture(mismatch, mutate=lambda files: files["hf_quant_config.json"]["quantization"]
                           ["quantized_layers"].__setitem__(
                               "model.language_model.layers.0.mlp.gate_proj",
                               {"quant_algo": "W4A16_NVFP4", "group_size": 16}))
        expect_fail(lambda: ensure_startup_plan(mismatch, pin_official=False),
                    "layout identity mismatch", "MLP W4A16 must fail layout match")

        group = base / "group"
        write_muse_fixture(group, mutate=lambda files: files["hf_quant_config.json"]["quantization"]
                           ["quantized_layers"].__setitem__(
                               "model.language_model.layers.0.self_attn.q_proj",
                               {"quant_algo": "W4A16_NVFP4", "group_size": 32}))
        expect_fail(lambda: ensure_startup_plan(group, pin_official=False),
                    "layout identity mismatch", "wrong NVFP4 group size must fail")

        broken = base / "broken-kir"
        write_muse_fixture(broken)
        broken_dest = ensure_startup_plan(broken, pin_official=False)
        kir_path = broken_dest / "model.kir"
        kir_obj = json.loads(kir_path.read_text())
        kir_obj["tensors"]["model.language_model.layers.0.mlp.gate_proj.weight"]["offset"] = 0
        kir_path.write_text(json.dumps(kir_obj))
        expect_fail(lambda: verify_startup_plan(broken, pin_official=False),
                    "hash mismatch: model.kir", "tampered KIR must fail before GPU")

        layout_dir = base / "broken-layout"
        write_muse_fixture(layout_dir)
        layout_dest = ensure_startup_plan(layout_dir, pin_official=False)
        kir_obj = json.loads((layout_dest / "model.kir").read_text())
        kir_obj["layout_id"] = "0" * 64
        kir_raw = encode(kir_obj)
        (layout_dest / "model.kir").write_bytes(kir_raw)
        lock_obj = json.loads((layout_dest / "model.lock").read_text())
        lock_obj["ir_sha256"] = digest(kir_raw)
        lock_raw = encode(lock_obj)
        (layout_dest / "model.lock").write_bytes(lock_raw)
        plan_obj = json.loads((layout_dest / "execution.kplan").read_text())
        plan_obj["lock_sha256"] = digest(lock_raw)
        plan_obj["layout_id"] = "0" * 64
        if isinstance(plan_obj.get("defaults"), dict):
            plan_obj["defaults"]["layout_id"] = "0" * 64
        (layout_dest / "execution.kplan").write_bytes(encode(plan_obj))
        expect_fail(lambda: verify_startup_plan(layout_dir, pin_official=False),
                    "layout identity mismatch", "tampered layout_id must fail before GPU")

        missing_scale = base / "missing-scale"
        write_muse_fixture(missing_scale)
        shard = missing_scale / "model-00001-of-00005.safetensors"
        raw = shard.read_bytes()
        header_n = struct.unpack_from("<Q", raw, 0)[0]
        header = json.loads(raw[8:8 + header_n])
        payload = raw[8 + header_n:]
        kept = {}
        blobs = []
        offset = 0
        drop = "model.language_model.layers.0.mlp.gate_proj.weight_scale"
        for name, rec in header.items():
            if name == drop:
                continue
            start, end = rec["data_offsets"]
            chunk = payload[start:end]
            kept[name] = (rec["dtype"], rec["shape"], chunk)
        write_safetensors(shard, kept)
        index = json.loads((missing_scale / "model.safetensors.index.json").read_text())
        index["weight_map"].pop(drop, None)
        (missing_scale / "model.safetensors.index.json").write_text(json.dumps(index))
        expect_fail(lambda: ensure_startup_plan(missing_scale, pin_official=False),
                    "layout identity mismatch", "missing NVFP4 scale must fail before GPU")

        packed = base / "packed"
        write_muse_fixture(packed)
        (packed / "model.basalt").write_bytes(b"pack")
        expect_fail(lambda: refuse_basalt(packed), ".basalt", "directory with .basalt must fail")
        packed_run = run_launch(["--model-dir", str(packed), "--mock-engine", "--check"])
        if packed_run.returncode == 0 or "refusing .basalt pack" not in packed_run.stderr:
            raise SystemExit(f"launcher must reject Muse directory with .basalt: {packed_run}")

        cached = base / "cached-muse"
        cache = base / "cached-plan"
        write_muse_fixture(cached)
        cache.mkdir()
        reset_process_verify_cache()
        ensure_startup_plan(cached, cache, pin_official=False)
        verify_startup_plan(cached, cache, pin_official=False)
        (cache / "extra.basalt").write_bytes(b"pack")
        expect_fail(lambda: verify_startup_plan(cached, cache, pin_official=False),
                    ".basalt", "later Muse verify must refuse a .basalt pack in the cache")
        cached_run = run_launch(["--model-dir", str(cached), "--cache", str(cache),
                                 "--mock-engine", "--check"])
        if cached_run.returncode == 0 or "refusing .basalt pack" not in cached_run.stderr:
            raise SystemExit(f"launcher must reject a Muse cache with .basalt: {cached_run}")
        (cache / "extra.basalt").unlink()

        coarse = base / "coarse-muse"
        write_muse_fixture(coarse)
        reset_process_verify_cache()
        ensure_startup_plan(coarse, pin_official=False)
        real_ident = plan_mod.file_identity

        def coarse_ident(path):
            row = dict(real_ident(path))
            row["mtime_ns"] -= row["mtime_ns"] % 1_000_000_000
            row["ctime_ns"] -= row["ctime_ns"] % 1_000_000_000
            return row

        hash_calls.clear()
        plan_mod.file_identity = coarse_ident
        plan_mod.hash_file = wrapped_hash
        try:
            reset_process_verify_cache()
            verify_startup_plan(coarse, pin_official=False)
            hash_calls.clear()
            verify_startup_plan(coarse, pin_official=False)
            if not hash_calls:
                raise SystemExit("coarse timestamps must skip same-process Muse reuse")
        finally:
            plan_mod.file_identity = real_ident
            plan_mod.hash_file = original_hash

        pack = base / "muse.basalt"
        pack.write_bytes(b"pack")
        pack_run = run_launch(["--model-dir", str(pack), "--check"])
        if pack_run.returncode == 0 or "refusing .basalt pack" not in pack_run.stderr:
            raise SystemExit(f".basalt path must fail: {pack_run}")

        nano = base / "nano-stub"
        nano.mkdir()
        missing = run_launch(["--model-dir", str(nano), "--check"])
        if missing.returncode == 0 or "missing official file" not in missing.stderr:
            raise SystemExit(f"Nano path must still require the seven official files: {missing}")

    print("muse-nvfp4 cpu checks passed")


if __name__ == "__main__":
    main()
