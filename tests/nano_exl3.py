#!/usr/bin/env python3
"""CPU contract tests for the Nano EXL3 directory and plan path."""
from __future__ import annotations

import gzip
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from text import nano_exl3  # noqa: E402
from text.official import OfficialDirError, require_official_dir  # noqa: E402
from text.plan import PlanError, ensure_startup_plan, verify_startup_plan  # noqa: E402
from text.spec import SpecError, nano_mtp_present, resolve_spec  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import layout as layout_id  # noqa: E402


def _write_exl3_dir(root: Path) -> None:
    (root / "config.json").write_text(json.dumps({
        "model_type": "nemochonk",
        "text_config": {"hidden_size": 3072, "hybrid_layer_pattern": "M-"},
        "vision_config": {"hidden_size": 2048},
    }))
    (root / "quantization_config.json").write_text(json.dumps({
        "quant_method": "exl3",
        "bits": 3.12,
        "codebook": "mul1",
        "head_bits": 4,
    }))
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "lm_head.trellis": "model-00001-of-00001.safetensors",
            "lm_head.suh": "model-00001-of-00001.safetensors",
            "lm_head.svh": "model-00001-of-00001.safetensors",
        }
    }))
    (root / "tekken.json").write_text("{}")
    (root / "model-00001-of-00001.safetensors").write_bytes(b"exl3-fixture")


class NanoExl3Tests(unittest.TestCase):
    def test_detects_exl3_and_refuses_basalt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_exl3_dir(root)
            self.assertTrue(nano_exl3.looks_like_nano_exl3_dir(root))
            self.assertEqual(require_official_dir(root), root.resolve())
            (root / "model.basalt").write_bytes(b"no")
            with self.assertRaises((OfficialDirError, nano_exl3.NanoExl3Error)):
                require_official_dir(root)

    def test_plan_round_trip_and_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            cache = Path(tmp) / "cache"
            root.mkdir()
            _write_exl3_dir(root)
            plan_dir = ensure_startup_plan(root, cache, pin_official=False)
            plan = json.loads((plan_dir / "execution.kplan").read_text())
            self.assertEqual(plan["kernel"], nano_exl3.KERNEL)
            self.assertEqual(plan["mapping"], nano_exl3.MAPPING)
            kir = json.loads((plan_dir / "model.kir").read_text())
            self.assertEqual(plan["layout"], kir["layout"])
            self.assertEqual(plan["layout_id"], layout_id.layout_id(plan["layout"]))
            self.assertEqual(plan["defaults"]["layout_id"], plan["layout_id"])
            defaults = layout_id.read_kplan_defaults(plan)
            selected = layout_id.select_kplan_kernel(defaults)
            self.assertEqual(selected["family"], "mistral5")
            self.assertEqual(selected["kernels"]["experts"], "basalt.mistral5.exl3")
            verify_startup_plan(root, cache, pin_official=False)
            launch = LAUNCH
            if launch is not None:
                env = os.environ.copy()
                env.pop("KESTREL_PYTHON", None)
                checked = subprocess.run(
                    [str(launch), "--model-dir", str(root), "--cache", str(cache),
                     "--mock-engine", "--check"],
                    text=True, capture_output=True, env=env)
                self.assertEqual(checked.returncode, 0, checked.stderr)
                self.assertIn("accepted Nano EXL3 directory", checked.stdout)
                stale = dict(plan)
                stale.pop("layout_id", None)
                stale.pop("layout", None)
                stale["defaults"] = dict(plan["defaults"])
                stale["defaults"].pop("layout_id", None)
                (plan_dir / "execution.kplan").write_text(json.dumps(stale))
                rewritten = subprocess.run(
                    [str(launch), "--model-dir", str(root), "--cache", str(cache),
                     "--mock-engine", "--check"],
                    text=True, capture_output=True, env=env)
                self.assertEqual(rewritten.returncode, 0, rewritten.stderr)
                restored = json.loads((plan_dir / "execution.kplan").read_text())
                self.assertEqual(restored["layout_id"], plan["layout_id"])
                self.assertEqual(restored["defaults"]["layout_id"], plan["layout_id"])
                mismatched = dict(restored)
                mismatched["defaults"] = dict(restored["defaults"])
                mismatched["defaults"]["layout_id"] = "0" * 64
                (plan_dir / "execution.kplan").write_text(json.dumps(mismatched))
                refused = subprocess.run(
                    [str(launch), "--model-dir", str(root), "--cache", str(cache),
                     "--mock-engine", "--check"],
                    text=True, capture_output=True, env=env)
                self.assertNotEqual(refused.returncode, 0)
                self.assertIn("layout", refused.stderr)
            key = nano_exl3.autotune_format_key(root)
            self.assertEqual(key[0], "exl3")
            self.assertTrue(any(item.startswith("quantization_config.json:") for item in key))

    def test_stale_model_dir_plan_is_rewritten_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            cache = Path(tmp) / "cache"
            root.mkdir()
            cache.mkdir()
            _write_exl3_dir(root)
            nano_exl3.create_plan(root, None, pin_official=False)
            plan = json.loads((root / "execution.kplan").read_text())
            plan.pop("layout_id", None)
            plan.pop("layout", None)
            plan["defaults"] = dict(plan.get("defaults") or {})
            plan["defaults"].pop("layout_id", None)
            (root / "execution.kplan").write_text(json.dumps(plan))
            verified = verify_startup_plan(root, cache, pin_official=False)
            self.assertEqual(verified, root.resolve())
            restored = json.loads((root / "execution.kplan").read_text())
            self.assertTrue(restored.get("layout_id"))
            self.assertEqual(restored["defaults"]["layout_id"], restored["layout_id"])
            self.assertFalse((cache / "execution.kplan").exists())

    def _strip_layout_id(self, dest: Path) -> None:
        plan = json.loads((dest / "execution.kplan").read_text())
        plan.pop("layout_id", None)
        plan.pop("layout", None)
        plan["defaults"] = dict(plan.get("defaults") or {})
        plan["defaults"].pop("layout_id", None)
        (dest / "execution.kplan").write_text(json.dumps(plan))

    def test_stale_plan_rewrite_keeps_lock_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            root.mkdir()
            _write_exl3_dir(root)
            nano_exl3.create_plan(root, None, pin_official=False)
            original = (root / "model.lock").read_bytes()
            self._strip_layout_id(root)
            (root / "model-00001-of-00001.safetensors").write_bytes(b"exl3-fixture-changed")
            with self.assertRaises(nano_exl3.NanoExl3Error) as raised:
                nano_exl3.verify_plan(root, None, pin_official=False)
            self.assertIn("hash mismatch", str(raised.exception))
            self.assertEqual((root / "model.lock").read_bytes(), original)
            stale = json.loads((root / "execution.kplan").read_text())
            self.assertFalse(stale.get("layout_id"))

    def test_stale_plan_rewrite_keeps_unpinned_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            root.mkdir()
            _write_exl3_dir(root)
            nano_exl3.create_plan(root, None, pin_official=False, unpinned=True)
            original = json.loads((root / "model.lock").read_text())
            self.assertTrue(original.get("unpinned"))
            self._strip_layout_id(root)
            with self.assertRaises(nano_exl3.NanoExl3Error) as raised:
                nano_exl3.verify_plan(root, None, pin_official=True)
            self.assertIn("unpinned plan", str(raised.exception))
            lock = json.loads((root / "model.lock").read_text())
            self.assertTrue(lock.get("unpinned"))
            stale = json.loads((root / "execution.kplan").read_text())
            self.assertFalse(stale.get("layout_id"))
            verified = nano_exl3.verify_plan(root, None, pin_official=False, unpinned=True)
            self.assertEqual(verified, root.resolve())
            restored = json.loads((root / "execution.kplan").read_text())
            self.assertTrue(restored.get("layout_id"))
            rewritten = json.loads((root / "model.lock").read_text())
            self.assertTrue(rewritten.get("unpinned"))

    def test_official_mxfp4_dir_is_not_exl3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "params.json").write_text("{}")
            (root / "config.json").write_text("{}")
            (root / "quantization_config.json").write_text('{"quant_method":"exl3"}')
            (root / "model.safetensors.index.json").write_text("{}")
            (root / "tekken.json").write_text("{}")
            self.assertFalse(nano_exl3.looks_like_nano_exl3_dir(root))

    def test_uniform_exl3_prefill_uses_fp16_gemm_for_long_chunks(self):
        source = (ROOT / "third_party/basalt/src/models/mistral5/prompt_products.cpp").read_text()
        self.assertIn("exl3_uniform_prompt", source)
        self.assertIn("prompt_exl3_short_chunk(rows)", source)
        self.assertIn("exl3_dequant_mat_f16_multi", source)
        self.assertIn("prompt_exl3_split", source)
        self.assertIn("prompt_exl3_host_blob(up_h_", source)
        self.assertNotIn("up_ptrs_[(size_t) l * NE + (size_t) e]", source)
        header = (ROOT / "third_party/basalt/src/models/mistral5/prompt.hpp").read_text()
        alloc = (ROOT / "third_party/basalt/src/models/mistral5/prompt.cpp").read_text()
        pack = (ROOT / "third_party/basalt/src/models/mistral5/pack.hpp").read_text()
        self.assertIn("tile * wide * 4ull", header)
        self.assertIn("batch * tile * wide * sizeof(float)", alloc)
        self.assertIn("kExl3PromptDq", alloc)
        self.assertIn("prompt_exl3_scratch_entries", alloc)
        self.assertIn("prompt_exl3_uniform_fits", pack)
        self.assertIn("cublasGemmGroupedBatchedEx", source)
        self.assertIn("cublas_gemm_grouped_batched_ex_available", source)
        self.assertIn("KESTREL_EXL3_GROUPED_GEMM", source)
        self.assertIn("prompt_exl3_use_grouped_gemm()", source)
        loader = (ROOT / "third_party/basalt/src/platform/cublas_library.cpp").read_text()
        self.assertIn("cublasGemmGroupedBatchedEx", loader)
        self.assertIn("expert_fuse_compact", source)
        self.assertIn("prompt_exl3_host_blob", source)
        self.assertIn("if (exl3_v8)", source)
        self.assertIn("exl3_products(l, lat, ids, rows, out, st)", source)
        self.assertIn("prompt_exl3_use_fused_prefill", source)
        self.assertIn("KESTREL_EXL3_PREFILL", pack)
        self.assertIn('std::strcmp(env, "fused")', pack)
        self.assertIn('std::strcmp(env, "fused2")', pack)
        self.assertIn("prompt_exl3_use_gemm_path() { return !prompt_exl3_use_fused_prefill(); }", source)
        self.assertIn("exl3_prefill_moe", source)
        self.assertIn("exl3_prefill_plan", source)
        kernel = (ROOT / "third_party/basalt/src/kernels/cuda/exl3_prefill.cu").read_text()
        self.assertIn("mma16816h", kernel)
        self.assertIn("reconstruct_tile", kernel)
        fused2 = (ROOT / "third_party/basalt/src/kernels/cuda/exl3_prefill_fused2.cu").read_text()
        self.assertIn("tile_word_shfl", fused2)
        self.assertIn("decode_tile_frag", fused2)
        self.assertIn("mma16816", fused2)
        self.assertNotIn("reconstruct_tile", fused2)
        decode = (ROOT / "third_party/basalt/src/models/mistral5/session_forward.cpp").read_text()
        self.assertIn("exl3_expert_grouped_gateless_v8_dev", decode)
        self.assertIn("native_expert_grouped", decode)
        self.assertIn("KESTREL_PREFILL_TIMING", decode)
        # Fused decode still reuses the trellis kernel. Long prompt chunks do not.
        self.assertNotIn("exl3_uniform_prompt", decode)

    def test_exl3_prompt_relu2_rounds_to_bf16_before_square(self):
        source = (ROOT / "third_party/basalt/src/models/mistral5/kernels/moe_ring.cu").read_text()
        self.assertIn("__float2bfloat16(cap * tanhf(v / cap))", source)
        self.assertIn("v = c > 0.f ? c * c : 0.f;", source)

        def bf16_round(value: float) -> float:
            bits = struct.unpack(">I", struct.pack(">f", value))[0]
            if (bits & 0x7F800000) == 0x7F800000:
                return value
            bits += 0x7FFF + ((bits >> 16) & 1)
            bits &= 0xFFFF0000
            return struct.unpack(">f", struct.pack(">I", bits))[0]

        cap = 16.0
        raw = cap * math.tanh(1.0001 / cap)
        rounded = bf16_round(raw)
        self.assertNotEqual(raw, rounded)
        self.assertNotEqual(raw * raw, rounded * rounded)

    def test_exl3_config_declares_mtp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            root.mkdir()
            _write_exl3_dir(root)
            self.assertFalse(nano_mtp_present(root))
            config = json.loads((root / "config.json").read_text())
            config["text_config"]["mtp_num_hidden_layers"] = 1
            config["text_config"]["mtp_depth"] = 3
            (root / "config.json").write_text(json.dumps(config))
            self.assertTrue(nano_mtp_present(root))
            self.assertEqual(resolve_spec("nano", root, 2), 2)
            self.assertEqual(resolve_spec("nano", root, None), 2)
            self.assertEqual(resolve_spec("nano", root, 0), 0)

    def test_stale_kernel_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            cache = Path(tmp) / "cache"
            root.mkdir()
            _write_exl3_dir(root)
            plan_dir = ensure_startup_plan(root, cache, pin_official=False)
            plan = json.loads((plan_dir / "execution.kplan").read_text())
            plan["kernel"] = "kestrel-basalt/mistral5/bf16-mxfp4"
            plan["defaults"]["kernel"] = plan["kernel"]
            (plan_dir / "execution.kplan").write_text(json.dumps(plan))
            with self.assertRaises((PlanError, nano_exl3.NanoExl3Error, layout_id.LayoutError)):
                verify_startup_plan(root, cache, pin_official=False)


def _safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header = {}
    blobs = []
    offset = 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def _exl3_matrix(tensors: dict, prefix: str, rows: int, cols: int) -> None:
    kt, nt, words = cols // 16, rows // 16, 48
    tensors[prefix + ".trellis"] = ("I16", [kt, nt, words], b"\0" * (kt * nt * words * 2))
    tensors[prefix + ".suh"] = ("F16", [cols], b"\0" * (cols * 2))
    tensors[prefix + ".svh"] = ("F16", [rows], b"\0" * (rows * 2))
    tensors[prefix + ".mul1"] = ("I32", [], b"\0" * 4)


def _port(tensors: dict, prefix: str) -> None:
    for name in ("reader.read_logit", "writer.write_logit", "writer.retention_logit"):
        tensors[prefix + "." + name] = ("F32", [4], b"\0" * 16)


def _write_hf_exl3_dir(root: Path) -> None:
    (root / "config.json").write_text(json.dumps({
        "model_type": "nemochonk",
        "text_config": {
            "hidden_size": 3072,
            "intermediate_size": 1024,
            "vocab_size": 256,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
            "num_attention_heads": 16,
            "head_dim": 256,
            "dsa_n_heads": 4,
            "dsa_head_dim": 128,
            "dsa_topk": 128,
            "dsa_norm_eps": 1e-6,
            "gdp_n_v_heads": 8,
            "gdp_num_householder": 3,
            "gdp_conv_kernel_size": 4,
            "gdp_qk_head_dim": 128,
            "gdp_v_head_dim": 64,
            "wide_residual_max_forget": 0.1,
            "moe_num_experts": 2,
            "moe_num_experts_per_tok": 2,
            "moe_expert_hidden_dim": 256,
            "moe_expert_latent_dim": 256,
            "moe_routed_scale": 1,
            "squared_relu_tanh_clamp_scale": 16,
            "mtp_num_hidden_layers": 1,
            "mtp_depth": 3,
            "hybrid_layer_pattern": "M-M-*E",
        },
    }))
    (root / "quantization_config.json").write_text(json.dumps({
        "quant_method": "exl3",
        "bits": 3.12,
        "codebook": "mul1",
        "head_bits": 4,
    }))
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    tensors["model.language_model.embed_tokens.trellis"] = ("I16", [256, 12], b"\0" * (256 * 12 * 2))
    tensors["model.language_model.embed_tokens.signs"] = ("F16", [1, 12], b"\0" * 24)
    _exl3_matrix(tensors, "lm_head", 256, 3072)
    tensors["model.language_model.norm.weight"] = ("F32", [3072], b"\0" * (3072 * 4))
    tensors["model.language_model.wide_residual_readout.read_logit"] = ("F32", [4], b"\0" * 16)

    def dense_layer(layer: int) -> None:
        pref = f"model.language_model.layers.{layer}."
        tensors[pref + "attention_norm.weight"] = ("F32", [3072], b"\0" * (3072 * 4))
        _port(tensors, pref + "attention_connection")
        _exl3_matrix(tensors, pref + "mixer.q_proj", 1024, 3072)
        _exl3_matrix(tensors, pref + "mixer.k_proj", 3072, 3072)
        _exl3_matrix(tensors, pref + "mixer.v_proj", 1536, 3072)
        _exl3_matrix(tensors, pref + "mixer.o_gate_proj", 512, 3072)
        _exl3_matrix(tensors, pref + "mixer.o_proj", 3072, 512)
        tensors[pref + "mixer.decay_proj.weight"] = ("BF16", [8, 3072], b"\0" * (8 * 3072 * 2))
        tensors[pref + "mixer.beta_proj.weight"] = ("BF16", [24, 3072], b"\0" * (24 * 3072 * 2))
        tensors[pref + "mixer.conv1d.weight"] = ("F32", [5632, 1, 4], b"\0" * (5632 * 4 * 4))
        tensors[pref + "mixer.A_log"] = ("F32", [8], b"\0" * 32)
        tensors[pref + "mixer.dt_bias"] = ("F32", [8], b"\0" * 32)
        tensors[pref + "mixer.o_norm.weight"] = ("F32", [512], b"\0" * (512 * 4))
        tensors[pref + "ffn_norm.weight"] = ("F32", [3072], b"\0" * (3072 * 4))
        _port(tensors, pref + "ffn_connection")
        _exl3_matrix(tensors, pref + "ffn.w1", 1024, 3072)
        _exl3_matrix(tensors, pref + "ffn.w2", 3072, 1024)

    def moe_block(pref: str, wide: bool) -> None:
        tensors[pref + "attention_norm.weight"] = ("F32", [3072], b"\0" * (3072 * 4))
        if wide:
            _port(tensors, pref + "attention_connection")
        _exl3_matrix(tensors, pref + "mixer.q_proj", 4096, 3072)
        _exl3_matrix(tensors, pref + "mixer.k_proj", 256, 3072)
        _exl3_matrix(tensors, pref + "mixer.v_proj", 256, 3072)
        _exl3_matrix(tensors, pref + "mixer.o_proj", 3072, 4096)
        _exl3_matrix(tensors, pref + "mixer.indexer_wq_b", 512, 3072)
        tensors[pref + "mixer.indexer_wk.weight"] = ("BF16", [128, 3072], b"\0" * (128 * 3072 * 2))
        tensors[pref + "mixer.indexer_weights_proj.weight"] = ("BF16", [4, 3072], b"\0" * (4 * 3072 * 2))
        for name, n in (("indexer_q_input_norm.weight", 128), ("indexer_q_input_norm.bias", 128),
                        ("indexer_k_norm.weight", 128), ("indexer_k_norm.bias", 128)):
            tensors[pref + "mixer." + name] = ("F32", [n], b"\0" * (n * 4))
        tensors[pref + "ffn_norm.weight"] = ("F32", [3072], b"\0" * (3072 * 4))
        if wide:
            _port(tensors, pref + "ffn_connection")
            tensors[pref + "ffn.shortcut_moe_reader.read_logit"] = ("F32", [4], b"\0" * 16)
        tensors[pref + "ffn.shortcut_moe_pre_norm.weight"] = ("F32", [3072], b"\0" * (3072 * 4))
        tensors[pref + "ffn.gate.weight"] = (
            "F16", [2, 3072], struct.pack("<e", 1.0) + struct.pack("<H", 0x0001) + b"\0" * (2 * 3072 * 2 - 4)
        )
        tensors[pref + "ffn.router_biases"] = ("F32", [2], b"\0" * 8)
        _exl3_matrix(tensors, pref + "ffn.routed_expert_down_proj", 256, 3072)
        _exl3_matrix(tensors, pref + "ffn.routed_expert_up_proj", 3072, 256)
        tensors[pref + "ffn.routed_expert_norm.weight"] = ("F32", [256], b"\0" * (256 * 4))
        _exl3_matrix(tensors, pref + "ffn.shared_w1", 256, 3072)
        _exl3_matrix(tensors, pref + "ffn.shared_w2", 3072, 256)
        for expert in range(2):
            _exl3_matrix(tensors, pref + f"ffn.experts.{expert}.w1", 256, 256)
            _exl3_matrix(tensors, pref + f"ffn.experts.{expert}.w2", 256, 256)

    dense_layer(0)
    dense_layer(1)
    moe_block("model.language_model.layers.2.", True)
    tensors["mtp.pre_fc_norm_embedding.weight"] = ("F32", [3072], b"\0" * (3072 * 4))
    tensors["mtp.pre_fc_norm_hidden.weight"] = ("F32", [3072], b"\0" * (3072 * 4))
    tensors["mtp.norm.weight"] = ("F32", [3072], b"\0" * (3072 * 4))
    _exl3_matrix(tensors, "mtp.fc", 3072, 6144)
    moe_block("mtp.layers.0.", False)

    shard = "model-00001-of-00001.safetensors"
    _safetensors(root / shard, tensors)
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: shard for name in tensors},
    }))
    (root / "tekken.json").write_text("{}")


_DTYPE_BYTES = {"F16": 2, "BF16": 2, "I16": 2, "F32": 4, "I32": 4}


def _shape_nbytes(dtype: str, shape: list[int]) -> int:
    n = 1
    for dim in shape:
        n *= int(dim)
    return n * _DTYPE_BYTES[dtype]


def _write_shape_safetensors(path: Path, tensors: dict) -> None:
    header = {}
    offset = 0
    for name, meta in tensors.items():
        nbytes = _shape_nbytes(meta["dtype"], meta["shape"])
        header[name] = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _write_official_shape_dir(root: Path) -> None:
    fixture = json.loads(gzip.decompress((ROOT / "tests" / "fixtures" / "nano_exl3_3.12bpw_shapes.json.gz").read_bytes()))
    (root / "config.json").write_text(json.dumps(fixture["config"]))
    (root / "quantization_config.json").write_text(json.dumps({
        "quant_method": "exl3",
        "bits": 3.12,
        "codebook": "mul1",
        "head_bits": 4,
    }))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": fixture["weight_map"]}))
    (root / "tekken.json").write_text("{}")
    for shard, tensors in fixture["shards"].items():
        _write_shape_safetensors(root / shard, tensors)


class NanoExl3LoadTests(unittest.TestCase):
    def test_later_verify_reuses_receipt_and_rejects_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            cache = Path(tmp) / "cache"
            root.mkdir()
            _write_exl3_dir(root)
            ensure_startup_plan(root, cache, pin_official=False)
            self.assertTrue((cache / "hash.receipt").is_file() or (root / "hash.receipt").is_file())
            from text.plan import reset_process_verify_cache
            reset_process_verify_cache()
            calls = {"n": 0}
            original = nano_exl3.hash_files

            def counted(path):
                calls["n"] += 1
                return original(path)

            nano_exl3.hash_files = counted
            try:
                verify_startup_plan(root, cache, pin_official=False)
            finally:
                nano_exl3.hash_files = original
            self.assertEqual(calls["n"], 0, "later EXL3 verify must reuse hash.receipt")
            shard = root / "model-00001-of-00001.safetensors"
            shard.write_bytes(shard.read_bytes() + b"x")
            reset_process_verify_cache()
            with self.assertRaises((PlanError, nano_exl3.NanoExl3Error)):
                verify_startup_plan(root, cache, pin_official=False)

    def test_engine_cache_paths_do_not_collide(self):
        source = (ROOT / "third_party/basalt/src/models/mistral5/model.cpp").read_text()
        self.assertIn('native-dense-" + pack_.native.content_id', source)
        self.assertIn('native-experts-" + pack_.native.content_id', source)
        self.assertNotIn('std::string dense_name = "native-dense.bin"', source)
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / ".kestrel"
            home.mkdir()
            first = "a" * 64
            second = "b" * 64
            dense_a = home / f"native-dense-{first}.bin"
            dense_b = home / f"native-dense-{second}.bin"
            dense_a.write_bytes(b"exl3-cache")
            dense_b.write_bytes(b"mxfp4-cache")
            self.assertEqual(dense_a.read_bytes(), b"exl3-cache")
            self.assertEqual(dense_b.read_bytes(), b"mxfp4-cache")
            self.assertNotEqual(dense_a, dense_b)


class NanoExl3BindTests(unittest.TestCase):
    def test_hf_mixer_numbering_and_f16_gate_bind(self):
        if BIND is None:
            self.skipTest("basalt contract binary is required")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            root.mkdir()
            _write_hf_exl3_dir(root)
            nano_exl3.create_plan(root, None, pin_official=False)
            checked = subprocess.run([str(BIND), str(root)], text=True, capture_output=True)
            self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_official_exl3_shape_audit(self):
        if BIND is None:
            self.skipTest("basalt contract binary is required")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "model"
            root.mkdir()
            _write_official_shape_dir(root)
            nano_exl3.create_plan(root, None, pin_official=False)
            checked = subprocess.run([str(BIND), str(root), "audit"], text=True, capture_output=True)
            self.assertEqual(checked.returncode, 0, checked.stderr + checked.stdout)


LAUNCH = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
BIND = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.argv = [sys.argv[0]]
    unittest.main()
