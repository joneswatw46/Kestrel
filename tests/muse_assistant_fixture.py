"""CPU fixture for the official Muse DFlash2 assistant directory."""
from __future__ import annotations

import json
import struct
from pathlib import Path

from test_muse_nvfp4 import write_safetensors

ASSISTANT_LAYERS = 5
RANK = 32
GROUP = 16
HEADS = 2
KV_HEADS = 1
HEAD_DIM = 128
BLOCK = 16
# Official DFlash2 taps. CPU target fixtures raise config layers so these IDs fit.
OFFICIAL_TAPS = [1, 13, 25, 37, 49]
DFLASH_TARGET_LAYERS = 50


def assistant_tensors(hidden: int = 256, vocab: int = 128, ff: int = 256,
                      taps: list[int] | None = None) -> dict[str, tuple[str, list[int], bytes]]:
    taps = list(taps or OFFICIAL_TAPS)
    tensors: dict[str, tuple[str, list[int], bytes]] = {}

    def fp4(module: str, rows: int, k: int) -> None:
        # Mix in i>>8 so 5-tap fc slices are not identical under a 256-byte period.
        codes = bytes((i + (i >> 8) + 1) & 0xFF for i in range(rows * (k // 2)))
        tensors[module + ".weight"] = ("U8", [rows, k // 2], codes)
        tensors[module + ".weight_scale"] = ("F8_E4M3", [rows, k // 16], bytes([0x38]) * (rows * (k // 16)))
        tensors[module + ".weight_scale_2"] = ("F32", [], struct.pack("<f", 1.0))

    def bf16(name: str, shape: list[int]) -> None:
        n = 1
        for dim in shape:
            n *= dim
        tensors[name] = ("BF16", shape, bytes(n * 2))

    fp4("fc", hidden, hidden * len(taps))
    bf16("hidden_norm.weight", [hidden])
    bf16("norm.weight", [hidden])
    bf16("candidate_selector.hidden_projection.weight", [RANK, hidden])
    bf16("candidate_selector.predecessor_codebook", [vocab, RANK])
    bf16("candidate_selector.successor_codebook", [vocab, RANK])
    qd, kd, dyn = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, 4 * hidden // GROUP
    for layer in range(ASSISTANT_LAYERS):
        prefix = f"layers.{layer}."
        for name, rows, k in (
            ("self_attn.q_proj", qd, hidden),
            ("self_attn.k_proj", kd, hidden),
            ("self_attn.v_proj", kd, hidden),
            ("self_attn.o_proj", hidden, qd),
            ("mlp.gate_proj", ff, hidden),
            ("mlp.up_proj", ff, hidden),
            ("mlp.down_proj", hidden, ff),
        ):
            fp4(prefix + name, rows, k)
        bf16(prefix + "input_layernorm.weight", [hidden])
        bf16(prefix + "post_attention_layernorm.weight", [hidden])
        bf16(prefix + "self_attn.q_norm.weight", [HEAD_DIM])
        bf16(prefix + "self_attn.k_norm.weight", [HEAD_DIM])
        bf16(prefix + "attention_conv.base_kernel", [2, 2, hidden])
        bf16(prefix + "attention_conv.kernel_projection.weight", [dyn, hidden])
        bf16(prefix + "mlp_conv.base_kernel", [2, 2, hidden])
        bf16(prefix + "mlp_conv.kernel_projection.weight", [dyn, hidden])
    return tensors


def write_assistant_fixture(root: Path, *, hidden: int = 256, vocab: int = 128, ff: int = 256,
                            taps: list[int] | None = None, target_layers: int = 1, mutate=None) -> None:
    root.mkdir()
    taps = list(taps or OFFICIAL_TAPS)
    payload = assistant_tensors(hidden, vocab, ff, taps)
    config = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": hidden,
        "intermediate_size": ff,
        "num_hidden_layers": ASSISTANT_LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": vocab,
        "hidden_act": "silu",
        "attention_bias": False,
        "is_causal": False,
        "num_target_layers": target_layers,
        "sliding_window": 2048,
        "use_sliding_window": True,
        "layer_types": ["sliding_attention"] * ASSISTANT_LAYERS,
        "dflash_config": {
            "block_size": BLOCK,
            "mask_token_id": min(127, vocab - 1),
            "target_layer_ids": taps,
            "conv_kernel_size": 2,
            "conv_group_size": GROUP,
            "selector_rank": RANK,
            "selector_top_k": 16,
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
        },
    }
    hf_quant = {
        "producer": {"name": "modelopt", "version": "0.39.0"},
        "quantization": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
    }
    files = {
        "config.json": config,
        "hf_quant_config.json": hf_quant,
        "model.safetensors.index.json": {
            "metadata": {"total_size": 1},
            "weight_map": {name: "model.safetensors" for name in payload},
        },
    }
    if mutate:
        mutate(files, payload)
    for name, obj in files.items():
        (root / name).write_text(json.dumps(obj))
    write_safetensors(root / "model.safetensors", payload)
