"""Measurable official-named checkpoint for CPU first-load tests."""
from __future__ import annotations

import json
import struct
from pathlib import Path

SHARDS = (
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
)

W1 = "layers.0.experts.0.w1.weight"
S1 = W1 + "_scale"
W2 = "layers.0.experts.0.w2.weight"
S2 = W2 + "_scale"
P = "layers.1.attention.wq.weight"
Q = "layers.1.attention.wq.qscale_weight"
B = "layers.0.attention.wq.weight"
N = "layers.0.ffn_norm.weight"
H = "norm.weight"

DATA = {
    W1: (SHARDS[0], "U8", [2, 32], bytes(range(64))),
    S1: (SHARDS[0], "U8", [2, 2], bytes([127, 130, 0, 12])),
    W2: (SHARDS[0], "U8", [2, 32], bytes(reversed(range(64)))),
    S2: (SHARDS[0], "U8", [2, 2], bytes([120, 127, 128, 12])),
    B: (SHARDS[1], "BF16", [2, 2], bytes.fromhex("0080c07f0100803f")),
    P: (SHARDS[1], "BF16", [2, 32], bytes(reversed(range(128)))),
    Q: (SHARDS[1], "F32", [2, 1], struct.pack("<ff", 0.25, 2)),
    N: (SHARDS[2], "BF16", [2], bytes.fromhex("0080c07f")),
    H: (SHARDS[3], "BF16", [2], bytes.fromhex("0100803f")),
}


def write(root: Path, *, params_update=None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    params = dict(n_layers=2, hybrid_layer_pattern="E*", moe=dict(experts_fake_quant="mxfp4"),
                  converted=dict(PackMxfp4RoutedExperts=True),
                  quantization=dict(qformat_weight="fp8_e4m3", qscheme_weight="BLOCK",
                                    use_ue8m0_for_qscales=True, quantize_attn_projections=True,
                                    quantize_indexer_q_projection=True, block_size_out=1,
                                    block_size_in=32))
    if params_update:
        params_update(params)
    (root / "params.json").write_text(json.dumps(params))
    (root / "tekken.json").write_text("{}")
    weights = {}
    total = 0
    for shard in SHARDS:
        header = {"__metadata__": {"format": "first-load-fixture"}}
        payload = bytearray()
        for name, (file, dtype, shape, data) in DATA.items():
            if file != shard:
                continue
            weights[name] = shard
            start = len(payload)
            payload.extend(data)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(payload)])
        total += len(payload)
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        (root / shard).write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    index = dict(weight_map=weights, metadata=dict(total_size=total))
    (root / "consolidated.safetensors.index.json").write_text(json.dumps(index))
