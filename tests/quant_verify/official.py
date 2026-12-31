"""Official Nano MXFP4/BF16 reference adapter."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .core import OFFICIAL_REPO, bf16_to_f32, f16_to_f32

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
EXPERTS = (0, 1, 2, 3)


def slice_tensors() -> list[str]:
    names = []
    gdp = "layers.0.attention."
    names += [
        gdp + "wq.weight", gdp + "wk.weight", gdp + "wv.weight", gdp + "wo_gate.weight", gdp + "wo.weight",
        "layers.0.attention_norm.weight", gdp + "q_conv1d.weight", gdp + "k_conv1d.weight", gdp + "v_conv1d.weight",
        gdp + "w_decay.weight", gdp + "w_beta.weight", gdp + "decay.A_log", gdp + "decay.dt_bias", gdp + "o_norm.weight",
    ]
    mlp = "layers.1.ffn.ffn."
    names += [mlp + "w1.weight", mlp + "w1.qscale_weight", mlp + "w2.weight", mlp + "w2.qscale_weight",
              "layers.1.ffn_norm.weight"]
    attn = "layers.5.attention."
    names += [
        attn + "wq.weight", attn + "wq.qscale_weight", attn + "wk.weight", attn + "wk.qscale_weight",
        attn + "wv.weight", attn + "wv.qscale_weight", attn + "wo.weight", attn + "wo.qscale_weight",
        "layers.5.attention_norm.weight", "layers.5.gate.weight", "layers.5.router_biases", "layers.5.ffn_norm.weight",
        "layers.5.shortcut_moe_pre_norm.weight", "layers.5.routed_expert_norm.weight",
        "layers.5.routed_expert_down_proj.weight", "layers.5.routed_expert_up_proj.weight",
        "layers.5.shared_experts.w1.weight", "layers.5.shared_experts.w1.qscale_weight",
        "layers.5.shared_experts.w2.weight", "layers.5.shared_experts.w2.qscale_weight",
    ]
    for expert in EXPERTS:
        for role in ("w1", "w2"):
            names += [f"layers.5.experts.{expert}.{role}.weight", f"layers.5.experts.{expert}.{role}.weight_scale"]
    names += [
        "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight", "mtp_linear.weight", "mtp_linear.qscale_weight",
        "mtp_layers.0.attention_norm.weight", "mtp_layers.0.gate.weight", "mtp_layers.0.router_biases",
        "mtp_layers.0.ffn_norm.weight", "mtp_layers.0.shortcut_moe_pre_norm.weight",
        "mtp_layers.0.routed_expert_norm.weight", "mtp_layers.0.routed_expert_down_proj.weight",
        "mtp_layers.0.routed_expert_up_proj.weight",
        "mtp_layers.0.attention.wq.weight", "mtp_layers.0.attention.wq.qscale_weight",
        "mtp_layers.0.attention.wk.weight", "mtp_layers.0.attention.wk.qscale_weight",
        "mtp_layers.0.attention.wv.weight", "mtp_layers.0.attention.wv.qscale_weight",
        "mtp_layers.0.attention.wo.weight", "mtp_layers.0.attention.wo.qscale_weight",
        "mtp_layers.0.shared_experts.w1.weight", "mtp_layers.0.shared_experts.w1.qscale_weight",
        "mtp_layers.0.shared_experts.w2.weight", "mtp_layers.0.shared_experts.w2.qscale_weight",
        "output.weight",
    ]
    for expert in EXPERTS[:2]:
        for role in ("w1", "w2"):
            names += [f"mtp_layers.0.experts.{expert}.{role}.weight",
                      f"mtp_layers.0.experts.{expert}.{role}.weight_scale"]
    return names


def e4m3_round(x: np.ndarray) -> np.ndarray:
    levels = []
    for code in range(127):
        exp, frac = code >> 3, code & 7
        levels.append(frac * 2 ** -9 if exp == 0 else (1.0 + frac / 8.0) * 2 ** (exp - 7))
    levels = np.array(levels, dtype=np.float32)
    ax = np.minimum(np.abs(x), 448.0)
    idx = np.abs(ax[..., None] - levels).argmin(axis=-1)
    return (np.sign(x) * levels[idx]).astype(np.float32)


def restore_bf16(weight: bytes, scale: bytes, rows: int, cols: int, group: int = 32) -> np.ndarray:
    w = bf16_to_f32(weight).reshape(rows, cols)
    s = np.frombuffer(scale, dtype="<f4").reshape(rows, cols // group)
    out = np.empty_like(w)
    for c0 in range(0, cols, group):
        sc = s[:, c0 // group][:, None]
        out[:, c0:c0 + group] = e4m3_round(w[:, c0:c0 + group] / sc) * sc
    return out


def decode_mxfp4(packed: bytes, scales: bytes, rows: int, cols: int) -> np.ndarray:
    codes = np.frombuffer(packed, dtype=np.uint8).reshape(rows, cols // 2)
    sc = np.frombuffer(scales, dtype=np.uint8).reshape(rows, cols // 32)
    lo = E2M1[codes & 0x0F]
    hi = E2M1[codes >> 4]
    vals = np.empty((rows, cols), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    scale = np.ldexp(np.ones_like(sc, dtype=np.float32), sc.astype(np.int32) - 127)
    return vals * np.repeat(scale, 32, axis=1)


class OfficialAdapter:
    name = "official"
    repo = OFFICIAL_REPO
    index_file = "consolidated.safetensors.index.json"

    def __init__(self, cache: Path):
        self.cache = cache / "official"
        self.headers = {}
        self.index = {}

    def tensor_bytes(self, name: str) -> bytes:
        return (self.cache / name).read_bytes()

    def meta(self, name: str) -> dict:
        return self.headers[self.index[name]][name]

    def dequant_matrix(self, name: str) -> np.ndarray:
        meta = self.meta(name)
        raw = self.tensor_bytes(name)
        if meta["dtype"] == "U8":
            scale = self.tensor_bytes(name.replace(".weight", ".weight_scale"))
            return decode_mxfp4(raw, scale, meta["shape"][0], meta["shape"][1] * 2)
        rows, cols = meta["shape"]
        scale_name = name[:-6] + "qscale_weight" if name.endswith("weight") else ""
        if scale_name and scale_name in self.index:
            return restore_bf16(raw, self.tensor_bytes(scale_name), rows, cols)
        if meta["dtype"] == "BF16":
            return bf16_to_f32(raw).reshape(rows, cols)
        if meta["dtype"] == "F16":
            return f16_to_f32(raw).reshape(rows, cols)
        raise SystemExit(f"unsupported official dtype {meta['dtype']} for {name}")

    def load_copy(self, name: str) -> np.ndarray:
        meta = self.meta(name)
        raw = self.tensor_bytes(name)
        if meta["dtype"] == "F16":
            return f16_to_f32(raw)
        if meta["dtype"] == "BF16":
            return bf16_to_f32(raw)
        if meta["dtype"] == "F32":
            return np.frombuffer(raw, dtype="<f4")
        raise SystemExit(f"unsupported official copy dtype {meta['dtype']} for {name}")

    def forward_weights(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.load_copy("layers.1.ffn_norm.weight"),
            self.dequant_matrix("layers.1.ffn.ffn.w1.weight"),
            self.dequant_matrix("layers.1.ffn.ffn.w2.weight"),
        )
