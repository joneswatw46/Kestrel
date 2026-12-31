"""Nano EXL3 adapter: HF names, shape audit, and CPU dequant through the native loader."""
from __future__ import annotations

import gzip
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

from text import nano_exl3

from .core import bf16_to_f32, f16_to_f32

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3/resolve/sc_3.12bpw/"
EXPERTS = (0, 1, 2, 3)
DTYPE_BYTES = {"F16": 2, "BF16": 2, "I16": 2, "F32": 4, "I32": 4}


def _matrix(prefix: str) -> list[str]:
    return [prefix + suffix for suffix in (".trellis", ".suh", ".svh", ".mul1")]


def slice_tensors() -> list[str]:
    names: list[str] = []
    layer0 = "model.language_model.layers.0."
    for proj in ("q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj"):
        names += _matrix(layer0 + "mixer." + proj)
    names += [
        layer0 + "attention_norm.weight", layer0 + "mixer.conv1d.weight",
        layer0 + "mixer.decay_proj.weight", layer0 + "mixer.beta_proj.weight",
        layer0 + "mixer.A_log", layer0 + "mixer.dt_bias", layer0 + "mixer.o_norm.weight",
        layer0 + "ffn_norm.weight",
    ]
    names += _matrix(layer0 + "ffn.w1") + _matrix(layer0 + "ffn.w2")

    layer3 = "model.language_model.layers.3."
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        names += _matrix(layer3 + "mixer." + proj)
    names += [
        layer3 + "attention_norm.weight", layer3 + "ffn.gate.weight", layer3 + "ffn.router_biases",
        layer3 + "ffn_norm.weight", layer3 + "ffn.shortcut_moe_pre_norm.weight",
        layer3 + "ffn.routed_expert_norm.weight",
    ]
    for proj in ("routed_expert_down_proj", "routed_expert_up_proj", "shared_w1", "shared_w2"):
        names += _matrix(layer3 + "ffn." + proj)
    for expert in EXPERTS:
        names += _matrix(layer3 + f"ffn.experts.{expert}.w1")
        names += _matrix(layer3 + f"ffn.experts.{expert}.w2")

    names += [
        "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.norm.weight",
        "mtp.layers.0.attention_norm.weight", "mtp.layers.0.ffn.gate.weight",
        "mtp.layers.0.ffn.router_biases", "mtp.layers.0.ffn_norm.weight",
        "mtp.layers.0.ffn.shortcut_moe_pre_norm.weight", "mtp.layers.0.ffn.routed_expert_norm.weight",
    ]
    names += _matrix("lm_head")
    names += _matrix("mtp.fc")
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        names += _matrix("mtp.layers.0.mixer." + proj)
    for proj in ("routed_expert_down_proj", "routed_expert_up_proj", "shared_w1", "shared_w2"):
        names += _matrix("mtp.layers.0.ffn." + proj)
    for expert in EXPERTS[:2]:
        names += _matrix(f"mtp.layers.0.ffn.experts.{expert}.w1")
        names += _matrix(f"mtp.layers.0.ffn.experts.{expert}.w2")
    seen = []
    for name in names:
        if name not in seen:
            seen.append(name)
    return seen


def matrix_pairs() -> list[tuple[str, str, str]]:
    pairs = [
        ("GDP q", "model.language_model.layers.0.mixer.q_proj", "layers.0.attention.wq.weight"),
        ("GDP k", "model.language_model.layers.0.mixer.k_proj", "layers.0.attention.wk.weight"),
        ("GDP v", "model.language_model.layers.0.mixer.v_proj", "layers.0.attention.wv.weight"),
        ("GDP gate", "model.language_model.layers.0.mixer.o_gate_proj", "layers.0.attention.wo_gate.weight"),
        ("GDP out", "model.language_model.layers.0.mixer.o_proj", "layers.0.attention.wo.weight"),
        ("dense w1", "model.language_model.layers.0.ffn.w1", "layers.1.ffn.ffn.w1.weight"),
        ("dense w2", "model.language_model.layers.0.ffn.w2", "layers.1.ffn.ffn.w2.weight"),
        ("attn q", "model.language_model.layers.3.mixer.q_proj", "layers.5.attention.wq.weight"),
        ("attn k", "model.language_model.layers.3.mixer.k_proj", "layers.5.attention.wk.weight"),
        ("attn v", "model.language_model.layers.3.mixer.v_proj", "layers.5.attention.wv.weight"),
        ("attn out", "model.language_model.layers.3.mixer.o_proj", "layers.5.attention.wo.weight"),
        ("MoE down", "model.language_model.layers.3.ffn.routed_expert_down_proj",
         "layers.5.routed_expert_down_proj.weight"),
        ("MoE up", "model.language_model.layers.3.ffn.routed_expert_up_proj",
         "layers.5.routed_expert_up_proj.weight"),
        ("shared w1", "model.language_model.layers.3.ffn.shared_w1", "layers.5.shared_experts.w1.weight"),
        ("shared w2", "model.language_model.layers.3.ffn.shared_w2", "layers.5.shared_experts.w2.weight"),
        ("lm_head", "lm_head", "output.weight"),
        ("MTP fc", "mtp.fc", "mtp_linear.weight"),
        ("MTP q", "mtp.layers.0.mixer.q_proj", "mtp_layers.0.attention.wq.weight"),
        ("MTP k", "mtp.layers.0.mixer.k_proj", "mtp_layers.0.attention.wk.weight"),
        ("MTP v", "mtp.layers.0.mixer.v_proj", "mtp_layers.0.attention.wv.weight"),
        ("MTP out", "mtp.layers.0.mixer.o_proj", "mtp_layers.0.attention.wo.weight"),
        ("MTP down", "mtp.layers.0.ffn.routed_expert_down_proj", "mtp_layers.0.routed_expert_down_proj.weight"),
        ("MTP up", "mtp.layers.0.ffn.routed_expert_up_proj", "mtp_layers.0.routed_expert_up_proj.weight"),
        ("MTP shared w1", "mtp.layers.0.ffn.shared_w1", "mtp_layers.0.shared_experts.w1.weight"),
        ("MTP shared w2", "mtp.layers.0.ffn.shared_w2", "mtp_layers.0.shared_experts.w2.weight"),
    ]
    for expert in EXPERTS:
        pairs.append((f"expert {expert} w1", f"model.language_model.layers.3.ffn.experts.{expert}.w1",
                      f"layers.5.experts.{expert}.w1.weight"))
        pairs.append((f"expert {expert} w2", f"model.language_model.layers.3.ffn.experts.{expert}.w2",
                      f"layers.5.experts.{expert}.w2.weight"))
    for expert in EXPERTS[:2]:
        pairs.append((f"MTP expert {expert} w1", f"mtp.layers.0.ffn.experts.{expert}.w1",
                      f"mtp_layers.0.experts.{expert}.w1.weight"))
        pairs.append((f"MTP expert {expert} w2", f"mtp.layers.0.ffn.experts.{expert}.w2",
                      f"mtp_layers.0.experts.{expert}.w2.weight"))
    return pairs


def copy_pairs() -> list[tuple[str, str, str]]:
    return [
        ("MoE gate", "model.language_model.layers.3.ffn.gate.weight", "layers.5.gate.weight"),
        ("MoE bias", "model.language_model.layers.3.ffn.router_biases", "layers.5.router_biases"),
        ("dense norm", "model.language_model.layers.0.ffn_norm.weight", "layers.1.ffn_norm.weight"),
        ("GDP norm", "model.language_model.layers.0.attention_norm.weight", "layers.0.attention_norm.weight"),
        ("attn norm", "model.language_model.layers.3.attention_norm.weight", "layers.5.attention_norm.weight"),
        ("MTP gate", "mtp.layers.0.ffn.gate.weight", "mtp_layers.0.gate.weight"),
    ]


def shape_audit(quant_headers: dict, official_headers: dict, official_index: dict) -> list[str]:
    bad = []
    flat = {}
    for shard in quant_headers.values():
        flat.update(shard)
    for label, prefix, official_name in matrix_pairs():
        off = official_headers[official_index[official_name]][official_name]
        rows, cols = off["shape"]
        if off["dtype"] == "U8":
            cols *= 2
        tr = flat.get(prefix + ".trellis")
        suh = flat.get(prefix + ".suh")
        svh = flat.get(prefix + ".svh")
        mul1 = flat.get(prefix + ".mul1")
        if not tr or not suh or not svh or not mul1:
            bad.append(f"{label}: missing EXL3 parts for {prefix}")
            continue
        if tr["dtype"] != "I16" or tr["shape"][0] * 16 != cols or tr["shape"][1] * 16 != rows:
            bad.append(f"{label}: trellis {tr['shape']} != official [{rows},{cols}]")
        if suh["dtype"] != "F16" or suh["shape"] != [cols]:
            bad.append(f"{label}: suh {suh['shape']} != [{cols}]")
        if svh["dtype"] != "F16" or svh["shape"] != [rows]:
            bad.append(f"{label}: svh {svh['shape']} != [{rows}]")
        if mul1["dtype"] != "I32":
            bad.append(f"{label}: mul1 dtype {mul1['dtype']}")
    for label, quant_name, official_name in copy_pairs():
        q = flat.get(quant_name)
        o = official_headers[official_index[official_name]][official_name]
        if not q:
            bad.append(f"{label}: missing {quant_name}")
        elif q["shape"] != o["shape"]:
            bad.append(f"{label}: shape {q['shape']} != official {o['shape']}")
    return bad


def materialize(root: Path, downloaded: dict[str, Path]) -> None:
    fixture = json.loads(gzip.decompress((ROOT / "tests/fixtures/nano_exl3_3.12bpw_shapes.json.gz").read_bytes()))
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(fixture["config"]))
    (root / "quantization_config.json").write_text(json.dumps({
        "quant_method": "exl3", "bits": 3.12, "codebook": "mul1", "head_bits": 4,
    }))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": fixture["weight_map"]}))
    (root / "tekken.json").write_text("{}")
    for shard, tensors in fixture["shards"].items():
        header = {}
        offset = 0
        for name, meta in tensors.items():
            n = 1
            for dim in meta["shape"]:
                n *= int(dim)
            nbytes = n * DTYPE_BYTES[meta["dtype"]]
            header[name] = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
        raw = json.dumps(header, separators=(",", ":")).encode()
        path = root / shard
        with path.open("wb") as fh:
            fh.write(struct.pack("<Q", len(raw)))
            fh.write(raw)
            fh.truncate(8 + len(raw) + offset)
        with path.open("r+b") as fh:
            for name, meta in header.items():
                src = downloaded.get(name)
                if src is None:
                    continue
                fh.seek(8 + len(raw) + meta["data_offsets"][0])
                fh.write(src.read_bytes())
    nano_exl3.create_plan(root, None, pin_official=False)


class Exl3Adapter:
    name = "exl3"
    repo = REPO
    index_file = "model.safetensors.index.json"

    def __init__(self, cache: Path, contract: Path):
        self.cache = cache / "exl3"
        self.contract = contract
        self.model = cache / "exl3-model"
        self.dequant_dir = cache / "dequant"
        self.downloaded: dict[str, Path] = {}
        self.headers = {}
        self.index = {}

    def prepare(self, downloaded: dict[str, Path]) -> None:
        self.downloaded = downloaded
        if self.model.exists():
            for child in self.model.iterdir():
                if child.is_file():
                    child.unlink()
        materialize(self.model, downloaded)
        prefixes = [prefix for _, prefix, _ in matrix_pairs()]
        subprocess.run([str(self.contract), "dequant", str(self.model), str(self.dequant_dir), *prefixes], check=True)

    def dequant_matrix(self, prefix: str) -> np.ndarray:
        dest = self.dequant_dir / (prefix.replace("/", "_") + ".bf16")
        return bf16_to_f32(dest.read_bytes())

    def load_copy(self, name: str) -> np.ndarray:
        meta = self.headers[self.index[name]][name]
        raw = self.downloaded[name].read_bytes()
        if meta["dtype"] == "F16":
            return f16_to_f32(raw)
        if meta["dtype"] == "BF16":
            return bf16_to_f32(raw)
        if meta["dtype"] == "F32":
            return np.frombuffer(raw, dtype="<f4")
        raise SystemExit(f"unsupported EXL3 copy dtype {meta['dtype']} for {name}")

    def forward_weights(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w1 = self.dequant_matrix("model.language_model.layers.0.ffn.w1").reshape(12288, 3072)
        w2 = self.dequant_matrix("model.language_model.layers.0.ffn.w2").reshape(3072, 12288)
        return self.load_copy("model.language_model.layers.0.ffn_norm.weight"), w1, w2
