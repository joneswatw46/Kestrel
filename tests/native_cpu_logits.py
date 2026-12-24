"""Official Nano short-prefix logits with scaled() projections.

V1 compute is BF16 after restore. Projections keep official scaled() weights;
activations stay BF16/FP32.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from attention12_ref import Attention12
from delta7_ref import layer_weights, step
from dense_cuda import make_dense
from experts import index, load
from hybrid_map import stages
from moe7_ref import MoE7
from prefix import rms, sigmoid, unpack
from prefix_replay import dense_step


def output_weights(root):
    names = {
        "wide_residual_readout.read_logit": (3,),
        "norm.weight": (3072,),
        "output.weight": (262144, 3072),
        "tok_embeddings.weight": (262144, 3072),
    }
    weights = {}
    for path in sorted(root.glob("consolidated-*.safetensors")):
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size))
        for name in names.keys() & header.keys():
            t = header[name]
            weights[name] = np.memmap(path, "<u2", "r", 8 + size + t["data_offsets"][0], names[name])
    assert weights.keys() == names.keys()
    return weights


def forward(root, tokens, eps, dump_dir=None):
    params = json.loads((root / "params.json").read_text())
    plan = stages(params["hybrid_layer_pattern"])
    dense_layers = tuple(layer for _, kind, layer, _ in plan if kind == "-")
    dense_fp8 = make_dense(root, dense_layers)

    def dense(weights, x, layer, quant=True, rounding=True, short=False):
        return dense_fp8(weights, x, layer, quant=quant, rounding=False, short=short)

    mixers = {}
    attentions = {}
    moes = {}
    mlp_conn = {}
    for _, kind, layer, _ in plan:
        if kind == "M" and layer not in mixers:
            mixers[layer] = layer_weights(root, layer)
        elif kind == "*" and layer not in attentions:
            attentions[layer] = Attention12(root, layer, eps)
        elif kind == "E" and layer not in moes:
            moe = MoE7(root, layer, eps)
            shared = moe.shared
            moe.shared = lambda state, weights, rounding=True, _shared=shared: _shared(
                state, weights, rounding=False)
            moes[layer] = moe
        elif kind == "-" and layer not in mlp_conn:
            data = index(root, layer)
            mlp_conn[layer] = {k: unpack(load(data, k)) for k in data
                               if ".ffn_connection." in k or k.endswith(".ffn_norm.weight")}
    weights = output_weights(root)
    caches = {layer: {} for layer in mixers}
    keys = {layer: [] for layer in attentions}
    values = {layer: [] for layer in attentions}
    hidden = []
    for ti, token in enumerate(tokens):
        residual = np.tile(unpack(weights["tok_embeddings.weight"][token]), (3, 1))
        if dump_dir:
            Path(dump_dir).mkdir(parents=True, exist_ok=True)
            residual.astype(np.float32).tofile(Path(dump_dir) / f"t{ti}_emb0.f32")
        shortcut = None
        for pos, kind, layer, _ in plan:
            if kind == "M":
                shortcut = residual
                residual = step(mixers[layer], residual, caches[layer], eps)
                tag = "gdp"
            elif kind == "*":
                shortcut = residual
                residual = attentions[layer].step(residual, keys[layer], values[layer], rounding=False)
                tag = "sdsa"
            elif kind == "E":
                if dump_dir:
                    _, ids, _ = moes[layer].route(shortcut)
                    np.asarray(ids, dtype=np.int32).tofile(Path(dump_dir) / f"t{ti}_ids{layer}.i32")
                _, residual = moes[layer].step(shortcut, residual)
                shortcut = None
                tag = "moe"
            else:
                residual = dense_step(mlp_conn[layer], dense, layer, residual, eps)
                tag = "mlp"
            if dump_dir:
                residual.astype(np.float32).tofile(Path(dump_dir) / f"t{ti}_{tag}{layer}.f32")
        hidden.append(residual)
    gates = sigmoid(unpack(weights["wide_residual_readout.read_logit"]))
    norm = unpack(weights["norm.weight"])
    states = np.stack([rms(gates @ s, eps) * norm for s in hidden])
    logits = states @ unpack(weights["output.weight"]).T
    return logits.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tokens", default="1,42,42,1001")
    parser.add_argument("--engine-logits", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dump-dir", type=Path)
    args = parser.parse_args()
    params = json.loads((args.checkpoint / "params.json").read_text())
    tokens = [int(x) for x in args.tokens.split(",") if x]
    expected = forward(args.checkpoint, tokens, params["norm_eps"], args.dump_dir)
    if args.out:
        expected.tofile(args.out)
    if args.engine_logits:
        got = np.fromfile(args.engine_logits, dtype="<f4")
        # serial prompt writes every prompt row, then decoded rows if max_new > 0
        rows = got.size // expected.shape[1]
        got = got.reshape(rows, expected.shape[1])[: expected.shape[0]]
        if got.shape != expected.shape:
            raise SystemExit(f"logit shape {got.shape} != {expected.shape}")
        err = np.abs(got.astype(np.float64) - expected.astype(np.float64))
        top = np.argmax(got, axis=1) == np.argmax(expected, axis=1)
        print(f"rows={expected.shape[0]} max_abs={err.max():.9g} rms={np.sqrt((err**2).mean()):.9g} "
              f"top1={int(top.sum())}/{len(top)}")
        if not np.isfinite(got).all() or not top.all():
            raise SystemExit("native prefix logits do not match official scaled() reference")
        np.testing.assert_allclose(got, expected, atol=2e-3, rtol=2e-3)
        print("PASS native prefix vs official scaled() reference")
    else:
        print(f"wrote reference rows={expected.shape[0]} vocab={expected.shape[1]}")


if __name__ == "__main__":
    main()
