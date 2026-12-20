"""Offline CPU reference for the SM120 text prefix. Use only the verified official snapshot."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np


def tensors(root):
    result = {}
    for path in sorted(root.glob("consolidated-*.safetensors")):
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size))
        for name, t in header.items():
            if name == "layers.5.router_biases":
                result[name] = np.memmap(path, "<f4", "r", 8 + size + t["data_offsets"][0],
                                         tuple(t["shape"])).astype(np.float64)
                continue
            if t.get("dtype") != "BF16":
                continue
            if name != "tok_embeddings.weight" and not name.startswith(
                    tuple(f"layers.{i}." for i in range(5)) +
                    ("layers.5.attention", "layers.5.shortcut_moe_", "layers.5.gate.")):
                continue
            view = np.memmap(path, "<u2", "r", 8 + size + t["data_offsets"][0],
                             tuple(t["shape"]))
            result[name] = view if name == "tok_embeddings.weight" else unpack(view)
    return result


def unpack(x):
    return (x.astype("<u4") << 16).view("<f4").astype(np.float64)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def unit(x):
    return x / np.sqrt((x*x).sum(axis=-1, keepdims=True) + 1e-6)


def rms(x, eps=1e-6):
    return x / np.sqrt((x*x).mean(axis=-1, keepdims=True) + eps)


def mixer(weights, x, cache, eps=1e-6):
    def proj(name):
        return weights["w" + name + ".weight"] @ x

    def causal(name):
        row = proj(name)
        history = cache.setdefault(name, np.zeros((len(row), 4)))
        history[:, :-1] = history[:, 1:].copy()
        history[:, -1] = row
        z = (history * weights[name + "_conv1d.weight"]).sum(axis=1)
        return z * sigmoid(z)

    q = unit(causal("q").reshape(24, 128))
    k = unit(causal("k").reshape(24, 3, 128))
    v = causal("v").reshape(24, 3, 64)
    b = sigmoid(proj("_beta")).reshape(24, 3)
    t = np.logaddexp(0, proj("_decay") + weights["decay.dt_bias"])
    decay = np.exp(-np.exp(weights["decay.A_log"]) * t)
    # CPU stores the transpose of the device state.
    s = cache.setdefault("state", np.zeros((24, 128, 64)))
    s *= decay[:, None, None]
    for j in range(3):
        key = k[:, j, :]
        error = v[:, j, :] - np.einsum("hi,hij->hj", key, s)
        s += np.einsum("h,hi,hj->hij", b[:, j], key, error)
    y = np.einsum("hi,hij->hj", q, s) / np.sqrt(128)
    gate = proj("o_gate").reshape(24, 64)
    return weights["wo.weight"] @ (rms(y * gate * sigmoid(gate), eps).ravel()
                                    * weights["o_norm.weight"])


def attention(weights, x, keys, values):
    def projection(name):
        return weights["layers.5.attention.w" + name + ".weight"] @ x

    keys.append(projection("k"))
    values.append(projection("v"))
    scores = projection("q").reshape(16, 256) @ np.stack(keys).T / np.sqrt(256)
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    context = (p / p.sum(axis=1, keepdims=True)) @ np.stack(values)
    return weights["layers.5.attention.wo.weight"] @ context.ravel()


def reference(w, tokens, depth, attention_impl=None, dense_impl=None):
    caches = [{} for _ in range(5)]
    keys, values = [], []
    for token in tokens:
        residual = np.tile(unpack(w["tok_embeddings.weight"][token]), (3, 1))
        yield residual.copy()
        for layer in range(depth):
            p = f"layers.{layer}." + ("ffn" if layer in (1, 3) else "attention")
            port = p + "_connection."
            gates = sigmoid(w[port + "reader.read_logit"])
            x = rms(gates @ residual) * w[p + "_norm.weight"]
            if layer == 5:
                y = (attention_impl or attention)(w, x, keys, values)
            elif layer % 2 == 0:
                block = {k[len(p)+1:]: v for k, v in w.items() if k.startswith(p + ".")}
                y = mixer(block, x, caches[layer])
            elif dense_impl:
                y = dense_impl(w, x, layer)
            else:
                a = w[p + ".ffn.w1.weight"] @ x
                z = np.maximum(16 * np.tanh(a / 16), 0)
                y = w[p + ".ffn.w2.weight"] @ (z*z)
            retain = 1 - 0.1 * sigmoid(-w[port + "writer.discount.retention_logit"])
            update = 2 * sigmoid(w[port + "writer.write_logit"])
            residual = retain[:, None] * residual + update[:, None] * y
            yield residual


def routing(exe, checkpoint):
    tokens = [1, 42, 42, 1001, 262143, 0, 17]
    ids = list(map(str, tokens))
    raw = subprocess.check_output([exe, "--route", checkpoint, *ids, "reset", *ids])
    record = np.dtype([("logits", "<f4", 512), ("ids", "<i4", 10), ("weights", "<f4", 10)])
    rows = np.frombuffer(raw, record).reshape(2, len(tokens))
    if rows[0].tobytes() != rows[1].tobytes():
        raise ValueError("routing reset mismatch")
    w = tensors(Path(checkpoint))
    layers = np.stack(list(reference(w, tokens, 6))).reshape(len(tokens), 7, 3, 3072)
    read = sigmoid(w["layers.5.shortcut_moe_reader.read_logit"])
    norm = w["layers.5.shortcut_moe_pre_norm.weight"]
    bias = w["layers.5.router_biases"]
    gate = w["layers.5.gate.weight"]

    def logits(state):
        return (rms(read @ state) * norm) @ gate.T

    def select(scores):
        return np.argsort(-scores, axis=1, kind="stable")[:, :10]

    expected = logits(layers[:, 5])
    score = sigmoid(expected)
    chosen = select(score + bias)
    weights = np.take_along_axis(score, chosen, axis=1)
    weights *= 3.16 / weights.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(rows[0]["logits"], expected, atol=2e-4, rtol=2e-4)
    np.testing.assert_array_equal(rows[0]["ids"], chosen)
    np.testing.assert_allclose(rows[0]["weights"], weights, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(rows[0]["weights"].sum(axis=1), 3.16, atol=1e-6)
    late = select(sigmoid(logits(layers[:, 6])) + bias)
    changed = np.count_nonzero(np.any(chosen != late, axis=1))
    unbiased = np.count_nonzero(np.any(chosen != select(score), axis=1))
    if not changed or not unbiased:
        raise ValueError("routing controls did not distinguish input or bias")
    print(f"PASS route top10={chosen.size} late_changes={changed} bias_changes={unbiased}",
          f"max_logit_error={np.max(np.abs(rows[0]['logits'] - expected)):.9g}",
          f"max_weight_error={np.max(np.abs(rows[0]['weights'] - weights)):.9g}")


def boundary(exe, checkpoint):
    ids = [str((i * 137 + 42) % 262144) for i in range(2048)]
    size = 7 * 3 * 3072 * 4
    command = [exe, "--attention", checkpoint] + ids + ["reset"] + ids[:2]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        first = proc.stdout.read(2 * size)
        for i in range(2, len(ids)):
            if len(proc.stdout.read(size)) != size:
                raise ValueError(f"missing attention trace at {i}")
        replay = proc.stdout.read()
        if proc.wait() or len(first) != 2 * size or first != replay:
            raise ValueError("2048 position reset failed")
    print("PASS 2048 positions and two-row replay")


def main(exe, checkpoint, with_attention):
    depth = 6 if with_attention else 5
    command = [exe] + (["--attention"] if with_attention else []) + [checkpoint]
    if with_attention:
        bad = subprocess.run(command + ["1"] * 2049, capture_output=True)
        if bad.returncode != 1 or bad.stdout or b"at most 2048" not in bad.stderr:
            raise RuntimeError("missing short-context guard")
    for args in [[], ["-1"], ["262144"], ["1a"], ["reset", "1"], ["1", "reset"]]:
        bad = subprocess.run(command + args, capture_output=True)
        if bad.returncode != 1 or bad.stdout or not any(
                e in bad.stderr for e in (b"usage:", b"invalid token", b"empty sequence")):
            raise RuntimeError(f"unexpected rejection result for {args}")
    tokens = [1, 42, 42, 1001, 262143, 0, 17]
    ids = list(map(str, tokens))
    # The extra pair is a control. Its second token has the same ID but
    # different history than position 1 of the original sequence.
    raw = subprocess.check_output(command + ids + ["reset", "0", "42", "reset"] + ids)
    trace = np.frombuffer(raw, "<f4").reshape(2 * len(ids) + 2, depth + 1, 3, 3072)
    values = np.stack([trace[:len(ids)], trace[-len(ids):]])
    np.testing.assert_array_equal(values[0].view("<u4"), values[1].view("<u4"))
    control = trace[len(ids):len(ids)+2]
    np.testing.assert_array_equal(control[1, 0], values[0, 1, 0])
    if not np.isfinite(values).all():
        raise ValueError("nonfinite device output")
    w = tensors(Path(checkpoint))
    alternate = np.stack(list(reference(w, [0, 42], depth))).reshape(control.shape)
    np.testing.assert_allclose(control, alternate, atol=2e-4, rtol=2e-4)
    difference = np.abs(control[1, 1] - values[0, 1, 1])
    if np.allclose(control[1, 1], values[0, 1, 1], atol=2e-4, rtol=2e-4):
        raise ValueError("equal-length prefix collision")
    print(f"history-control max_abs={difference.max():.9g} alternate={alternate.size}")
    expected = np.stack(list(reference(w, tokens, depth))).reshape(values[0].shape)
    if not np.isfinite(expected).all():
        raise ValueError("nonfinite reference output")
    np.testing.assert_array_equal(values[0, :, 0], expected[:, 0])
    for layer in range(1, depth + 1):
        actual, target = values[0, :, layer], expected[:, layer]
        error = np.abs(actual - target)
        print(f"layer={layer-1} max_abs={error.max():.9g} rms={np.sqrt((error**2).mean()):.9g}")
        np.testing.assert_allclose(actual, target, atol=2e-4, rtol=2e-4)
    # Same token, different prefix. Missing history must not pass unnoticed.
    if np.allclose(values[0, 1, 1], values[0, 2, 1], atol=2e-4, rtol=2e-4):
        raise ValueError("insensitive recurrence fixture")
    print(f"PASS tokens={len(ids)} values={expected.size} reset=exact negative=6")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe")
    parser.add_argument("checkpoint")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--attention", action="store_true")
    modes.add_argument("--boundary", action="store_true")
    modes.add_argument("--route", action="store_true")
    options = parser.parse_args()
    if options.route:
        routing(options.exe, options.checkpoint)
    elif options.boundary:
        boundary(options.exe, options.checkpoint)
    else:
        main(options.exe, options.checkpoint, options.attention)
