"""Independent FP64 oracle for original MXFP4 routed experts; device execution only on SM120."""
import argparse
import json
from pathlib import Path
import subprocess
import resource

import numpy as np
from prefix import tensors, reference, rms, sigmoid, unpack


def index(root, layer=5):
    result = {}
    for path in sorted(root.glob("consolidated-*.safetensors")):
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size))
        for name, t in header.items():
            if name.startswith(f"layers.{layer}."):
                dtype = {"BF16": "<u2", "U8": "u1", "F32": "<f4"}[t["dtype"]]
                result[name] = (path, dtype, 8 + size + t["data_offsets"][0], tuple(t["shape"]))
    return result


def load(w, name):
    path, dtype, offset, shape = w[name]
    # Keep mappings bounded; indexing all 512 experts must not retain 2048 FDs.
    return np.array(np.memmap(path, dtype, "r", offset, shape), copy=True)


def matrix(w, name, swap=False):
    packed = load(w, name)
    codes = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.uint8)
    codes[:, 0::2], codes[:, 1::2] = packed & 15, packed >> 4
    if swap:
        codes = codes.reshape(packed.shape[0], -1, 2)[:, :, ::-1].reshape(codes.shape)
    table = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
    e = load(w, name + "_scale").astype(np.int32)
    if np.any(e == 255):
        raise ValueError("nonfinite MXFP4 scale")
    return table[codes] * np.repeat(np.exp2(e - 127.), 32, axis=1)


def run(exe, checkpoint):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    limit = 64 if soft == resource.RLIM_INFINITY else min(64, soft)
    resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    sequences = [[1, 42, 42, 1001, 262143, 0, 17], [0, 42], [137, 8191, 65537]]
    command = [exe, "--experts", checkpoint]
    for args in [[], ["-1"], ["262144"], ["1a"], ["reset", "1"], ["1", "reset"]]:
        bad = subprocess.run(command + args, capture_output=True)
        if bad.returncode != 1 or bad.stdout:
            raise ValueError("invalid token accepted")
    args = []
    for seq in sequences + sequences[:1]:
        if args:
            args.append("reset")
        args.extend(map(str, seq))
    record = np.dtype([("logits", "<f4", 512), ("ids", "<i4", 10),
                       ("weights", "<f4", 10), ("latent", "<f4", 768),
                       ("experts", "<f4", (10, 8960)), ("merged", "<f4", 768),
                       ("norm", "<f4", 768), ("result", "<f4", 3072)])
    rows = np.frombuffer(subprocess.check_output(command + args), record)
    if len(rows) != sum(map(len, sequences)) + len(sequences[0]):
        raise ValueError("unexpected trace length")
    if rows[:7].tobytes() != rows[-7:].tobytes():
        raise ValueError("expert reset mismatch")
    root = Path(checkpoint)
    w, packed = tensors(root), index(root)
    down = unpack(load(packed, "layers.5.routed_expert_down_proj.weight"))
    up = unpack(load(packed, "layers.5.routed_expert_up_proj.weight"))
    norm = unpack(load(packed, "layers.5.routed_expert_norm.weight"))
    reader = sigmoid(w["layers.5.shortcut_moe_reader.read_logit"])
    pre = w["layers.5.shortcut_moe_pre_norm.weight"]
    errors = {}

    def compare(stage, actual, expected):
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError("nonfinite " + stage)
        np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4, err_msg=stage)
        errors[stage] = max(errors.get(stage, 0), float(np.max(np.abs(actual - expected))))

    pos, controls = 0, [0, 0, 0]
    for seq in sequences:
        states = np.stack(list(reference(w, seq, 6))).reshape(len(seq), 7, 3, 3072)
        for state in states:
            row = rows[pos]
            x = rms(reader @ state[5]) * pre
            logits = w["layers.5.gate.weight"] @ x
            score = sigmoid(logits)
            ids = np.argsort(-(score + w["layers.5.router_biases"]), kind="stable")[:10]
            weights = score[ids] * 3.16 / score[ids].sum()
            compare("logits", row["logits"], logits)
            np.testing.assert_array_equal(row["ids"], ids)
            compare("weights", row["weights"], weights)
            latent = down @ x
            compare("latent", row["latent"], latent)
            outputs = []
            for j, expert in enumerate(ids):
                p = f"layers.5.experts.{expert}."
                w1 = matrix(packed, p + "w1.weight")
                w2 = matrix(packed, p + "w2.weight")
                z = w1 @ latent
                a = np.maximum(16 * np.tanh(z / 16), 0)**2
                out = w2 @ a
                compare("w1", row["experts"][j, :4096], z)
                compare("activation", row["experts"][j, 4096:8192], a)
                compare("w2", row["experts"][j, 8192:], out)
                outputs.append(out)
                if j == 0:
                    wrong = matrix(packed, p + "w1.weight", swap=True) @ latent
                    controls[0] += not np.allclose(z, wrong, atol=2e-4, rtol=2e-4)
            merged = weights @ np.stack(outputs)
            normalized = rms(merged) * norm
            result = up @ normalized
            compare("merged", row["merged"], merged)
            compare("norm", row["norm"], normalized)
            compare("result", row["result"], result)
            late = down @ (rms(reader @ state[6]) * pre)
            controls[1] += not np.allclose(latent, late, atol=2e-4, rtol=2e-4)
            controls[2] += not np.allclose(result, up @ merged, atol=2e-4, rtol=2e-4)
            pos += 1
    if not all(controls):
        raise ValueError("insensitive expert controls")
    print("PASS experts", f"tokens={pos} selected={pos*10} reset=exact negative=6 fd_limit={limit}",
          f"controls={controls}", "max_abs=" + json.dumps(errors, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe")
    parser.add_argument("checkpoint")
    options = parser.parse_args()
    run(options.exe, options.checkpoint)
