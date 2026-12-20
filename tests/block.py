"""FP64 composition oracle for the first attention plus MoE block."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
from prefix import tensors, reference, rms, sigmoid, unpack
from experts import index, load, matrix


def run(exe, checkpoint, fp8=False, full_fp8=False, dense_prefix=False):
    full_fp8 = full_fp8 or dense_prefix
    fp8 = fp8 or full_fp8
    command = [exe, "--prefix-fp8" if dense_prefix else "--block-fp8" if full_fp8 else "--shared-fp8" if fp8 else "--block", checkpoint]
    for args in [[], ["-1"], ["262144"], ["1a"], ["reset", "1"], ["1", "reset"], ["1"]*2049]:
        bad = subprocess.run(command + args, capture_output=True)
        if bad.returncode != 1 or bad.stdout:
            raise ValueError("invalid block input accepted")
    sequences = [[1,42,42,1001,262143,0,17], [0,42], [137,8191,65537]]
    args = []
    for seq in sequences + sequences[:1]:
        if args:
            args.append("reset")
        args.extend(map(str, seq))
    trace = np.frombuffer(subprocess.check_output(command + args), "<f4").reshape(-1, 24 + int(fp8), 3072)
    if len(trace) != 19 or trace[:7].tobytes() != trace[-7:].tobytes():
        raise ValueError("block reset mismatch")
    rows = np.concatenate((trace[:, :21], trace[:, -3:]), axis=1).reshape(-1, 8, 3, 3072)
    root = Path(checkpoint)
    w, data = tensors(root), index(root)
    attention_impl = None
    dense_impl = None
    if dense_prefix:
        from dense_cuda import make_dense
        dense_impl = make_dense(root)
    if full_fp8:
        from fp8_attention_ref import make_attention
        attention_impl = make_attention(data)
    def bf(name):
        return unpack(load(data, "layers.5." + name))
    down, up = bf("routed_expert_down_proj.weight"), bf("routed_expert_up_proj.weight")
    norm = bf("routed_expert_norm.weight")
    if fp8:
        from shared_fp8 import projections
        project, _, quant = projections(data)
    else:
        shared_up, shared_down = bf("shared_experts.w1.weight"), bf("shared_experts.w2.weight")
    sh_read, sh_norm = sigmoid(bf("ffn_connection.reader.read_logit")), bf("ffn_norm.weight")
    retain = 1 - .1 * sigmoid(-bf("ffn_connection.writer.discount.retention_logit"))
    write = 2 * sigmoid(bf("ffn_connection.writer.write_logit"))
    read, pre = sigmoid(w["layers.5.shortcut_moe_reader.read_logit"]), w["layers.5.shortcut_moe_pre_norm.weight"]
    def shared(state):
        if fp8:
            return project(state, quant)
        x = rms(sh_read @ state) * sh_norm
        z = np.maximum(16 * np.tanh((shared_up @ x) / 16), 0)**2
        return shared_down @ z
    pos, max_error, shared_error, controls = 0, 0., 0., [0, 0]
    for seq in sequences:
        states = np.stack(list(reference(w, seq, 6, attention_impl, dense_impl))).reshape(len(seq), 7, 3, 3072)
        for state in states:
            x = rms(read @ state[5]) * pre
            scores = sigmoid(w["layers.5.gate.weight"] @ x)
            ids = np.argsort(-(scores + w["layers.5.router_biases"]), kind="stable")[:10]
            weights = scores[ids] * 3.16 / scores[ids].sum()
            latent = down @ x
            out = []
            for i in ids:
                p = f"layers.5.experts.{i}."
                z = np.maximum(16 * np.tanh((matrix(data, p+"w1.weight") @ latent) / 16), 0)**2
                out.append(matrix(data, p+"w2.weight") @ z)
            routed = up @ (rms(weights @ np.stack(out)) * norm)
            sh = shared(state[6])
            if fp8:
                np.testing.assert_allclose(trace[pos, 21], sh, atol=2e-4, rtol=2e-4,
                                           err_msg=f"shared at position {pos}")
                shared_error = max(shared_error, float(np.max(np.abs(trace[pos, 21] - sh))))
            expected = retain[:, None] * state[6] + write[:, None] * (sh + routed)
            np.testing.assert_allclose(rows[pos, :7], state, atol=2e-4, rtol=2e-4)
            np.testing.assert_allclose(rows[pos, 7], expected, atol=2e-4, rtol=2e-4)
            if not np.isfinite(rows[pos]).all() or not np.isfinite(expected).all():
                raise ValueError("nonfinite block")
            late = retain[:, None] * state[6] + write[:, None] * (shared(state[5]) + routed)
            missing = retain[:, None] * state[6] + write[:, None] * sh
            controls[0] += not np.allclose(expected, late, atol=2e-4, rtol=2e-4)
            controls[1] += not np.allclose(expected, missing, atol=2e-4, rtol=2e-4)
            max_error = max(max_error, float(np.max(np.abs(rows[pos, 7] - expected))))
            pos += 1
    if not all(controls):
        raise ValueError("insensitive block controls")
    print(f"PASS block tokens={pos} values={pos*8*3*3072} reset=exact negative=7 controls={controls} max_abs={max_error:.9g}")
    if fp8:
        print(f"PASS shared FP8 values={pos*3072} max_abs={shared_error:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe")
    parser.add_argument("checkpoint")
    parser.add_argument("--shared-fp8", action="store_true")
    parser.add_argument("--block-fp8", action="store_true")
    parser.add_argument("--prefix-fp8", action="store_true")
    options = parser.parse_args()
    run(options.exe, options.checkpoint, options.shared_fp8, options.block_fp8, options.prefix_fp8)
