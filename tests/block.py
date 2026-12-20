"""FP64 composition oracle for the first attention plus MoE block."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
from prefix import tensors, reference, rms, sigmoid, unpack
from experts import index, load, matrix


def boundary_detail(position, oracle, expected, captured, stages):
    """Report discontinuities without changing the cumulative acceptance oracle."""
    import json
    from shared_fp8 import activation
    from fp8_activation import reference as dynamic
    for name, cpu, gpu in stages:
        stored = cpu.astype(np.float32)
        different = stored.view(np.uint32) != gpu.astype(np.float32).view(np.uint32)
        print('STORAGE ' + json.dumps(dict(position=position, stage=name,
              different_fp32_values=int(different.sum()),
              max_abs=float(np.max(np.abs(cpu-gpu))))), flush=True)
    variants = [expected, expected.astype(np.float32).astype(np.float64), captured]
    inputs = [(rms(oracle.reader @ s) * oracle.norm).astype(np.float32) for s in variants]
    rounded = [activation(x) for x in inputs]
    changed = np.flatnonzero(rounded[0] != rounded[2])
    scales = [dynamic(x.reshape(-1, 32))[0].ravel() for x in inputs]
    print('BOUNDARY_DETAIL ' + json.dumps(dict(position=position,
          storage_only_changes=int(np.count_nonzero(rounded[0] != rounded[1])),
          captured_changes=len(changed))), flush=True)
    for i in changed:
        print('COORD ' + json.dumps(dict(position=position, coordinate=int(i), group=int(i//32),
              input=[float(x[i]) for x in inputs], scale=[float(s[i//32]) for s in scales],
              rounded=[float(x[i]) for x in rounded])), flush=True)


def run(exe, checkpoint, fp8=False, full_fp8=False, dense_prefix=False, delta7=False, block7=False, delta9=False, block9=False, delta11=False, attention12=False):
    delta11 = delta11 or attention12
    block9 = block9 or delta11
    delta9 = delta9 or block9
    block7 = block7 or delta9
    delta7 = delta7 or block7
    dense_prefix = dense_prefix or delta7
    full_fp8 = full_fp8 or dense_prefix
    fp8 = fp8 or full_fp8
    command = [exe, "--attention12" if attention12 else "--delta11" if delta11 else "--block9" if block9 else "--delta9" if delta9 else "--block7" if block7 else "--delta7" if delta7 else "--prefix-fp8" if dense_prefix else "--block-fp8" if full_fp8 else "--shared-fp8" if fp8 else "--block", checkpoint]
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
    trace = np.frombuffer(subprocess.check_output(command + args), "<f4").reshape(-1, 24 + int(fp8) + 3*int(delta7) + 4*int(block7) + 3*int(delta9) + 4*int(block9) + 3*int(delta11) + 3*int(attention12), 3072)
    if len(trace) != 19 or trace[:7].tobytes() != trace[-7:].tobytes():
        raise ValueError("block reset mismatch")
    if attention12:
        attention12_trace = trace[:, -3:]
        trace = trace[:, :-3]
    if delta11:
        delta11_trace = trace[:, -3:]
        trace = trace[:, :-3]
    if block9:
        shared9_trace, block9_trace = trace[:, -4], trace[:, -3:]
        trace = trace[:, :-4]
    if delta9:
        delta9_trace = trace[:, -3:]
        trace = trace[:, :-3]
    if block7:
        shared7_trace, block7_trace = trace[:, -4], trace[:, -3:]
        trace = trace[:, :-4]
    delta_trace = trace[:, -3:] if delta7 else None
    if delta7:
        trace = trace[:, :-3]
    rows = np.concatenate((trace[:, :21], trace[:, -3:]), axis=1).reshape(-1, 8, 3, 3072)
    root = Path(checkpoint)
    if attention12:
        from attention12_ref import Attention12
        att12, att5 = Attention12(root), Attention12(root, 5)
    attention12_error, attention12_controls = 0., [0, 0, 0, 0]
    w, data = tensors(root), index(root)
    if block7:
        from moe7_ref import MoE7
        moe7 = MoE7(root)
    if block9:
        moe9 = MoE7(root, 9)
    block9_error, shared9_error = 0., 0.
    block7_error, shared7_error = 0., 0.
    if delta7:
        from delta7_ref import layer_weights, step
        dw = layer_weights(root)
    if delta9:
        dw9 = layer_weights(root, 9)
    if delta11:
        dw11 = layer_weights(root, 11)
    delta11_error, delta11_controls = 0., [0, 0]
    delta9_error, delta9_controls = 0., [0, 0]
    delta_error, delta_controls = 0., [0, 0]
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
        keys12, values12, keys5, values5 = [], [], [], []
        raw12, round12 = ([], []), ([], [])
        delta_cache = {}
        delta9_cache = {}
        delta11_cache = {}
        states = np.stack(list(reference(w, seq, 6, attention_impl, dense_impl))).reshape(len(seq), 7, 3, 3072)
        for state in states:
            if attention12:
                att5.step(state[5], keys5, values5)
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
            if delta7:
                after = step(dw, expected, delta_cache)
                np.testing.assert_allclose(delta_trace[pos], after, atol=2e-4, rtol=2e-4,
                                           err_msg=f"DeltaProduct7 at position {pos}")
                assert np.isfinite(after).all() and np.isfinite(delta_trace[pos]).all()
                delta_error = max(delta_error, float(np.max(np.abs(delta_trace[pos] - after))))
                delta_controls[0] += not np.allclose(after, step(dw, expected, {}), atol=2e-4, rtol=2e-4)
                delta_controls[1] += not np.allclose(after, expected, atol=2e-4, rtol=2e-4)
                if block7:
                    sh7, final7 = moe7.step(expected, after)
                    np.testing.assert_allclose(shared7_trace[pos], sh7, atol=2e-4, rtol=2e-4,
                                               err_msg=f"shared7 at position {pos}")
                    np.testing.assert_allclose(block7_trace[pos], final7, atol=2e-4, rtol=2e-4,
                                               err_msg=f"block7 at position {pos}")
                    assert np.isfinite(final7).all() and np.isfinite(block7_trace[pos]).all()
                    block7_error = max(block7_error, float(np.max(np.abs(block7_trace[pos] - final7))))
                    shared7_error = max(shared7_error, float(np.max(np.abs(shared7_trace[pos] - sh7))))
                    if delta9:
                        after9 = step(dw9, final7, delta9_cache)
                        np.testing.assert_allclose(delta9_trace[pos], after9, atol=2e-4, rtol=2e-4,
                                                   err_msg=f"DeltaProduct9 at position {pos}")
                        assert np.isfinite(after9).all() and np.isfinite(delta9_trace[pos]).all()
                        delta9_error = max(delta9_error, float(np.max(np.abs(delta9_trace[pos] - after9))))
                        delta9_controls[0] += not np.allclose(after9, step(dw9, final7, {}), atol=2e-4, rtol=2e-4)
                        delta9_controls[1] += not np.allclose(after9, final7, atol=2e-4, rtol=2e-4)
                        if block9:
                            sh9, final9 = moe9.step(final7, after9)
                            np.testing.assert_allclose(shared9_trace[pos], sh9, atol=2e-4, rtol=2e-4,
                                                       err_msg=f"shared9 at position {pos}")
                            np.testing.assert_allclose(block9_trace[pos], final9, atol=2e-4, rtol=2e-4,
                                                       err_msg=f"block9 at position {pos}")
                            assert np.isfinite(final9).all() and np.isfinite(block9_trace[pos]).all()
                            block9_error = max(block9_error, float(np.max(np.abs(block9_trace[pos] - final9))))
                            shared9_error = max(shared9_error, float(np.max(np.abs(shared9_trace[pos] - sh9))))
                            if delta11:
                                after11 = step(dw11, final9, delta11_cache)
                                np.testing.assert_allclose(delta11_trace[pos], after11, atol=2e-4, rtol=2e-4,
                                                           err_msg=f"DeltaProduct11 at position {pos}")
                                assert np.isfinite(after11).all() and np.isfinite(delta11_trace[pos]).all()
                                delta11_error = max(delta11_error, float(np.max(np.abs(delta11_trace[pos] - after11))))
                                delta11_controls[0] += not np.allclose(after11, step(dw11, final9, {}), atol=2e-4, rtol=2e-4)
                                delta11_controls[1] += not np.allclose(after11, final9, atol=2e-4, rtol=2e-4)
                                if attention12:
                                    from shared_fp8 import activation
                                    captured = delta11_trace[pos].astype(np.float64)
                                    cpu_x = (rms(att12.reader @ after11) * att12.norm).astype(np.float32)
                                    captured_x = (rms(att12.reader @ captured) * att12.norm).astype(np.float32)
                                    quant_changes = np.count_nonzero(activation(cpu_x) != activation(captured_x))
                                    print(f"BOUNDARY attention12 position={pos} upstream_max_abs={np.max(np.abs(captured-after11)):.9g} rounded_input_changes={quant_changes}", flush=True)
                                    boundary_detail(pos, att12, after11, captured,
                                        [(f'prefix{i}', state[i], rows[pos, i]) for i in range(7)] +
                                        [('block5', expected, rows[pos, 7]),
                                         ('delta7', after, delta_trace[pos]),
                                         ('block7', final7, block7_trace[pos]),
                                         ('delta9', after9, delta9_trace[pos]),
                                         ('block9', final9, block9_trace[pos]),
                                         ('delta11', after11, delta11_trace[pos])])
                                    final12 = att12.step(after11, keys12, values12)
                                    np.testing.assert_allclose(attention12_trace[pos], final12, atol=2e-4, rtol=2e-4,
                                                               err_msg=f"attention12 at position {pos}")
                                    assert np.isfinite(final12).all() and np.isfinite(attention12_trace[pos]).all()
                                    attention12_error = max(attention12_error, float(np.max(np.abs(attention12_trace[pos] - final12))))
                                    wrong = [att12.step(after11, *raw12, raw=True),
                                             att12.step(after11, *round12, rounding=False),
                                             att12.step(after11, [], []),
                                             att12.step(after11, keys5[:-1].copy(), values5[:-1].copy())]
                                    for j, result in enumerate(wrong):
                                        attention12_controls[j] += not np.allclose(final12, result, atol=2e-4, rtol=2e-4)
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
    if delta7:
        assert all(delta_controls)
        print(f"PASS DeltaProduct7 values={pos*3*3072} reset=exact controls={delta_controls} max_abs={delta_error:.9g}")
    if block7:
        assert all(moe7.controls), moe7.controls
        print(f"PASS block7 values={pos*3*3072} shared_values={pos*3072} reset=exact controls={moe7.controls} max_abs={block7_error:.9g} shared_max_abs={shared7_error:.9g}")
    if delta9:
        assert delta9_controls == [9, 12], delta9_controls
        print(f"PASS DeltaProduct9 values={pos*3*3072} reset=exact controls={delta9_controls} max_abs={delta9_error:.9g}")
    if block9:
        assert all(moe9.controls), moe9.controls
        print(f"PASS block9 values={pos*3*3072} shared_values={pos*3072} reset=exact controls={moe9.controls} max_abs={block9_error:.9g} shared_max_abs={shared9_error:.9g}")
    if delta11:
        assert delta11_controls == [9, 12], delta11_controls
        print(f"PASS DeltaProduct11 values={pos*3*3072} reset=exact controls={delta11_controls} max_abs={delta11_error:.9g}")
    if attention12:
        assert all(attention12_controls), attention12_controls
        print(f"PASS attention12 values={pos*3*3072} reset=exact controls={attention12_controls} max_abs={attention12_error:.9g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe")
    parser.add_argument("checkpoint")
    parser.add_argument("--shared-fp8", action="store_true")
    parser.add_argument("--block-fp8", action="store_true")
    parser.add_argument("--prefix-fp8", action="store_true")
    parser.add_argument("--delta7", action="store_true")
    parser.add_argument("--block7", action="store_true")
    parser.add_argument("--delta9", action="store_true")
    parser.add_argument("--block9", action="store_true")
    parser.add_argument("--delta11", action="store_true")
    parser.add_argument("--attention12", action="store_true")
    options = parser.parse_args()
    run(options.exe, options.checkpoint, options.shared_fp8, options.block_fp8, options.prefix_fp8, options.delta7, options.block7, options.delta9, options.block9, options.delta11, options.attention12)
