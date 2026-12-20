"""Execute pinned upstream Triton convolution on SM120, without model loading.

Only the update wrapper and its kernel are extracted. PDL is explicitly disabled;
this harness does not resolve vLLM's model configuration or fused GDP dispatch.
"""
import argparse
import ast
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace


SHA256 = 'eb100e4259f3a7acc0aa92fbb237ab6ad26dc1970992e70fa3a517e04a24fafb'


def load_update(path, torch):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError('upstream causal_conv1d.py digest mismatch')
    import triton
    import triton.language as tl
    names = {'_causal_conv1d_update_kernel', 'causal_conv1d_update'}
    nodes = [n for n in ast.parse(raw).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == 2
    scope = dict(torch=torch, triton=triton, tl=tl, NULL_BLOCK_ID=0,
                 current_platform=SimpleNamespace(is_arch_support_pdl=lambda: False))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope['causal_conv1d_update']


def audit(path):
    # Reject mismatched source even in environments without torch.
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA256:
        raise ValueError('upstream causal_conv1d.py digest mismatch')
    import torch
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    update = load_update(path, torch)
    cases = values = negatives = 0
    max_abs = 0.0
    for dtype, width, tokens, silu in itertools.product(
            (torch.float32, torch.bfloat16), (2, 4, 7), (1, 7), (False, True)):
        batch, dim = 2, 257  # includes masked lanes and independent sequences
        def make(shape, offset):
            n = 1
            for s in shape:
                n *= s
            return (((torch.arange(n) * 17 + offset) % 127 - 63) / 128).reshape(shape).to(dtype)
        x = make((batch, dim, tokens), 1)
        weight = make((dim, width), 2)
        initial = make((batch, dim, width - 1), 3)

        def reference(history):
            joined = torch.cat((history.double(), x.double()), dim=-1)
            rows = []
            for t in range(tokens):
                total = torch.zeros((batch, dim), dtype=torch.float64)
                for k in range(width):
                    total += joined[:, :, t + k] * weight[:, k].double()
                if silu:
                    total = total / (1 + torch.exp(-total))
                rows.append(total)
            return torch.stack(rows, dim=-1).to(dtype), joined[:, :, -(width - 1):].to(dtype)

        expected, expected_state = reference(initial)
        saved = []
        for _ in range(2):
            state = initial.cuda()
            inp = x.cuda()
            out = torch.empty_like(inp)
            result = update(inp, state, weight.cuda(), activation=silu,
                            conv_state_indices=torch.arange(batch, dtype=torch.int32, device='cuda'),
                            null_block_id=None, out=out, enable_pdl=False)
            actual = result.cpu()
            # Fixed existing local numerical threshold, including BF16 storage.
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
            assert torch.equal(state.cpu(), expected_state), 'state shift differs'
            assert torch.equal(inp.cpu(), x), 'out-of-place input modified'
            saved.append(actual)
        assert torch.equal(*saved), 'reset replay differs'
        wrong, _ = reference(torch.zeros_like(initial))
        assert not torch.allclose(wrong.float(), expected.float(), atol=2e-4, rtol=2e-4)
        wrong_order, _ = reference(initial.flip(-1)) if width > 2 else (None, None)
        if width > 2:
            assert not torch.equal(wrong_order, expected)
            negatives += 1
        negatives += 1
        max_abs = max(max_abs, (saved[0].double() - expected.double()).abs().max().item())
        values += expected.numel()
        cases += 1
    torch.cuda.synchronize()
    return dict(cases=cases, values=values, negative_controls=negatives,
                max_abs=max_abs, reset='exact', state='exact', pdl=False,
                upstream_sha256=SHA256, torch=torch.__version__,
                official_convolution='executed', model_forward='not_executed',
                resolved_quant_config='not_tested', native_prefix='not_tested')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    print(json.dumps(audit(parser.parse_args().source), sort_keys=True))
