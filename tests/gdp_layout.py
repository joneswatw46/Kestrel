"""Run the pinned official Householder layout helper on CPU and SM120.

This exercises real torch tensors, not synthetic metadata. It does not execute
the GDP recurrence, convolution, quantized projections, or a model forward.
"""
import argparse
import ast
import hashlib
import itertools
import json
from pathlib import Path

from gdp_dispatch import SHA256


def load_helper(path, torch):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError('upstream gdp.py digest mismatch')
    nodes = [n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef)
             and n.name == '_expand_householder_updates']
    assert len(nodes) == 1
    scope = {'torch': torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope['_expand_householder_updates']


def audit(path):
    # Check the source before importing an optional runtime or touching CUDA.
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError('upstream gdp.py digest mismatch')
    import torch
    assert torch.cuda.is_available(), 'a real CUDA runtime is required'
    assert torch.cuda.get_device_capability() == (12, 0), 'SM120 required'
    helper = load_helper(path, torch)
    cases = values = negatives = 0
    for device, dtype, tokens, updates, strided in itertools.product(
            ('cpu', 'cuda'), (torch.float32, torch.bfloat16), (1, 7),
            (1, 3), (False, True)):
        heads, dim = 24, 128
        def make(shape, offset, dt=dtype):
            n = 1
            for size in shape:
                n *= size
            # Exact small integers distinguish head, update and token ordering
            # without making BF16 rounding part of this layout experiment.
            data = (torch.arange(n, dtype=torch.int64) % 127 + offset).to(dt)
            result = data.reshape(shape).to(device)
            if strided:
                storage = torch.empty((*shape, 2), dtype=dt, device=device)
                storage[..., 0] = result
                result = storage[..., 0]
                assert not result.is_contiguous()
            return result
        args = (make((tokens, heads, dim), 1),
                make((tokens, heads, updates, dim), 2),
                make((tokens, heads, updates, dim), 3),
                make((tokens, heads), -128, torch.float32),
                make((tokens, heads, updates), 4))
        before = [x.cpu().clone() for x in args]
        q, k, v, g, beta = [x.tolist() for x in before]
        # An indexed Python oracle: no flatten/transpose operations from the
        # implementation are used to obtain the expected step ordering.
        rows = [[], [], [], [], []]
        for t in range(tokens):
            for u in range(updates):
                rows[0].append(q[t] if u == updates - 1 else [[0] * dim for _ in range(heads)])
                rows[1].append([k[t][h][u] for h in range(heads)])
                rows[2].append([v[t][h][u] for h in range(heads)])
                rows[3].append(g[t] if u == 0 else [0] * heads)
                rows[4].append([beta[t][h][u] for h in range(heads)])
        expected = [torch.tensor(r, dtype=x.dtype).unsqueeze(0)
                    for r, x in zip(rows, before)]
        actual = helper(*args)
        replay = helper(*args)
        for i, (a, e, original, saved) in enumerate(zip(actual, expected, args, before)):
            assert a.dtype == e.dtype and a.device == original.device
            assert a.shape == e.shape and torch.equal(a.cpu(), e), f'layout field {i}'
            assert torch.equal(a, replay[i]), 'replay differs'
            assert torch.equal(original.cpu(), saved), 'input modified'
            values += e.numel()
        if updates == 3:
            # Wrong head/update ordering preserves the shape and total length.
            wrong_k = args[1].reshape(1, tokens * updates, heads, dim)
            assert not torch.equal(actual[1], wrong_k), 'ordering control indistinguishable'
            first_q = actual[0].clone()
            first_q[:, 0::updates] = args[0]
            first_q[:, updates - 1::updates] = 0
            assert not torch.equal(actual[0], first_q), 'query timing control indistinguishable'
            all_decay = actual[3].clone()
            for u in range(1, updates):
                all_decay[:, u::updates] = args[3]
            assert not torch.equal(actual[3], all_decay), 'decay control indistinguishable'
            negatives += 3
        cases += 1
    torch.cuda.synchronize()
    return dict(cases=cases, values=values, negative_controls=negatives,
                replay='exact', inputs='unchanged', upstream_sha256=SHA256,
                torch=torch.__version__, torch_cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(), capability=[12, 0],
                official_helper='executed', model_forward='not_executed',
                resolved_quant_config='not_tested', numerical_acceptance='not_tested')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    args = parser.parse_args()
    print(json.dumps(audit(args.source), sort_keys=True))
