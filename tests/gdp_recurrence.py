"""Execute pinned official GDP decode and FLA recurrence on synthetic states.

This is an operator reference, not a resolved vLLM model forward or Cake test.
All source digests are checked before importing the optional CUDA runtime.
"""
import argparse
import ast
import hashlib
import itertools
import json
import os
from pathlib import Path

from gdp_dispatch import SHA256 as GDP_SHA256

RECURRENT_SHA256 = '0e9da0158383f5c15526e42e752e9b1f2d1c7e3a0d06cfd73bfa070936d1a9e2'
OP_SHA256 = '456da84fd12411cf53c96a90dd4f78f49afb454c3d51d2c524ea8e7106fe8ae5'


def checked(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'upstream {Path(path).name} digest mismatch')
    return ast.parse(raw)


def extract(tree, names, scope, path):
    nodes = [n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert len(nodes) == len(names), 'missing pinned definitions'
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)


def load_decode(paths, torch):
    trees = [checked(p, d) for p, d in zip(
        paths, (GDP_SHA256, RECURRENT_SHA256, OP_SHA256))]
    import triton
    import triton.language as tl
    assert os.environ.get('FLA_USE_FAST_OPS', '0') != '1', 'default exp branch required'
    scope = dict(torch=torch, triton=triton, tl=tl, os=os)
    # Execute the original default exp/log selection, without importing unrelated
    # gather/TMA dependencies or replacing the kernel's transcendental function.
    selection = [n for n in trees[2].body if isinstance(n, ast.If)
                 and 'FLA_USE_FAST_OPS' in ast.unparse(n.test)]
    assert len(selection) == 1
    exec(compile(ast.Module(body=selection, type_ignores=[]), str(paths[2]), 'exec'), scope)
    extract(trees[1], {'fused_recurrent_gated_delta_rule_fwd_kernel',
                      'fused_recurrent_gated_delta_rule_fwd',
                      'FusedRecurrentFunction', 'fused_recurrent_gated_delta_rule'},
            scope, paths[1])
    extract(trees[0], {'_expand_householder_updates', 'gated_delta_net_decode'},
            scope, paths[0])
    return scope['gated_delta_net_decode']


def audit(paths):
    for p, digest in zip(paths, (GDP_SHA256, RECURRENT_SHA256, OP_SHA256)):
        checked(p, digest)
    import torch
    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)
    decode = load_decode(paths, torch)
    cases = values = negatives = 0
    max_abs = 0.0
    for dim, tokens, updates in itertools.product((32, 128), (1, 7), (1, 3)):
        heads, vd, batch = 2, (33 if dim == 32 else 128), 2
        def make(shape, offset, divisor=128):
            n = 1
            for s in shape:
                n *= s
            return (((torch.arange(n) * 17 + offset) % 127 - 63) / divisor).reshape(shape)
        q = make((batch * tokens, heads, dim), 1)
        k = make((batch * tokens, heads, updates, dim), 2)
        v = make((batch * tokens, heads, updates, vd), 3)
        g = -make((batch * tokens, heads), 4).abs() - 0.125
        beta = make((batch * tokens, heads, updates), 5).abs() + 0.125
        initial = make((1 + batch * tokens, heads, vd, dim), 6, 512)
        slots = torch.arange(1, 1 + batch * tokens, dtype=torch.int32).reshape(batch, tokens)
        lengths = torch.arange(batch + 1, dtype=torch.int32) * tokens

        def reference(start, repeat_decay=False):
            outputs = []
            states = start.double().clone()
            for seq in range(batch):
                h = states[int(slots[seq, 0])].clone()
                for t in range(tokens):
                    at = seq * tokens + t
                    query = q[at].double()
                    query /= (query.square().sum(-1, keepdim=True) + 1e-6).sqrt()
                    for u in range(updates):
                        key = k[at, :, u].double()
                        key /= (key.square().sum(-1, keepdim=True) + 1e-6).sqrt()
                        if u == 0 or repeat_decay:
                            h *= g[at].double().exp()[:, None, None]
                        prediction = (h * key[:, None, :]).sum(-1)
                        delta = (v[at, :, u].double() - prediction) * beta[at, :, u].double()[:, None]
                        h += delta[:, :, None] * key[:, None, :]
                    outputs.append((h * query[:, None, :]).sum(-1) * dim ** -0.5)
                    states[int(slots[seq, t])] = h
            return torch.stack(outputs).float(), states.float()

        expected, expected_state = reference(initial)
        args = [x.cuda() for x in (q, k, v, g, beta)]
        before = [x.clone() for x in args]
        saved = []
        for _ in range(2):
            state = initial.cuda()
            actual = decode(*args, state, slots.cuda(), lengths.cuda()).cpu()
            got = state.cpu()
            for a, e in ((actual, expected), (got, expected_state)):
                torch.testing.assert_close(a, e, atol=2e-4, rtol=2e-4)
                max_abs = max(max_abs, (a - e).abs().max().item())
                values += a.numel()
            assert torch.equal(got[0], initial[0]), 'sentinel state overwritten'
            saved.append((actual, got))
        assert all(torch.equal(a, b) for a, b in zip(*saved)), 'reset not bitwise'
        assert all(torch.equal(a, b) for a, b in zip(args, before)), 'input modified'
        # Same token inputs with different starting states must be observable.
        zero_output, _ = reference(torch.zeros_like(initial))
        assert not torch.allclose(expected, zero_output, atol=2e-4, rtol=2e-4)
        zero_state = torch.zeros_like(initial).cuda()
        zero_actual = decode(*args, zero_state, slots.cuda(), lengths.cuda()).cpu()
        torch.testing.assert_close(zero_actual, zero_output, atol=2e-4, rtol=2e-4)
        negatives += 1
        if updates == 3:
            wrong, _ = reference(initial, repeat_decay=True)
            assert not torch.allclose(expected, wrong, atol=2e-4, rtol=2e-4)
            negatives += 1
        cases += 1
        print(json.dumps(dict(dim=dim, tokens=tokens, updates=updates,
                              status='passed')), flush=True)
    print(json.dumps(dict(cases=cases, compared_values=values, negatives=negatives,
                          max_abs=max_abs, torch=torch.__version__,
                          input_dtype='float32', state_dtype='float32',
                          fast_ops=False, checkpoint=False)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('gdp')
    parser.add_argument('recurrent')
    parser.add_argument('op')
    args = parser.parse_args()
    audit((args.gdp, args.recurrent, args.op))
