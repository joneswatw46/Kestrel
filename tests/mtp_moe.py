"""Verify the single-stream draft MoE on both complete EVD-079 histories."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from experts import index, load, matrix
from fp8_weights import scaled
from mtp_attention import WIDTHS, audit as attention, reference
from mtp_map import layout, source
from prefix import rms, sigmoid, unpack
from shared_fp8 import activation
from vision_project import digest


P = 'mtp_layers.0.'
ROW = np.dtype([('attention', '<f4', sum(WIDTHS)), ('logits', '<f4', 512),
                ('ids', '<i4', 10), ('weights', '<f4', 10), ('routed', '<f4', 3072),
                ('shared', '<f4', 3072), ('hidden', '<f4', 3072)])


def changed(x, y):
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return (~np.isclose(x, y, atol=2e-4, rtol=2e-4)).any(axis=1)


def routing(root, read, fused, residual):
    norm = read(P + 'shortcut_moe_pre_norm.weight')
    gate = read(P + 'gate.weight')
    bias = read(P + 'router_biases')

    def scores(values, weight):
        x = rms(values.astype(np.float64), 1e-5) * norm
        logits = x @ weight.T
        score = sigmoid(logits)
        ids = np.argsort(-(score + bias), kind='stable', axis=1)[:, :10]
        chosen = np.take_along_axis(score, ids, axis=1)
        return x, logits, ids, 3.16 * chosen / chosen.sum(axis=1, keepdims=True)

    x, logits, ids, weights = scores(fused, gate)
    for label, values, weight in [
            ('after', residual, gate),
            *[(f'gate{layer}', fused, unpack(load(index(root, layer), f'layers.{layer}.gate.weight')))
              for layer in (5, 12)]]:
        _, other, picks, _ = scores(values, weight)
        bad = changed(other, logits)
        reordered = (ids != picks).any(axis=1)
        assert bad.any() and reordered.any(), label
        print('control', label, 'logits', bad.sum(), 'ordered', reordered.sum(),
              'set', (np.sort(ids) != np.sort(picks)).any(axis=1).sum())
    return x, logits, ids, weights


def routed(root, read, x, ids, weights):
    tensors = source(root, layout(json.loads((root / 'params.json').read_bytes())))
    data = {name: (root / shard, 'u1', offset, shape)
            for name, (shard, dtype, shape, offset, _, _) in tensors.items() if dtype == 'U8'}
    latent = x @ read(P + 'routed_expert_down_proj.weight').T
    # Group CPU work by expert so that only one pair of matrices is needed at a time.
    outputs = np.empty((*ids.shape, 768))
    for expert in np.unique(ids):
        rows, ranks = np.where(ids == expert)
        prefix = P + f'experts.{expert}.'
        z = latent[rows] @ matrix(data, prefix + 'w1.weight').T
        a = np.maximum(16 * np.tanh(z / 16), 0)**2
        outputs[rows, ranks] = a @ matrix(data, prefix + 'w2.weight').T
    merged = np.einsum('ij,ijk->ik', weights, outputs)
    norm = rms(merged, 1e-5) * read(P + 'routed_expert_norm.weight')
    return norm @ read(P + 'routed_expert_up_proj.weight').T


def shared(read, fused, residual):
    def project(x, name):
        p = P + 'shared_experts.' + name
        w = scaled(read(p + '.weight'), read(p + '.qscale_weight'))
        return (activation(x) @ w.astype(np.float64).T).astype('<f4')

    x = rms(np.vstack([residual, fused]).astype(np.float64), 1e-5) * read(P + 'ffn_norm.weight')
    z = project(x, 'w1').astype(np.float64)
    actual, early = np.split(project(np.maximum(16 * np.tanh(z / 16), 0)**2, 'w2'), 2)
    wrong = changed(early, actual)
    assert wrong.any()
    print('control early shared', wrong.sum())
    return actual


def audit(exe, binary, root, tmp):
    read, samples, full = attention(exe, binary, root, tmp)
    assert digest(full) == '008a8ea12454381f26cae1ae2fec515e803d42b9279a0885ef221d57a173d2f7'
    a, b = [b''.join(struct.pack('<II', i, tok) + h.tobytes()
                     for i, (tok, h, _) in enumerate(group)) for group in (samples[:23], samples[23:])]

    def run(payload, count):
        raw = subprocess.check_output([exe, '--mtp-moe', root], input=payload, timeout=180)
        rows = np.frombuffer(raw, ROW)
        assert len(rows) == count
        return rows

    base = np.concatenate([run(a, 23), run(b, 23)])
    assert base['attention'].tobytes() == full.tobytes()
    assert run(a + b + a, 69).tobytes() == base.tobytes() + base[:23].tobytes()
    fused, *_, wo = reference(read, samples, 23)
    residual = fused + wo
    x, logits, ids, weights = routing(root, read, fused, residual)
    np.testing.assert_array_equal(base['ids'], ids)

    def compare(name, ref):
        actual = base[name]
        diff = np.abs(actual.astype(np.float64) - ref)
        print('draft', name, 'values', ref.size, 'max_abs', diff.max(), flush=True)
        assert not changed(actual, ref).any(), (name, np.where(changed(actual, ref))[0])

    compare('logits', logits)
    compare('weights', weights)
    branch = routed(root, read, x, ids, weights)
    compare('routed', branch)
    common = shared(read, fused, residual)
    compare('shared', common)
    hidden = rms(residual + (branch + common), 1e-5) * read('mtp_norm.weight')
    compare('hidden', hidden)
    print('PASS draft MoE rows', len(base), 'picks', ids.size, 'distinct', np.unique(ids).size,
          'reset=bitwise', hashlib.sha256(base.tobytes()).hexdigest())
    return base, a, b, run


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix')
    parser.add_argument('fp8')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        audit(args.prefix, args.fp8, args.checkpoint, Path(tmp))
