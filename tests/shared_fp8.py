"""Compose a shared FP8 reference and falsify omitted-rounding shortcuts.

FP64 dot products are an oracle; this does not validate CUDA GEMM accumulation.
"""
import argparse
from pathlib import Path
import numpy as np
from prefix import tensors, reference, rms, sigmoid, unpack
from experts import index, load
from fp8_weights import scaled
from fp8_activation import reference as dynamic


def activation(x):
    return dynamic(x.astype(np.float32).reshape(-1, 32))[1].reshape(x.shape).astype(np.float64)


def projections(data, layer=5, eps=1e-6):
    def bf(name):
        return unpack(load(data, f'layers.{layer}.' + name))
    raw = [bf(f'shared_experts.{p}.weight') for p in ('w1', 'w2')]
    quant = [scaled(x, load(data, f'layers.{layer}.shared_experts.{p}.qscale_weight')).astype(np.float64)
             for x, p in zip(raw, ('w1', 'w2'))]
    reader = sigmoid(bf('ffn_connection.reader.read_logit'))
    norm = bf('ffn_norm.weight')
    def shared(state, weights, rounding=True):
        x = (rms(reader @ state, eps) * norm).astype(np.float32).astype(np.float64)
        z = weights[0] @ (activation(x) if rounding else x)
        z = (np.maximum(16 * np.tanh(z / 16), 0)**2).astype(np.float32).astype(np.float64)
        return weights[1] @ (activation(z) if rounding else z)
    return shared, raw, quant


def audit(checkpoint):
    root = Path(checkpoint)
    w, data = tensors(root), index(root)
    shared, raw, quant = projections(data)
    controls, maximum, count = np.zeros(3, dtype=int), np.zeros(3), 0
    for seq in ([1,42,42,1001,262143,0,17], [0,42], [137,8191,65537]):
        for state in np.stack(list(reference(w, seq, 6))).reshape(len(seq), 7, 3, 3072):
            expected = shared(state[6], quant)
            variants = (shared(state[6], raw), shared(state[6], quant, False), shared(state[5], quant))
            assert np.isfinite(expected).all()
            for i, wrong in enumerate(variants):
                controls[i] += not np.allclose(expected, wrong, atol=2e-4, rtol=2e-4)
                maximum[i] = max(maximum[i], float(np.max(np.abs(expected - wrong))))
            count += 1
    assert np.all(controls == count), (controls, maximum)
    print(f'PASS shared FP8 CPU oracle positions={count} controls={controls.tolist()} max_abs_delta={maximum.tolist()} CUDA_GEMM=not_tested')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint')
    audit(p.parse_args().checkpoint)
