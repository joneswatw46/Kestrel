"""Table-based attention oracle for composition with independent block tests."""
import numpy as np
from experts import load
from prefix import unpack
from fp8_weights import scaled
from shared_fp8 import activation


def make_attention(data):
    quant = {}
    for part in ('q', 'k', 'v', 'o'):
        name = 'layers.5.attention.w' + part
        quant[part] = scaled(unpack(load(data, name + '.weight')),
                             load(data, name + '.qscale_weight')).astype(np.float64)

    def attention(weights, x, keys, values):
        x = activation(x)
        q, k, v = [(quant[p] @ x).astype(np.float32).astype(np.float64) for p in ('q', 'k', 'v')]
        keys.append(k)
        values.append(v)
        scores = q.reshape(16, 256) @ np.stack(keys).T / 16
        probability = np.exp(scores - scores.max(axis=1, keepdims=True))
        context = ((probability / probability.sum(axis=1, keepdims=True)) @ np.stack(values)).ravel()
        return (quant['o'] @ activation(context)).astype(np.float32).astype(np.float64)

    return attention
