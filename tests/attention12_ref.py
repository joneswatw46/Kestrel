"""Source-12 short causal CPU prerequisite; no common-forward or CUDA claim."""
import argparse
from pathlib import Path
import numpy as np
from experts import index, load
from prefix import rms, sigmoid, unpack
from fp8_weights import scaled
from shared_fp8 import activation


class Attention12:
    def __init__(self, root, layer=12, eps=1e-6):
        self.eps = eps
        data = index(Path(root), layer)
        prefix = f'layers.{layer}.attention'
        def bf(name):
            return unpack(load(data, prefix + name))
        self.raw, self.quant = {}, {}
        for part in ('q', 'k', 'v', 'o'):
            name = prefix + '.w' + part
            raw = unpack(load(data, name + '.weight'))
            self.raw[part] = raw
            self.quant[part] = scaled(raw, load(data, name + '.qscale_weight')).astype(np.float64)
        assert [self.raw[p].shape for p in ('q', 'k', 'v', 'o')] == [(4096,3072),(256,3072),(256,3072),(3072,4096)]
        self.reader = sigmoid(bf('_connection.reader.read_logit'))
        self.norm = bf('_norm.weight')
        self.retain = 1 - .1 * sigmoid(-bf('_connection.writer.discount.retention_logit'))
        self.write = 2 * sigmoid(bf('_connection.writer.write_logit'))

    def step(self, state, keys, values, raw=False, rounding=True):
        weights = self.raw if raw else self.quant
        x = (rms(self.reader @ state, self.eps) * self.norm).astype(np.float32).astype(np.float64)
        if rounding:
            x = activation(x)
        q, k, v = [(weights[p] @ x).astype(np.float32).astype(np.float64) for p in ('q','k','v')]
        keys.append(k)
        values.append(v)
        scores = q.reshape(16,256) @ np.stack(keys).T / 16
        prob = np.exp(scores - scores.max(axis=1,keepdims=True))
        context = ((prob / prob.sum(axis=1,keepdims=True)) @ np.stack(values)).ravel().astype(np.float32).astype(np.float64)
        if rounding:
            context = activation(context)
        y = (weights['o'] @ context).astype(np.float32).astype(np.float64)
        return self.retain[:,None] * state + self.write[:,None] * y


def audit(root):
    oracle = Attention12(root)
    # Controlled primitive inputs, not residuals from the full native trunk.
    base = np.arange(3*3072,dtype=np.float64).reshape(3,3072)
    states = [np.sin(base*.013 + p*.31) * (1+p*.07) for p in range(7)]
    def run():
        keys, values = [], []
        return np.stack([oracle.step(state, keys, values) for state in states])
    expected = run()
    assert np.isfinite(expected).all() and expected.tobytes() == run().tobytes()
    controls = [0,0,0]
    histories = [([],[]) for _ in range(2)]
    for i, state in enumerate(states):
        wrong = [oracle.step(state, *histories[0], raw=True),
                 oracle.step(state, *histories[1], rounding=False),
                 oracle.step(state, [], [])]
        for j, result in enumerate(wrong):
            controls[j] += not np.allclose(expected[i], result, atol=2e-4, rtol=2e-4)
    assert all(controls), controls
    # A foreign layer's KV must not be accepted as this layer's history.
    foreign = Attention12(root,5)
    keys, values = [], []
    foreign.step(states[0], keys, values)
    contaminated = oracle.step(states[1], keys, values)
    assert not np.allclose(expected[1], contaminated, atol=2e-4, rtol=2e-4)
    print(f'PASS source12 CPU primitive positions=7 values={expected.size} reset=exact controls={controls} foreign_KV=distinct CUDA=not_tested common_forward=not_tested')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint')
    audit(parser.parse_args().checkpoint)
