"""Independent source-based MoE composition; takes CPU reference residuals only."""
import numpy as np
from experts import index, load, matrix
from prefix import unpack, rms, sigmoid
from shared_fp8 import projections


class MoE7:
    def __init__(self, root, layer=7, eps=1e-6):
        self.eps = eps
        self.layer = layer
        self.data = index(root, layer)
        def bf(name):
            return unpack(load(self.data, f'layers.{layer}.' + name))
        self.read = sigmoid(bf('shortcut_moe_reader.read_logit'))
        self.pre = bf('shortcut_moe_pre_norm.weight')
        self.gate = bf('gate.weight')
        self.bias = load(self.data, f'layers.{layer}.router_biases')
        self.down, self.up = bf('routed_expert_down_proj.weight'), bf('routed_expert_up_proj.weight')
        self.norm = bf('routed_expert_norm.weight')
        self.retain = 1 - .1 * sigmoid(-bf('ffn_connection.writer.discount.retention_logit'))
        self.write = 2 * sigmoid(bf('ffn_connection.writer.write_logit'))
        self.shared, _, self.quant = projections(self.data, layer, eps)
        self.controls = [0, 0, 0]

    def route(self, state):
        x = rms(self.read @ state, self.eps) * self.pre
        scores = sigmoid(self.gate @ x)
        ids = np.argsort(-(scores + self.bias), kind='stable')[:10]
        return x, ids, scores[ids] * 3.16 / scores[ids].sum()

    def step(self, before, after):
        x, ids, weights = self.route(before)
        latent = self.down @ x
        out = []
        for expert in ids:
            p = f'layers.{self.layer}.experts.{expert}.'
            z = np.maximum(16 * np.tanh((matrix(self.data, p+'w1.weight') @ latent) / 16), 0)**2
            out.append(matrix(self.data, p+'w2.weight') @ z)
        routed = self.up @ (rms(weights @ np.stack(out), self.eps) * self.norm)
        shared = self.shared(after, self.quant)
        expected = self.retain[:, None] * after + self.write[:, None] * (shared + routed)
        early = self.retain[:, None] * after + self.write[:, None] * (self.shared(before, self.quant) + routed)
        missing = self.retain[:, None] * after + self.write[:, None] * shared
        self.controls[0] += not np.array_equal(ids, self.route(after)[1])
        self.controls[1] += not np.allclose(expected, early, atol=2e-4, rtol=2e-4)
        self.controls[2] += not np.allclose(expected, missing, atol=2e-4, rtol=2e-4)
        return shared, expected
