"""CPU controls for within-image bidirectional attention before the output projection."""
import argparse
from pathlib import Path

import numpy as np

from image_pixels import compute
from mixer_projection_dtype import bf16
from vision_patch import normalized, reference_tensor, rgb, rotate


def attention(q, k, v, causal=False):
    scores = (q @ k.swapaxes(1, 2)) / np.sqrt(q.shape[-1])
    if causal:
        row, col = np.triu_indices(q.shape[1], 1)
        scores[:, row, col] = -np.inf
    weights = np.exp(scores - scores.max(axis=2, keepdims=True))
    result = bf16((weights / weights.sum(axis=2, keepdims=True)) @ v)
    assert np.isfinite(result).all()
    return result


def audit(pixels, root):
    filters = reference_tensor(root, 'patch_conv', (2048, 3, 14, 14)).reshape(2048, 588)
    prefix = 'transformer.layers.0.'
    scale = reference_tensor(root, 'ln_pre', (2048,))
    attn = reference_tensor(root, prefix + 'attention_norm', (2048,))
    matrices = [reference_tensor(root, prefix + 'attention.w' + x, (2048, 2048)) for x in 'qkv']

    def inputs(w, h):
        width, height, _, raw = compute(pixels, w, h, 3, rgb(w, h))
        rows, cols = height // 14, width // 14
        assert rows * cols == 60
        chw = np.frombuffer(raw, '<f4').reshape(3, rows, 14, cols, 14)
        patches = chw.transpose(1, 3, 0, 2, 4).reshape(-1, 588)
        tokens = normalized(bf16(bf16(patches) @ filters.T), scale, 1e-5)
        features = normalized(tokens, attn, 1e-5)
        q, k, v = [bf16(features @ m.T) for m in matrices]
        y, x = np.indices((rows, cols)).reshape(2, -1)
        return tuple(t.reshape(60, 16, 128).transpose(1, 0, 2)
                     for t in (rotate(q, y, x), rotate(k, y, x), v))

    a, b = inputs(123, 57), inputs(57, 123)
    for tag, (q, k, v), (_, other_k, other_v) in [('wide', a, b), ('tall', b, a)]:
        own = attention(q, k, v)
        causal = attention(q, k, v, causal=True)
        mixed = attention(q, np.concatenate([k, other_k], 1), np.concatenate([v, other_v], 1))
        # A causal mask still sees the whole image on its final row.
        assert np.array_equal(own[:, -1], causal[:, -1])
        for mode, wrong in [('causal', causal), ('leak', mixed)]:
            diff = np.abs(wrong - own)
            assert np.count_nonzero(diff[:, 0]) > 0
            print(tag, mode, 'different', np.count_nonzero(diff), 'total', own.size,
                  'first', np.count_nonzero(diff[:, 0]), 'last', np.count_nonzero(diff[:, -1]),
                  'max_abs', diff.max())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.pixels, args.checkpoint)
