"""CPU mask controls and optional SM120 comparison through the first attention residual."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from image_pixels import compute
from mixer_projection_dtype import bf16
from prefix import sigmoid
from vision_patch import FIXTURES, exact, normalized, reference_tensor, rgb, rotate


TILES = {
    (196, 112): 'a0e8402d346e5d5cf64aefecb940ccb220599c1e41dfa812a96cf17aef939091',
    (224, 112): '4fa28f8c763a0c947a9ead1d4d6f90190ab75b4f2ef268c45359e3be61a5f62a',
    (252, 112): '35edfb7fafe675b94f06720046b7a8e4208f838e136f342d519cccc76a5f761d',
}


def image(w, h):
    if (w, h) not in TILES:
        return rgb(w, h)
    n = w * h * 3
    data = (bytes(range(251)) * (n // 251 + 1))[:n]
    assert hashlib.sha256(data).hexdigest() == TILES[w, h]
    return data


def attention(q, k, v, causal=False):
    scores = (q @ k.swapaxes(1, 2)) / np.sqrt(q.shape[-1])
    if causal:
        row, col = np.triu_indices(q.shape[1], 1)
        scores[:, row, col] = -np.inf
    weights = np.exp(scores - scores.max(axis=2, keepdims=True))
    result = bf16((weights / weights.sum(axis=2, keepdims=True)) @ v)
    assert np.isfinite(result).all()
    return result


def audit(pixels, root, exe=None, ffn=False):
    filters = reference_tensor(root, 'patch_conv', (2048, 3, 14, 14)).reshape(2048, 588)
    prefix = 'transformer.layers.0.'
    scale = reference_tensor(root, 'ln_pre', (2048,))
    attn = reference_tensor(root, prefix + 'attention_norm', (2048,))
    matrices = [reference_tensor(root, prefix + 'attention.w' + x, (2048, 2048)) for x in 'qkv']

    def inputs(w, h):
        width, height, _, raw = compute(pixels, w, h, 3, image(w, h))
        rows, cols = height // 14, width // 14
        chw = np.frombuffer(raw, '<f4').reshape(3, rows, 14, cols, 14)
        patches = chw.transpose(1, 3, 0, 2, 4).reshape(-1, 588)
        tokens = normalized(bf16(bf16(patches) @ filters.T), scale, 1e-5)
        features = normalized(tokens, attn, 1e-5)
        q, k, v = [bf16(features @ m.T) for m in matrices]
        y, x = np.indices((rows, cols)).reshape(2, -1)
        heads = tuple(t.reshape(rows * cols, 16, 128).transpose(1, 0, 2)
                      for t in (rotate(q, y, x), rotate(k, y, x), v))
        return tokens, features, heads

    wide, tall = (123, 57), (57, 123)
    a, b = inputs(*wide)[2], inputs(*tall)[2]
    assert a[0].shape == b[0].shape == (16, 60, 128)
    for tag, (q, k, v), (_, other_k, other_v) in [('wide', a, b), ('tall', b, a)]:
        own = attention(q, k, v)
        causal = attention(q, k, v, causal=True)
        mixed = attention(q, np.concatenate([k, other_k], 1), np.concatenate([v, other_v], 1))
        # A causal mask still sees the whole image on its final row.
        assert np.array_equal(own[:, -1], causal[:, -1])
        for mode, wrong in [('causal', causal), ('leak', mixed)]:
            diff = np.abs(wrong - own)
            assert np.count_nonzero(diff[:, 0]) > 0
            if mode == 'leak':
                assert np.count_nonzero(diff[:, -1]) > 0
            print(tag, mode, 'different', np.count_nonzero(diff), 'total', own.size,
                  'first', np.count_nonzero(diff[:, 0]), 'last', np.count_nonzero(diff[:, -1]),
                  'max_abs', diff.max())

    if not exe:
        return
    wo = reference_tensor(root, prefix + 'attention.wo', (2048, 2048))
    if ffn:
        ffn_scale = reference_tensor(root, prefix + 'ffn_norm', (2048,))
        w1, w3 = [reference_tensor(root, prefix + 'feed_forward.w' + i, (6144, 2048))
                  for i in '13']
        w2 = reference_tensor(root, prefix + 'feed_forward.w2', (2048, 6144))
    swapped = early = 0
    seen = {}
    seen_ffn = {}
    total = repeats = wrong_skip = 0
    for order in [[*FIXTURES, tall, wide, (1, 1)], [*TILES], [wide], [tall]]:
        request = f'{len(order)}\n'.encode() + b''.join(
            f'{w} {h}\n'.encode() + image(w, h) for w, h in order)
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as blocks:
            subprocess.run([exe, '--attention', root], input=request, stdout=out, check=True)
            out.seek(0)
            if ffn:
                subprocess.run([exe, '--ffn', root], input=request, stdout=blocks, check=True)
                blocks.seek(0)
            for size in order:
                tokens, features, (q, k, v) = inputs(*size)
                n = len(tokens)
                if size in TILES:
                    assert n == size[0] * size[1] // 196
                actual = np.fromfile(out, '<f4', 3 * n * 2048).reshape(3, n, 2048)
                digest = hashlib.sha256(actual).digest()
                if size in seen:
                    assert seen[size] == digest
                    repeats += 1
                seen[size] = digest
                if ffn:
                    trace = np.fromfile(blocks, '<f4', 6 * n * 2048)
                    assert trace.size == 6 * n * 2048
                    block_digest = hashlib.sha256(trace).digest()
                    assert seen_ffn.setdefault(size, block_digest) == block_digest
                    norm, product, down, final = np.split(trace, np.array([1, 4, 5]) * n * 2048)
                    outputs = [t.reshape(n, -1) for t in (norm, product, down, final)]
                # Slice only queries. Each CPU row normalizes over all keys at once.
                for start in range(0, n, 128):
                    part = slice(start, start + 128)
                    context = attention(q[:, part], k, v).transpose(1, 0, 2).reshape(-1, 2048)
                    projected = bf16(context @ wo.T)
                    residual = bf16(tokens[part] + projected)
                    for plane, (name, ref) in enumerate([('context', context), ('wo', projected),
                                                         ('residual', residual)]):
                        exact(actual[plane, part], ref, (size, name), start)
                    wrong_skip += np.count_nonzero(residual != bf16(features[part] + projected))
                    if ffn:
                        unit = normalized(residual, ffn_scale, 1e-5)
                        gate, up = bf16(unit @ w1.T), bf16(unit @ w3.T)
                        silu = gate * sigmoid(gate)
                        gated = bf16(silu * up)
                        update = bf16(gated @ w2.T)
                        result = bf16(residual + update)
                        for tap, name, ref in zip(outputs, ('norm', 'gated', 'down', 'output'),
                                                  (unit, gated, update, result)):
                            exact(tap[part], ref, (size, 'ffn', name), start)
                        swapped += np.count_nonzero(gated != bf16(up * sigmoid(up) * gate))
                        early += np.count_nonzero(gated != bf16(bf16(silu) * up))
                total += n
                print('attention', size, n, digest.hex(), flush=True)
            assert not out.read(1)
            assert not blocks.read(1)
    assert wrong_skip and repeats == 5
    print(f'PASS attention patches={total} values={total*2048*3} bitwise nonfinite=0 '
          f'repeats={repeats} wrong_skip={wrong_skip}')
    if ffn:
        assert swapped and early
        print(f'PASS ffn patches={total} values={total*2048*6} bitwise nonfinite=0 '
              f'swapped={swapped} early={early}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--exe')
    parser.add_argument('--ffn', action='store_true')
    args = parser.parse_args()
    if args.ffn and not args.exe:
        parser.error('--ffn requires --exe')
    audit(args.pixels, args.checkpoint, args.exe, args.ffn)
