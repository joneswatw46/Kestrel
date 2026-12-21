"""Check every vision layer against independent CPU state, including reordered images."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from image_pixels import compute
from mixer_projection_dtype import bf16
from prefix import sigmoid
from vision_attention import TILES, attention, image
from vision_patch import FIXTURES, exact, normalized, reference_tensor, rotate


def layer_weights(root, index):
    prefix = f'transformer.layers.{index}.'
    shapes = {'attention_norm': (2048,), 'ffn_norm': (2048,),
              'feed_forward.w1': (6144, 2048), 'feed_forward.w3': (6144, 2048),
              'feed_forward.w2': (2048, 6144)}
    shapes.update({'attention.w' + name: (2048, 2048) for name in 'qkvo'})
    return {key: reference_tensor(root, prefix + key, shape) for key, shape in shapes.items()}


def forward(tokens, rows, cols, weights):
    features = normalized(tokens, weights['attention_norm'], 1e-5)
    q, k, v = [bf16(features @ weights['attention.w' + x].T) for x in 'qkv']
    n = len(tokens)
    queries, keys, values = [p.reshape(n, 16, 128).transpose(1, 0, 2)
                             for p in (rotate(q, rows, cols), rotate(k, rows, cols), v)]
    result = np.empty_like(tokens)
    for start in range(0, n, 128):
        part = slice(start, start + 128)
        context = attention(queries[:, part], keys, values).transpose(1, 0, 2).reshape(-1, 2048)
        skip = bf16(tokens[part] + bf16(context @ weights['attention.wo'].T))
        unit = normalized(skip, weights['ffn_norm'], 1e-5)
        gate, up = [bf16(unit @ weights['feed_forward.w' + x].T) for x in '13']
        product = bf16(gate * sigmoid(gate) * up)
        result[part] = bf16(skip + bf16(product @ weights['feed_forward.w2'].T))
    return result


def audit(exe, pixels, root):
    filters = reference_tensor(root, 'patch_conv', (2048, 3, 14, 14)).reshape(2048, 588)
    scale = reference_tensor(root, 'ln_pre', (2048,))
    wide, tall = (123, 57), (57, 123)
    orders = [[*FIXTURES, tall, wide, (1, 1)], [*TILES], [wide], [tall]]
    seen = {}
    total = repeated = wrong_layer = 0
    for order in orders:
        request = f'{len(order)}\n'.encode() + b''.join(
            f'{w} {h}\n'.encode() + image(w, h) for w, h in order)
        with tempfile.TemporaryFile() as out:
            subprocess.run([exe, '--layers', root], input=request, stdout=out, check=True)
            out.seek(0)
            for w, h in order:
                width, height, _, raw = compute(pixels, w, h, 3, image(w, h))
                grid = height // 14, width // 14
                rows, cols = np.indices(grid).reshape(2, -1)
                chw = np.frombuffer(raw, '<f4').reshape(3, grid[0], 14, grid[1], 14)
                tiles = chw.transpose(1, 3, 0, 2, 4).reshape(-1, 588)
                tokens = normalized(bf16(bf16(tiles) @ filters.T), scale, 1e-5)
                n = len(tokens)
                for layer in range(30):
                    actual = np.fromfile(out, '<f4', n * 2048).reshape(n, 2048)
                    result = forward(tokens, rows, cols, layer_weights(root, layer))
                    exact(actual, result, (w, h, layer), 0)
                    if layer == 1 and (w, h) == wide:
                        stale = forward(tokens, rows, cols, layer_weights(root, 0))
                        wrong_layer += np.count_nonzero(result != stale)
                    key = (w, h, layer)
                    digest = hashlib.sha256(actual).digest()
                    if key in seen:
                        assert seen[key] == digest
                        repeated += 1
                    seen[key] = digest
                    tokens = result
                    if n == 12100 or layer == 29:
                        print('layer', w, h, n, layer, digest.hex(), flush=True)
                total += n
            assert not out.read(1)
    assert total == 12856 and repeated == 150 and wrong_layer > 0
    print(f'PASS layers=30 patches={total} values={total*2048*30} bitwise nonfinite=0 '
          f'repeated={repeated} wrong_layer={wrong_layer}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.exe, args.pixels, args.checkpoint)
