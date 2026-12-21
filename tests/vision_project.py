"""Reference for Nano's projector boundary on the frozen wide and tall images."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from image_pixels import compute
from mixer_projection_dtype import bf16
from vision_layers import forward, layer_weights
from vision_patch import exact, normalized, reference_tensor, rgb


# Widened BF16 layer 29 output from the independent SM120 encoder validation.
ENCODED = {
    (123, 57): '7c638aa93b9cb15d555e37883cfb8edc3640f661199c22f6680786256d5f8112',
    (57, 123): '3f529f4c98c7738f5067f9cbfbfc6a00cb7e564bd6e021041de84b243d3f90d9',
}


def digest(values):
    return hashlib.sha256(values.astype('<f4').tobytes()).hexdigest()


def encode(root, pixels, history, encoded=ENCODED):
    filters = reference_tensor(root, 'patch_conv', (2048, 3, 14, 14)).reshape(2048, 588)
    scale = reference_tensor(root, 'ln_pre', (2048,))
    images = {}
    for w, h in encoded:
        width, height, _, raw = compute(pixels, w, h, 3, rgb(w, h))
        grid = height // 14, width // 14
        chw = np.frombuffer(raw, '<f4').reshape(3, grid[0], 14, grid[1], 14)
        tiles = chw.transpose(1, 3, 0, 2, 4).reshape(-1, 588)
        tokens = normalized(bf16(bf16(tiles) @ filters.T), scale, 1e-5)
        images[w, h] = grid, tokens
    for layer in range(30):
        weights = layer_weights(root, layer)
        for size, (grid, tokens) in images.items():
            rows, cols = np.indices(grid).reshape(2, -1)
            result = forward(tokens, rows, cols, weights)
            images[size] = grid, result
            history[size].append((f'layer {layer}', result))
    for size, (_, tokens) in images.items():
        assert digest(tokens) == encoded[size], size
    return images


def pack(unit, grid):
    h, w = grid
    assert h % 2 == w % 2 == 0 and unit.shape == (h * w, 2048)
    blocks = unit.reshape(h // 2, 2, w // 2, 2, 2048).transpose(0, 2, 4, 1, 3)
    packed = blocks.reshape(-1, 8192)
    # Check every tile separately with explicit top-left offsets.
    for row in range(0, h, 2):
        for col in range(0, w, 2):
            top = row * w + col
            tile = unit[[top, top + 1, top + w, top + w + 1]]
            assert np.array_equal(packed[row // 2 * (w // 2) + col // 2], tile.T.ravel())
    return packed


def tanh_gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def gelu(x):
    return bf16(tanh_gelu(x))


def compare(exe, root, history):
    order = [*ENCODED, *reversed(ENCODED)]
    request = f'{len(order)}\n'.encode() + b''.join(
        f'{w} {h}\n'.encode() + rgb(w, h) for w, h in order)
    checked = 0
    with tempfile.TemporaryFile() as out:
        subprocess.run([exe, '--project', root], input=request, stdout=out, check=True)
        out.seek(0)
        for size in order:
            for name, ref in history[size]:
                actual = np.fromfile(out, '<f4', ref.size).reshape(ref.shape)
                exact(actual, ref, (size, name), 0)
                if not name.startswith('layer '):
                    checked += ref.size
                if name == 'output':
                    print('GPU', size, name, digest(actual))
        assert not out.read(1)
    assert checked == 4 * 15 * (8192 + 8192 + 2048 + 3 * 3072)
    print(f'PASS project images=4 layers=30 vectors=60 values={checked} bitwise nonfinite=0')


def audit(pixels, root, exe=None, *, encoded=ENCODED):
    config = json.loads((root / 'params.json').read_text())
    vision = config['vision_encoder']
    assert vision['projector_gelu_tanh_approximate'] and not vision['adapter_bias']
    assert vision['add_pre_mm_projector_layer_norm'] and vision['spatial_merge_size'] == 2
    assert config['norm_eps'] == 1e-5
    history = {size: [] for size in encoded}
    images = encode(root, pixels, history, encoded)
    scale = reference_tensor(root, 'pre_mm_projector_norm', (2048,), prefix='')
    merge = reference_tensor(root, 'patch_merger.merging_layer', (2048, 8192), prefix='')
    win = reference_tensor(root, 'vision_language_adapter.w_in', (3072, 2048), prefix='')
    wout = reference_tensor(root, 'vision_language_adapter.w_out', (3072, 3072), prefix='')
    for size, (grid, tokens) in images.items():
        unit = normalized(tokens, scale, config['norm_eps'])
        packed = pack(unit, grid)
        merged = bf16(packed @ merge.T)
        hidden = bf16(merged @ win.T)
        activated = gelu(hidden)
        output = bf16(activated @ wout.T)
        assert output.shape == (grid[0] * grid[1] // 4, 3072)
        if size in ENCODED:
            assert output.shape == (15, 3072)
        history[size].extend([('norm', unit), ('packed', packed), ('merge', merged),
                              ('hidden', hidden), ('gelu', activated), ('output', output)])
        print('image', size, grid, 'vectors', len(output), 'sha256', digest(output), flush=True)

        patch_first = packed.reshape(-1, 2048, 4).transpose(0, 2, 1).reshape(-1, 8192)
        other = bf16(bf16(patch_first @ merge.T) @ win.T)
        erf = np.vectorize(math.erf, otypes=[np.float64])
        exact = 0.5 * hidden * (1 + erf(hidden / np.sqrt(2.)))
        exact_gelu = bf16(exact)
        for name, wrong in [('patch_first', gelu(other)), ('erf', exact_gelu)]:
            diff = np.abs(output - bf16(wrong @ wout.T))
            assert np.isfinite(diff).all()
            # The 1x1 fixture cannot distinguish the two activations after
            # BF16 storage. Pin the collapse and its non-collapsing neighbor.
            if name == 'erf' and size in ((1, 1), (28, 28)):
                raw = tanh_gelu(hidden)
                counts = (np.count_nonzero(raw != exact),
                          np.count_nonzero(raw.astype('<f4') != exact.astype('<f4')),
                          np.count_nonzero(activated != exact_gelu), np.count_nonzero(diff))
                expected = {(1, 1): (3072, 2131, 0, 0), (28, 28): (3072, 2258, 3, 386)}
                assert counts == expected[size], (size, counts)
                print('GELU differences FP64 FP32 BF16 projected', counts)
            else:
                assert np.count_nonzero(diff)
            print(name, 'different', np.count_nonzero(diff), 'total', output.size, 'max_abs', diff.max())
    if exe:
        assert encoded == ENCODED
        compare(exe, root, history)
    return {size: taps[-1][1] for size, taps in history.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--exe')
    args = parser.parse_args()
    audit(args.pixels, args.checkpoint, args.exe)
