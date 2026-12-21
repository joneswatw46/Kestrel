"""Check SM120 patch projection against a raw-header, CPU FP64 reference."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from image_pixels import compute
from mixer_projection_dtype import bf16
from prefix import unpack


FIXTURES = {
    (1, 1): 'ae4b3280e56e2faf83f414a6e3dabe9d5fbe18976544c05fed121accb85b53fc',
    (28, 28): 'ff85fde19222c9c8fafbd6d2d5358f2878a8ffbdb1036596165d0c417b3e4773',
    (123, 57): '950214d22aa45b66a556ec563de49a963146be8f4a3df2e84dfebc4907ce3071',
    (57, 123): '950214d22aa45b66a556ec563de49a963146be8f4a3df2e84dfebc4907ce3071',
    (1540, 1540): 'fdf497bacdd958e43483877629bd3dd80d79b801e10769856943245950363baf',
}


def rgb(w, h):
    n = 3 * w * h
    if (w, h) == (28, 28):
        data = bytearray(n)
        data[3 * (2 * w + 9)] = 255
    else:
        data = (bytes(range(251)) * (n // 251 + 1))[:n]
    assert hashlib.sha256(data).hexdigest() == FIXTURES[w, h]
    return bytes(data)


def reference_tensor(root, name, shape, *, prefix='vision_encoder.'):
    path = root / 'consolidated-00003-of-00004.safetensors'
    with path.open('rb') as f:
        size = int.from_bytes(f.read(8), 'little')
        t = json.loads(f.read(size))[prefix + name + '.weight']
    assert t['dtype'] == 'BF16' and t['shape'] == list(shape)
    view = np.memmap(path, '<u2', 'r', 8 + size + t['data_offsets'][0], shape)
    return unpack(view)


def normalized(projected, scale, epsilon, before=True):
    mean = (projected * projected).mean(axis=-1, keepdims=True).astype('<f4')
    inv = np.float32(1) / np.sqrt(mean + np.float32(epsilon))
    unit = projected.astype('<f4') * inv
    return bf16((bf16(unit) if before else unit) * scale)


def exact(actual, expected, label, begin):
    bad = ~np.isfinite(actual) | (actual.view('<u4') != expected.astype('<f4').view('<u4'))
    if bad.any():
        r, c = np.argwhere(bad)[0]
        raise AssertionError((label, begin + r, c, actual[r, c], expected[r, c]))


def rotate(values, rows, cols, contiguous=False):
    freq = 1. / (10000. ** (np.arange(0, 128, 2, dtype=np.float64) / 128.))
    vertical, horizontal = np.split(freq, 2) if contiguous else (freq[::2], freq[1::2])
    phase = np.concatenate([np.outer(rows, vertical), np.outer(cols, horizontal)], axis=1)
    c = np.cos(phase).astype('<f4')[:, None, :]
    s = np.sin(phase).astype('<f4')[:, None, :]
    pairs = values.astype('<f4').reshape(-1, 16, 64, 2)
    x, y = pairs[..., 0], pairs[..., 1]
    rotated = np.stack([x * c - y * s, x * s + y * c], axis=-1)
    return bf16(rotated.reshape(-1, 2048))


def audit(exe, pixels, root):
    weights = reference_tensor(root, 'patch_conv', (2048, 3, 14, 14)).reshape(2048, 588)
    scale = reference_tensor(root, 'ln_pre', (2048,))
    layer = 'transformer.layers.0.'
    attn_scale = reference_tensor(root, layer + 'attention_norm', (2048,))
    matrices = [reference_tensor(root, layer + 'attention.w' + k, (2048, 2048)) for k in 'qkv']
    order = [*FIXTURES, (57, 123), (123, 57), (1, 1)]
    request = f'{len(order)}\n'.encode() + b''.join(
        f'{w} {h}\n'.encode() + rgb(w, h) for w, h in order)
    for bad in [b'0\n', b'9\n', b'1\n1541 1\n', b'2\n1 1\nabc1 1\nxy']:
        p = subprocess.run([exe, root], input=bad, capture_output=True)
        assert p.returncode == 2 and not p.stdout
    raw = subprocess.check_output([exe, root], input=request)
    staged = subprocess.check_output([exe, '--pre', root], input=request)
    assert len(staged) == 2 * len(raw)
    qkv = subprocess.check_output([exe, '--qkv', root], input=request)
    assert len(qkv) == 6 * len(raw)
    swapped = split = 0
    cursor = total = 0
    worst = relative = 0.
    changed = {'input': 0, 'output': 0, 'output_only': 0, 'epsilon': 0, 'order': 0}
    max_shift = 0.
    seen = {}
    for w, h in order:
        # Isolate the convolution from resize error. The host pixels have
        # their own independent pinned processor comparison in image_pixels.
        width, height, _, body = compute(pixels, w, h, 3, rgb(w, h))
        chw = np.frombuffer(body, '<f4').reshape(3, height // 14, 14, width // 14, 14)
        tiles = chw.transpose(1, 3, 0, 2, 4).reshape(-1, 588).astype(np.float64)
        size = len(tiles) * 2048 * 4
        actual = np.frombuffer(raw, '<f4', len(tiles) * 2048, cursor).reshape(-1, 2048)
        pair = np.frombuffer(staged, '<f4', len(tiles) * 4096, 2 * cursor).reshape(2, -1, 2048)
        planes = np.frombuffer(qkv, '<f4', len(tiles) * 6 * 2048, 6 * cursor).reshape(6, -1, 2048)
        rows, cols = np.indices((height // 14, width // 14)).reshape(2, -1)
        cursor += size
        total += len(tiles)
        if (w, h) == (28, 28):
            tile = tiles[0].reshape(3, 14, 14)
            for wrong in [tile[::-1], tile.transpose(0, 2, 1)]:
                assert not np.allclose(wrong.reshape(-1) @ weights.T, actual[0],
                                       atol=2e-4, rtol=2e-4)
        for begin in range(0, len(tiles), 256):
            ref = tiles[begin:begin+256] @ weights.T
            part = actual[begin:begin+256]
            diff = np.abs(part - ref)
            bad = ~np.isfinite(diff) | (diff > 2e-4 + 2e-4 * np.abs(ref))
            if bad.any():
                r, c = np.argwhere(bad)[0]
                raise AssertionError((w, h, begin + r, c, part[r, c], ref[r, c]))
            worst = max(worst, float(diff.max()))
            relative = max(relative, float((diff / np.maximum(np.abs(ref), 1e-8)).max()))
            # Both traces derive from host pixels and raw filters. Do not
            # feed GPU output into the RMSNorm oracle.
            input_rounded = bf16(tiles[begin:begin+256]) @ weights.T
            projected = bf16(input_rounded)
            norm = normalized(projected, scale, 1e-5)
            exact(pair[0, begin:begin+256], projected, (w, h, 'projection'), begin)
            exact(pair[1, begin:begin+256], norm, (w, h, 'ln_pre'), begin)
            batch = slice(begin, begin + 256)
            attn = normalized(norm, attn_scale, 1e-5)
            exact(planes[0, batch], attn, (w, h, 'attention_norm'), begin)
            r, c = rows[batch], cols[batch]
            for index, matrix in enumerate(matrices):
                target = bf16(attn @ matrix.T)
                exact(planes[1+index, batch], target, (w, h, 'qkv'[index]), begin)
                if index < 2:
                    rotated = rotate(target, r, c)
                    exact(planes[4+index, batch], rotated, (w, h, 'rotated ' + 'qk'[index]), begin)
                    swapped += np.count_nonzero(rotated != rotate(target, c, r))
                    split += np.count_nonzero(rotated != rotate(target, r, c, True))
            changed['input'] += np.count_nonzero(input_rounded != ref)
            changed['output'] += np.count_nonzero(projected != input_rounded)
            changed['output_only'] += np.count_nonzero(bf16(ref) != projected)
            changed['epsilon'] += np.count_nonzero(normalized(projected, scale, 1e-6) != norm)
            changed['order'] += np.count_nonzero(normalized(projected, scale, 1e-5, False) != norm)
            max_shift = max(max_shift, float(np.abs(bf16(ref) - projected).max()))
        if (w, h) in seen:
            old, old_pair, old_planes = seen[w, h]
            assert old.tobytes() == actual.tobytes()
            assert old_pair.tobytes() == pair.tobytes()
            assert old_planes.tobytes() == planes.tobytes()
        seen[w, h] = actual, pair, planes
    assert cursor == len(raw)
    assert seen[123, 57][0].shape == seen[57, 123][0].shape == (60, 2048)
    assert not np.array_equal(seen[123, 57][0], seen[57, 123][0])
    print('rounding', changed, 'output_only_max_abs', max_shift, flush=True)
    assert all(changed.values())
    assert swapped and split
    print(f'PASS qkv six_planes={total*2048*6} bitwise swapped={swapped} contiguous={split}')
    print(f'PASS bf16 projected={total*2048} ln_pre={total*2048} bitwise nonfinite=0')
    print(f'PASS patch images={len(order)} patches={total} values={total*2048} '
          f'max_abs={worst:.9g} max_rel={relative:.9g} nonfinite=0 rejected=4 controls=2')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.exe, args.pixels, args.checkpoint)
