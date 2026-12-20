"""Check SM120 patch projection against a raw-header, CPU FP64 reference."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from image_pixels import compute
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


def reference_filters(root):
    path = root / 'consolidated-00003-of-00004.safetensors'
    with path.open('rb') as f:
        size = int.from_bytes(f.read(8), 'little')
        t = json.loads(f.read(size))['vision_encoder.patch_conv.weight']
    assert t['dtype'] == 'BF16' and t['shape'] == [2048, 3, 14, 14]
    view = np.memmap(path, '<u2', 'r', 8 + size + t['data_offsets'][0], (2048, 588))
    return unpack(view)


def audit(exe, pixels, root):
    weights = reference_filters(root)
    order = [*FIXTURES, (57, 123), (123, 57), (1, 1)]
    request = f'{len(order)}\n'.encode() + b''.join(
        f'{w} {h}\n'.encode() + rgb(w, h) for w, h in order)
    for bad in [b'0\n', b'9\n', b'1\n1541 1\n', b'2\n1 1\nabc1 1\nxy']:
        p = subprocess.run([exe, root], input=bad, capture_output=True)
        assert p.returncode == 2 and not p.stdout
    raw = subprocess.check_output([exe, root], input=request)
    cursor = total = 0
    worst = relative = 0.
    seen = {}
    for w, h in order:
        # Isolate the convolution from resize error. The host pixels have
        # their own independent pinned processor comparison in image_pixels.
        width, height, _, body = compute(pixels, w, h, 3, rgb(w, h))
        chw = np.frombuffer(body, '<f4').reshape(3, height // 14, 14, width // 14, 14)
        tiles = chw.transpose(1, 3, 0, 2, 4).reshape(-1, 588).astype(np.float64)
        size = len(tiles) * 2048 * 4
        actual = np.frombuffer(raw, '<f4', len(tiles) * 2048, cursor).reshape(-1, 2048)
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
        if (w, h) in seen:
            assert seen[w, h].tobytes() == actual.tobytes()
        seen[w, h] = actual
    assert cursor == len(raw)
    assert seen[123, 57].shape == seen[57, 123].shape == (60, 2048)
    assert not np.array_equal(seen[123, 57], seen[57, 123])
    print(f'PASS patch images={len(order)} patches={total} values={total*2048} '
          f'max_abs={worst:.9g} max_rel={relative:.9g} nonfinite=0 rejected=4 controls=2')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.exe, args.pixels, args.checkpoint)
