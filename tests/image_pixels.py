"""Offline Nano pixel controls and optional full comparisons with the pinned processor."""
import argparse
from array import array
import math
from pathlib import Path
import subprocess

from image_layout import pinned_processor


ATOL = 1e-5


def compute(exe, width, height, channels, data):
    header = f'{width} {height} {channels} {len(data)}\n'.encode()
    result = subprocess.check_output([exe], input=header + data)
    line, body = result.split(b'\n', 1)
    w, h, *tokens = map(int, line.split())
    assert len(body) == 3 * w * h * 4
    return w, h, tokens, body


def offline(exe):
    for alpha, expected in [(0, (255, 255, 255)), (128, (137, 177, 227)), (255, (20, 100, 199))]:
        pixel = bytes([20, 100, 199, alpha])
        w, h, tokens, data = compute(exe, 1, 1, 4, pixel)
        assert (w, h, tokens) == (28, 28, [10, 13])
        values = array('f', data)
        for c, (mean, std) in enumerate([(0.48145466, 0.26862954), (0.4578275, 0.26130258),
                                         (0.40821073, 0.27577711)]):
            target = (expected[c] / 255 - mean) / std
            assert all(abs(x - target) <= ATOL for x in values[c*784:(c+1)*784])

    # Alternating white/black rows. Both widths map to the same target shape,
    # but at row 1199 the reference values differ by more than 25x ATOL.
    for width, expected in [(1, -0.5862136483), (4, -0.5864862204)]:
        data = (bytes([255]) * (3 * width) + bytes(3 * width)) * 654 + bytes([255]) * (3 * width)
        w, h, tokens, data = compute(exe, width, 1309, 3, data)
        assert (w, h, tokens) == (28, 1316, [10, 12] * 46 + [10, 13])
        values = array('f', data)
        assert all(map(math.isfinite, values))
        assert abs(values[1199*w] - expected) <= ATOL

    edge = (bytes([0, 255, 0]) * 14 + bytes([255, 0, 0]) * 15) * 28
    w, h, tokens, data = compute(exe, 29, 28, 3, edge)
    assert (w, h, tokens) == (56, 28, [10, 10, 13])
    red = [(v * 0.26862954 + 0.48145466) * 255 for v in array('f', data)[:w*h]]
    assert abs(min(red) + 28.036) < 0.002 and abs(max(red) - 282.196) < 0.002
    for length in (2, 4):
        result = subprocess.run([exe], input=f'1 1 3 {length}\n'.encode() + bytes(length),
                                stdout=subprocess.PIPE)
        assert result.returncode == 4 and not result.stdout
    print('PASS alpha=3 narrow=2 overshoot=1 invalid=7')


def official(exe, root):
    import cv2
    import numpy as np
    from PIL import Image
    from mistral_common.protocol.instruct.chunk import ImageChunk

    encoder = pinned_processor(root).instruct_tokenizer.image_encoder
    assert cv2.ipp.useIPP(), 'the reference requires default IPP on x86_64'
    count = elements = 0
    worst = 0.0

    def compare(pixels):
        nonlocal count, elements, worst
        height, width, channels = pixels.shape
        data = pixels.tobytes()
        source = Image.frombytes('RGBA' if channels == 4 else 'RGB', (width, height), data)
        ref = encoder(ImageChunk(image=source))
        w, h, tokens, body = compute(exe, width, height, channels, data)
        assert tokens == ref.tokens and (3, h, w) == ref.image.shape
        got = np.frombuffer(body, dtype=np.float32).reshape(3, h, w)
        error = np.abs(got - ref.image)
        maximum = float(error.max())
        assert maximum <= ATOL, (pixels.shape, maximum, np.unravel_index(error.argmax(), error.shape))
        worst = max(maximum, worst)
        count += 1
        elements += got.size

    rng = np.random.default_rng(3707)
    for side in (1309, 1539):
        for d in (1, 2, 3, 4, 5, 8, 13, 20, 28, 29):
            for w, h in [(d, side), (side, d)]:
                compare(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
    rng = np.random.default_rng(3712)
    for w, h in [(1, 1), (28, 28), (29, 28), (28, 29), (3, 28001), (4, 28001),
                 (65537, 4), (3080, 57), (3080, 58), (57, 3080), (123, 57),
                 (1537, 1538), (1540, 1540), (1541, 1540), (2549, 991)]:
        for channels in (3, 4):
            compare(rng.integers(0, 256, (h, w, channels), dtype=np.uint8))
    print(f'PASS default IPP images={count} values={elements} max_abs={worst:.9g}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    offline(args.exe)
    if args.checkpoint:
        official(args.exe, args.checkpoint)
