"""Compare host-only image prompt mappings with the pinned single-turn chat processor."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image
from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest

from image_layout import pinned_processor
from image_pixels import ATOL


def audit(exe, root, png=False):
    model = pinned_processor(root)
    assert cv2.ipp.useIPP()
    cases = [('@A', '@B'), ('@B', '@A'), ('@C', '@A'), ('@A', '@C'),
             ('aab', '@A'), ('a', 'ab', '@A'), ('a', '', 'ab', '@C', '你好', '@B'),
             ('a', '@A', 'ab'), ('@A', 'a', 'ab'), ('@A', 'aab'),
             ('aa', 'b', '@D', ''), ('aa', '@D', 'b'), ('aa', 'b', '@A', '@C'),
             ('你好', '@C', 'aa', 'b', '@B', '@D', '🙂'), ('@A', '@A'), ('@M',)]
    if png:
        cases.extend([('@K',), ('@X',), ('@K', 'aab', '@X', '@D'),
                      ('@S',), ('@N', 'aab', '@W'), ('@W', '@N')])
    cases.extend([('@R', '@V'), ('@V', '@R'), ('aab', '@R', '你好', '@V', '@R')])
    total = images = positions = patches = 0
    worst = relative = 0.0
    for parts in cases:
        chunks, sources = [], []
        payload = bytearray()
        for index, part in enumerate(parts):
            if not part.startswith('@'):
                chunks.append(TextChunk(text=part))
                continue
            size = {'@C': (28, 29), '@M': (1540, 1540), '@S': (1, 1),
                    '@N': (1, 1309), '@W': (3080, 57), '@R': (123, 57),
                    '@V': (57, 123)}.get(part, (29, 28))
            mode = 'RGBA' if part == '@D' else 'RGB'
            pattern = bytes((j * 37 + ord(part[1])) % 256 for j in range(256))
            length = size[0] * size[1] * len(mode)
            data = (pattern * (length // 256 + 1))[:length]
            picture = Image.frombytes(mode, size, data)
            if png:
                stream = BytesIO()
                options = {}
                if part == '@K':
                    options['transparency'] = tuple(data[:3])
                if part == '@X':
                    exif = Image.Exif()
                    exif[274] = 6
                    options['exif'] = exif
                picture.save(stream, format='PNG', **options)
                picture = stream.getvalue()
                payload.extend(str(len(picture)).encode() + b'\n' + picture)
            chunks.append(ImageChunk(image=picture))
            sources.append((index, hashlib.sha256(data).hexdigest()))
        reference = model.encode_chat_completion(ChatCompletionRequest(messages=[UserMessage(content=chunks)]))
        command = [exe, *(['--png'] if png else []), root, str(len(reference.tokens)), *parts]
        output = BytesIO(subprocess.check_output(command, input=bytes(payload)))
        ids = list(map(int, output.readline().split()))
        assert ids == reference.tokens, parts
        total += len(ids)
        assert len(reference.images) == len(sources)
        cursor = 0
        for (source, digest), ref in zip(sources, reference.images):
            index, start, sha, *slots = output.readline().decode().split()
            begin = ids.index(10, cursor)
            cursor = ids.index(13, begin) + 1
            expected = [i for i in range(begin, cursor) if ids[i] == 10]
            assert (int(index), int(start), sha) == (source, begin, digest), parts
            assert list(map(int, slots)) == expected, parts
            assert len(expected) == (ref.shape[1] // 28) * (ref.shape[2] // 28)
            # Expand the pinned processor's marker grid spatially. Consecutive
            # groups of four patches would incorrectly cross cell boundaries.
            grid = np.asarray(expected).reshape(ref.shape[1] // 28, ref.shape[2] // 28)
            expanded = grid.repeat(2, axis=0).repeat(2, axis=1)
            actual = np.array(list(map(int, output.readline().split()))).reshape(-1, 3)
            coordinates = np.column_stack([a.ravel() for a in np.indices(expanded.shape)])
            assert np.array_equal(actual[:, :2], coordinates), (parts, source)
            assert np.array_equal(actual[:, 2], expanded.ravel()), (parts, source)
            patches += len(actual)
            raw = output.read(ref.size * 4)
            got = np.frombuffer(raw, dtype=np.float32).reshape(ref.shape)
            error = np.abs(got - ref)
            bad = ~np.isfinite(error) | (error > ATOL)
            assert not bad.any(), (parts, source, np.argwhere(bad)[0], error.max())
            maximum = float(error.max())
            relative = max(relative, float((error / np.maximum(np.abs(ref), 1e-8)).max()))
            worst = max(worst, maximum)
            images += 1
            positions += len(expected)
        assert not output.read() and 10 not in ids[cursor:]
    print(f'PASS {"PNG" if png else "mixed"} prompts={len(cases)} images={images} ids={total} '
          f'positions={positions} patches={patches} max_abs={worst:.9g} '
          f'max_rel={relative:.9g} rejected={6 if png else 22}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--png', action='store_true')
    args = parser.parse_args()
    audit(args.exe, args.checkpoint)
    if args.png:
        audit(args.exe, args.checkpoint, png=True)
