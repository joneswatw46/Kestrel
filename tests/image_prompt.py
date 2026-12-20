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


def audit(exe, root):
    model = pinned_processor(root)
    assert cv2.ipp.useIPP()
    cases = [('@A', '@B'), ('@B', '@A'), ('@C', '@A'), ('@A', '@C'),
             ('aab', '@A'), ('a', 'ab', '@A'), ('a', '', 'ab', '@C', '你好', '@B'),
             ('a', '@A', 'ab'), ('@A', 'a', 'ab'), ('@A', 'aab'),
             ('aa', 'b', '@D', ''), ('aa', '@D', 'b'), ('aa', 'b', '@A', '@C'),
             ('你好', '@C', 'aa', 'b', '@B', '@D', '🙂'), ('@A', '@A'), ('@M',)]
    total = images = positions = 0
    worst = 0.0
    for parts in cases:
        chunks, sources = [], []
        for index, part in enumerate(parts):
            if not part.startswith('@'):
                chunks.append(TextChunk(text=part))
                continue
            size = {'@C': (28, 29), '@M': (1540, 1540)}.get(part, (29, 28))
            mode = 'RGBA' if part == '@D' else 'RGB'
            pattern = bytes((j * 37 + ord(part[1])) % 256 for j in range(256))
            length = size[0] * size[1] * len(mode)
            data = (pattern * (length // 256 + 1))[:length]
            chunks.append(ImageChunk(image=Image.frombytes(mode, size, data)))
            sources.append((index, hashlib.sha256(data).hexdigest()))
        reference = model.encode_chat_completion(ChatCompletionRequest(messages=[UserMessage(content=chunks)]))
        output = BytesIO(subprocess.check_output([exe, root, str(len(reference.tokens)), *parts]))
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
            raw = output.read(ref.size * 4)
            got = np.frombuffer(raw, dtype=np.float32).reshape(ref.shape)
            maximum = float(np.abs(got - ref).max())
            assert maximum <= ATOL, (parts, source, maximum)
            worst = max(worst, maximum)
            images += 1
            positions += len(expected)
        assert not output.read() and 10 not in ids[cursor:]
    print(f'PASS mixed prompts={len(cases)} images={images} ids={total} positions={positions} '
          f'max_abs={worst:.9g} rejected=17')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.exe, args.checkpoint)
