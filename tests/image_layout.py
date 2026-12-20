"""Offline layout fixtures, plus an opt-in comparison with the pinned image processor."""
import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
import subprocess


def layouts(exe, sizes):
    lines = ''.join(f'{w} {h}\n' for w, h in sizes)
    output = subprocess.check_output([exe], input=lines, text=True).splitlines()
    assert len(output) == len(sizes)
    return [None if line == 'invalid' else list(map(int, line.split())) for line in output]


def offline(exe):
    # Columns and rows from the reference, including an exact half-pixel tie.
    cases = [(29, 28, 2, 1), (28, 29, 1, 2), (1, 1, 1, 1), (27, 27, 1, 1),
             (28, 28, 1, 1), (29, 29, 2, 2), (1540, 1540, 55, 55), (1541, 29, 55, 2),
             (3080, 57, 55, 1), (3080, 58, 55, 2), (4000, 1, 55, 1),
             (123, 57, 5, 3), (57, 123, 3, 5)]
    sizes = [(w, h) for w, h, _, _ in cases]
    invalid = [(0, 1), (1, 0), (-1, 2), (3, -4)]
    rows = layouts(exe, invalid + sizes + [(2147483647, 1)])
    assert rows[:len(invalid)] == [None] * len(invalid)
    assert rows[-1] == [1540, 28] + [10] * 55 + [13]
    for case, row in zip(cases, rows[len(invalid):-1]):
        w, h, columns, count = case
        assert row[:2] == [columns * 28, count * 28], (w, h)
        assert row[2:] == ([10] * columns + [12]) * (count - 1) + [10] * columns + [13]
    print('PASS layouts=13 invalid=4 int_max=1')
    return sizes


def pinned_processor(root):
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    for package, pin in [('mistral-common', '1.13.1'), ('tiktoken', '0.12.0'),
                         ('opencv-python-headless', '4.12.0.88'), ('numpy', '2.2.6'),
                         ('pillow', '13.0.0')]:
        assert version(package) == pin, package
    path = root / 'tekken.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c'
    return MistralTokenizer.from_file(str(path))


def official(exe, root, sizes):
    from PIL import Image
    from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    model = pinned_processor(root)
    sizes = sizes + [(1, 4000), (57, 3080), (58, 3080), (141, 53), (52, 113),
                     (1541, 1540), (1539, 83), (84, 112), (3079, 57), (3081, 57)]
    rows = layouts(exe, sizes)
    images = []
    for size, row in zip(sizes, rows):
        chunk = ImageChunk(image=Image.new('RGB', size, (20, 100, 199)))
        result = model.instruct_tokenizer.image_encoder(chunk)
        assert result.image.shape == (3, row[1], row[0]), size
        assert row[2:] == result.tokens, size
        if len(images) < 2:
            images.append(chunk)
    for left, right in [(0, 1), (1, 0)]:
        content = [images[left], images[right], TextChunk(text='aab')]
        request = ChatCompletionRequest(messages=[UserMessage(content=content)])
        encoded = model.encode_chat_completion(request)
        assert encoded.tokens[14:] == rows[left][2:] + rows[right][2:] + [1097, 1419, 4]
    print(f'PASS official layouts={len(rows)} markers={sum(len(r)-2 for r in rows)} orders=2')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    fixtures = offline(args.exe)
    if args.checkpoint:
        official(args.exe, args.checkpoint, fixtures)
