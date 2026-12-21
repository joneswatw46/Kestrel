"""CPU controls for v15 image history. Assistant replies here are supplied text."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest

from image_layout import pinned_processor

COLORS = {'A': (20, 100, 199), 'B': (199, 100, 20)}


def audit(root):
    model = pinned_processor(root)
    tokenizer = model.instruct_tokenizer.tokenizer
    settings = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37]

    def user(key, text):
        if not key:
            return UserMessage(content=text)
        picture = Image.new('RGB', (28, 28), COLORS[key])
        return UserMessage(content=[TextChunk(text=text), ImageChunk(image=picture)])

    def encode(messages):
        result = model.encode_chat_completion(ChatCompletionRequest(messages=messages))
        images = tuple(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
                       for x in result.images)
        return list(result.tokens), images

    pins = {key: encode([user(key, 'aab')]) for key in COLORS}
    first = settings + [3, 10, 13, 1097, 1419, 4]
    assert all(ids == first and len(images) == 1 for ids, images in pins.values())
    assert pins['A'][1] != pins['B'][1]

    histories = {}

    def history(old, new):
        messages = [user(old, 'aab')]
        ids, images = pins[old]
        for reply, key, text in [('aab', new, '你好'), ('你好', None, 'aab')]:
            follow = user(key, text)
            messages.extend([AssistantMessage(content=reply), follow])
            actual, pixels = encode(messages)
            standalone, added = encode([follow])
            assert standalone[:len(settings)] == settings and standalone[len(settings)] == 3
            if key:
                assert added == pins[key][1]
            else:
                assert not added
            response = tokenizer.encode(reply, bos=False, eos=False)
            suffix = standalone[len(settings):]
            expected = ids + response + [tokenizer.eos_id] + suffix
            print('turn', len(messages)//2 + 1, old, new, 'prior', len(ids),
                  'suffix', actual[len(ids):], 'image_positions',
                  [i for i, token in enumerate(actual) if token == 10], flush=True)
            assert actual == expected and pixels == images + added
            assert actual != ids + response + [tokenizer.eos_id] + standalone
            assert actual != ids + response + suffix
            ids, images = actual, pixels
        histories[old, new] = ids
        return ids, images

    for key in COLORS:
        history(key, None)
    baseline, images = history('A', 'B')
    slots = [i for i, token in enumerate(baseline) if token == 10]
    assert len(slots) == len(images) == 2
    for old, new, changed in [('B', 'B', 0), ('A', 'A', 1), ('B', 'A', 0)]:
        ids, pixels = history(old, new)
        assert ids == baseline
        first_change = next(i for i, (a, b) in enumerate(zip(images, pixels)) if a != b)
        assert first_change == changed
        print('same_ids', len(ids), 'images', old, new, 'first_changed_image_at', slots[changed])
    print('PASS v15 histories=6 continuations=12 changed_images=3')

    # basalt-kydjsghi: the first turn predicted 34. The last turn emitted
    # 34 1073. Neither fixed-length sample proves an assistant turn ended.
    spec = json.loads((root / 'tekken.json').read_bytes())
    offset = spec['config']['default_num_special_tokens']
    special = {x['rank']: x['token_str'] for x in spec['special_tokens']}
    assert 34 in special and 34 != tokenizer.eos_id and offset == 1000

    def render(token):
        if token < offset:
            return special[token]
        return base64.b64decode(spec['vocab'][token-offset]['token_bytes']).decode('utf-8')

    for sample in ([1097, 1419], [34], [34, 1073]):
        text = ''.join(map(render, sample))
        literal = tokenizer.encode(text, bos=False, eos=False)
        actual, pictures = encode([user('A', 'aab'), AssistantMessage(content=text), user('B', '你好')])
        suffix = [tokenizer.eos_id, 3, 10, 13, 93159, 4]
        assert pictures == images and actual == first + literal + suffix
        raw = first + sample + suffix
        slots = [i for i, token in enumerate(actual) if token == 10]
        raw_slots = [i for i, token in enumerate(raw) if token == 10]
        print('reply', sample, 'literal_ids', literal, 'slots', slots, 'raw_slots', raw_slots)
        if sample[0] == 34:
            assert actual[len(first)] != 34 and slots[1] > raw_slots[1]
        else:
            assert actual == raw and slots == raw_slots == [14, 23]
    print('PASS literal reply control', special[34], 'ordinary=1 special=2')
    return histories


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    audit(parser.parse_args().checkpoint)
