"""Audit long retrieval inputs against Nano's pinned Tekken vocabulary, without a model."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

from eviction_report import validate_prompt
from retrieval_fixture import retrieval_prompt


def vocabulary(root):
    # Same pin as text_recovery.fixture, without its GPU trace dependencies.
    raw = (root / 'tekken.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c':
        raise ValueError('unexpected Nano vocabulary')
    spec = json.loads(raw)
    bos, = [s['rank'] for s in spec['special_tokens'] if s['token_str'] == '<s>']
    offset = spec['config']['default_num_special_tokens']
    words = {offset + item['rank']: base64.b64decode(item['token_bytes'], validate=True)
             for item in spec['vocab'][:262144 - offset]}
    return bos, words


def check_inputs(root):
    bos, words = vocabulary(root)
    filler = (b' road', b' tree', b' bird', b' lake', b' stone', b' wind', b' rain', b'.')
    letters = (b' A', b' B', b' C')
    for count in (8190, 32766, 131070, 262142):
        starts = (8, count // 2, count - 24)
        for slot in range(3):
            for variant, colors in enumerate(((b' red', b' green', b' blue'),
                                               (b' blue', b' red', b' green'))):
                case = count, slot, variant
                result = retrieval_prompt(*case)
                if type(result) is not tuple or len(result) != 2:
                    raise ValueError(f'{case} expected a pair')
                raw, answer = result
                validate_prompt(raw, count + 1)  # eviction rows include one feedback token
                ids = list(map(int, raw.split()))
                if ids[0] != bos or type(answer) is not int or words.get(answer) != colors[slot]:
                    raise ValueError(f'{case} BOS or answer mismatch')
                # Decode every span, including all intervening filler. Special
                # tokens after BOS and an answer appended to the query are invalid.
                begin = 1
                for i, start in enumerate((*starts, count - 4)):
                    for pos in range(begin, start):
                        if words.get(ids[pos]) != filler[(pos - 1) % len(filler)]:
                            raise ValueError(f'{case} unexpected filler at {pos}')
                    record = [b' Record', letters[i if i < 3 else slot], b' color', b' is']
                    if i < 3:
                        record.extend((colors[i], b'.'))
                    begin = start + len(record)
                    if [words.get(t) for t in ids[start:begin]] != record:
                        raise ValueError(f'{case} unexpected record or query at {start}')
                if variant == 0:
                    original = ids
                else:
                    changed = [i for i, (a, b) in enumerate(zip(original, ids)) if a != b]
                    if changed != [start + 4 for start in starts]:
                        raise ValueError(f'{case} changes outside the three color tokens')


def check_rejections():
    class Derived(int):
        pass

    valid = (8190, 1, 0)
    for index, outside in enumerate((8191, 3, 2)):
        value = valid[index]
        for bad in (-1, outside, True, False, float(value), str(value), Derived(value), None, []):
            args = list(valid)
            args[index] = bad
            try:
                retrieval_prompt(*args)
            except ValueError:
                continue
            raise ValueError(f'accepted argument {index} of type {type(bad).__name__}: {bad!r}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    check_inputs(parser.parse_args().checkpoint)
    check_rejections()
    print('PASS retrieval fixtures prompts=24 color_swaps=12 rejected=27')
