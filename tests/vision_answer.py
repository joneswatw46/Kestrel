"""Check a real v15 answer, then replay only its visible text with a second image."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image
from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest

from hybrid_forward import compare_prefix
from hybrid_map import stages
from image_layout import pinned_processor
from prefix import unpack
from text_logits import compare_readout, output_weights
from text_recovery import drain
from vision_history import COLORS
from vision_history_rows import audit as projections
from vision_project import digest


def visible(ids, spec):
    # This fixture supports exactly one closed thinking block and plain text.
    controls = [i for i, token in enumerate(ids) if token < 1000]
    if [ids[i] for i in controls] != [34, 35, 2] or controls[0] or controls[-1] != len(ids)-1:
        raise ValueError('incomplete or unsupported assistant turn')
    body = ids[controls[1]+1:-1]
    if not body or any(token >= 262144 for token in body):
        raise ValueError('missing or invalid assistant text')
    raw = b''.join(base64.b64decode(spec['vocab'][t-1000]['token_bytes'], validate=True)
                   for t in body)
    return raw.decode('utf-8'), body


def run(exe, root, path, parts, prompt, limit):
    drain()
    output = subprocess.check_output([exe, '--image-answer', str(limit), root, *parts,
                                      'reset', *parts], text=True,
                                     env=dict(os.environ, KESTREL_STEP_TRACE=str(path)))
    drain()
    left, right = output.splitlines()
    assert left == right and output.endswith('\n')
    ids = list(map(int, left.split()))
    assert 0 < len(ids) <= limit and all(0 <= t < 262144 for t in ids)
    assert 2 not in ids[:-1] and (ids[-1] == 2 or len(ids) == limit)
    sequence = prompt + ids[:-1]  # The last prediction has not entered the KV cache.
    rows = np.memmap(path, '<f4', 'r').reshape(2, len(sequence), 248*3072+262144)
    assert np.isfinite(rows).all()
    assert np.array_equal(rows[0].view('<u4'), rows[1].view('<u4'))
    print('PASS reset', path.name, 'positions', len(sequence), 'generated', len(ids),
          'controls', [(i, t) for i, t in enumerate(ids) if t < 1000],
          'end', 'eos' if ids[-1] == 2 else 'limit', digest(rows[0]), flush=True)
    return sequence, ids, rows[0]


def rewind(exe, root, path, parts, initial, follow, prefix, limit):
    """Discard the generated branch and consume the caller's canonical history."""
    command = [exe, '--image-rewind', '2', root]
    for args in (['0', *parts], ['2031', *parts], ['2', *parts[:2]],
                 ['2', *parts, 'reset', *parts[:2]]):
        bad = subprocess.run([*command, *args], capture_output=True)
        assert bad.returncode == 1 and not bad.stdout
    drain()
    output = subprocess.check_output([*command, str(limit), *parts, 'reset', *parts],
                                     text=True, env=dict(os.environ, KESTREL_STEP_TRACE=str(path)))
    drain()
    answers = [list(map(int, line.split())) for line in output.splitlines()]
    assert answers == [initial[1], follow[1]] * 2
    before, after = initial[2], follow[2]
    size = len(before) + len(after) - prefix
    actual = np.memmap(path, '<u4', 'r').reshape(2, size, before.shape[1])
    for replay in actual:
        assert np.array_equal(replay[:len(before)], before.view('<u4'))
        assert np.array_equal(replay[:prefix], after[:prefix].view('<u4'))
        assert np.array_equal(replay[len(before):], after[prefix:].view('<u4'))
    print('PASS rewind reused', prefix, 'discarded', len(before)-prefix,
          'resumed', len(after)-prefix, 'positions', size, 'reset=bitwise', flush=True)


def verify(root, vectors, runs):
    params = json.loads((root / 'params.json').read_bytes())
    eps = params['norm_eps']
    plan = stages(params['hybrid_layer_pattern'])
    assert eps == 1e-5 and len(plan) == 72
    weights = output_weights(root)
    sequences, mappings, traces = [], [], []
    for (seq, ids, trace), tags in runs:
        slots = [i for i, token in enumerate(seq) if token == 10]
        assert len(slots) == len(tags)
        mapping = {pos: vectors[key] for pos, key in zip(slots, tags)}
        for pos, token in enumerate(seq):
            row = mapping[pos] if token == 10 else unpack(weights['tok_embeddings.weight'][token])
            np.testing.assert_array_equal(trace[pos, :3*3072], np.tile(row, 3))
        sequences.append(seq)
        mappings.append(mapping)
        traces.append(trace)
    rows = np.concatenate(traces)
    trace = rows[:, :247*3072].reshape(len(rows), 247, 3072)
    states = compare_prefix(root, plan, trace, sequences, eps, image_rows=mappings,
                            cache_experts=True)
    best = compare_readout(rows, weights, states, eps)
    end = 0
    for (seq, ids, _), _tags in runs:
        end += len(seq)
        np.testing.assert_array_equal(best[end-len(ids):end], ids)
    assert end == len(best)
    print('PASS answer stages=72 positions=', end, 'reset=bitwise', digest(rows), flush=True)


def audit(exe, pixels, root, tmp, limit):
    model = pinned_processor(root)
    tok = model.instruct_tokenizer.tokenizer
    spec = json.loads((root / 'tekken.json').read_bytes())
    special = {item['rank']: item['token_str'] for item in spec['special_tokens']}
    assert tok.eos_id == 2 and spec['config']['default_num_special_tokens'] == 1000
    print('v15 controls', [special[i] for i in (34, 35, 2)], flush=True)
    assert special[34] == '[THINK]' and special[35] == '[/THINK]'
    for bad in ([34], [34, 2], [34, 35, 2], [34, 35, 1097], [34, 35, 10, 2],
                [34, 35, 1097, 2, 2], [34, 35, 1097, 2, 1097], [1097, 34, 35, 1097, 2]):
        try:
            visible(bad, spec)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert visible([34, 1073, 35, 1097, 1419, 2], spec) == ('aab', [1097, 1419])
    paths, users = {}, []
    for key, text in [('A', 'aab'), ('B', '你好')]:
        image = Image.new('RGB', (28, 28), COLORS[key])
        image.save(tmp / (key + '.png'))
        paths[key] = 'png:' + str(tmp / (key + '.png'))
        users.append(UserMessage(content=[TextChunk(text=text), ImageChunk(image=image)]))

    def encode(messages):
        result = model.encode_chat_completion(ChatCompletionRequest(messages=messages))
        return list(result.tokens), [digest(np.ascontiguousarray(x)) for x in result.images]

    first, a = encode(users[:1])
    assert len(first) == 19 and first[13:] == [3, 10, 13, 1097, 1419, 4]
    parts = ['text:aab', paths['A']]
    for n in ('0', '2031'):
        bad = subprocess.run([exe, '--image-answer', n, root, *parts], capture_output=True)
        assert bad.returncode == 1 and not bad.stdout
    initial = run(exe, root, tmp / 'first', parts, first, limit)
    seq, ids, rows = initial
    assert ids[0] == 34
    # The 256-ID run hit the cap inside the thinking block. Longer runs
    # must keep every value in all 274 positions including that prediction.
    if limit >= 256:
        assert len(ids) >= 256 and all(i >= 1000 for i in ids[1:256])
        assert digest(rows[:274]) == 'c52240c6db54cbfe1d96850da5ff48f4931f655e651fa5b0f5889d647277430b'
        print('PASS 256-ID cap control positions=274 bitwise')
    short = run(exe, root, tmp / 'short', parts, first, 1)
    assert short[1] == [34] and np.array_equal(short[2].view('<u4'), rows[:19].view('<u4'))
    runs = [(initial, 'A')]
    if ids[-1] == 2:
        text, body = visible(ids, spec)
        response = tok.encode(text, bos=False, eos=False)
        prompt, pictures = encode([users[0], AssistantMessage(content=text), users[1]])
        standalone, b = encode(users[1:])
        assert len(a) == len(b) == 1 and a != b and pictures == a + b
        assert standalone[13:] == [3, 10, 13, 93159, 4]
        assert prompt == first + response + [2] + standalone[13:]
        assert prompt[19] != seq[19] and prompt != first + ids + standalone[13:]
        print('PASS visible body', len(body), 'reencoded', len(response),
              'same_ids', body == response, 'first_change', len(first),
              'next_image', prompt.index(10, len(first)), 'raw', len(first)+len(ids)+1, flush=True)
        history = parts + ['reply:'+text, 'text:你好', paths['B']]
        follow = run(exe, root, tmp / 'follow', history, prompt, 2)
        changed = rows[:20].view('<u4') != follow[2][:20].view('<u4')
        assert np.flatnonzero(changed.any(axis=1))[0] == len(first)
        runs.append((follow, 'AB'))
        rewind(exe, root, tmp / 'rewind', history, initial, follow, len(first), limit)
    else:
        # A discarded draft must not contaminate a known, independently
        # supplied history either. Never invent EOS or reuse truncated text.
        supplied, _ = encode([users[0], AssistantMessage(content='aab'), users[1],
                              AssistantMessage(content='你好'), UserMessage(content='aab')])
        assert len(supplied) == 33
        history = parts + ['reply:aab', 'text:你好', paths['B'], 'reply:你好', 'text:aab']
        follow = run(exe, root, tmp / 'supplied', history, supplied, 2)
        assert follow[1] == [34, 1073]
        runs.append((follow, 'AB'))
        rewind(exe, root, tmp / 'rejected', history, initial, follow, len(first), limit)
    verify(root, projections(pixels, root), runs)
    if ids[-1] != 2:
        raise AssertionError('length limit reached without EOS; only supplied history replayed')
    print('PASS complete first turn and fresh two-image replay')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--limit', type=int, default=1024)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        audit(args.exe, args.pixels, args.checkpoint, Path(tmp), args.limit)
