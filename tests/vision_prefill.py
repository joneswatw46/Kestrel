"""Pinned single-turn multimodal prompts, full CPU replay and reset."""
import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import tempfile

import numpy as np
from PIL import Image
from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest

from hybrid_forward import compare_prefix
from hybrid_map import stages
from image_layout import pinned_processor
from prefix import unpack
from text_logits import compare_readout, output_weights
from text_recovery import drain
from vision_patch import rgb
from vision_project import ENCODED, audit as project, digest


# Layer 29 digests from the independent per-layer checks in basalt-rcofic33.
SINGLE = {
    (1, 1): '1baf73aa367e4196562ec890b0056df8ba2290a089d3e9a189c75e3ba6716c8c',
    (28, 28): '5306e018bd55885b6c1c4cc792df9a893d590dd1b0c022c0edd6d0354d86be7d',
}


def check_chunks(exe, root, tmp, command, ids, rows, single):
    cuts = (14, 15, 16) if single else (15, 31, 33)
    length = len(rows) // 2
    assert length == (20 if single else 56)
    assert digest(rows) == ('7744ba067516234445f5483ee31fde11ea431cbb61c16313ca2bcbe7e289d04f'
                            if single else 'bfe6f37685902bff7fceb86be524e25ac1815da77a15daabc67e75e1211cfe3f')
    base = [exe, '--image-chunks', '2', root]
    for spec in ('', '0', '1,', '2,2', '3,2', '-1', '1x', str(length-1), str(length)):
        bad = subprocess.run([*base, spec, *command], input=b'', capture_output=True)
        assert bad.returncode == 1 and not bad.stdout, spec
    spec = ','.join(map(str, cuts))
    print('PASS invalid cuts=9', flush=True)
    trace = tmp / 'chunks'
    args = [*base, spec, *command, 'reset', *command]

    def run(stops, traced):
        env = os.environ.copy()
        env.pop('KESTREL_STEP_TRACE', None)
        if traced:
            env['KESTREL_STEP_TRACE'] = str(trace)
        drain()
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              env=env, bufsize=0) as child:
            def receive(expected):
                assert select.select([child.stdout], [], [], 240)[0], expected
                got = child.stdout.readline(64)
                assert got == (expected + '\n').encode(), (expected, got)

            positions = 0
            try:
                for j, stop in enumerate(stops):
                    for end in cuts:
                        receive(f'prefilled {end}')
                        if traced:
                            assert trace.stat().st_size == (positions + end) * rows.strides[0]
                        if end == stop:
                            child.stdin.write(b'cancel\n')
                            receive('cancelled')
                            break
                        child.stdin.write(b'next\n')
                    else:
                        assert stop == length
                        receive(' '.join(map(str, ids[j % 2])))
                    positions += stop
                child.stdin.close()
                assert child.wait(timeout=30) == 0 and not child.stdout.read()
            finally:
                if child.poll() is None:
                    child.terminate()
        drain()
        if traced:
            actual = np.memmap(trace, '<u4', 'r').reshape(positions, rows.shape[1])
            offset = 0
            for j, stop in enumerate(stops):
                start = (j % 2) * length
                expected = rows[start:start+stop].view('<u4')
                for pos in range(stop):
                    assert np.array_equal(actual[offset+pos], expected[pos]), (j, pos)
                offset += stop
        print('PASS chunks', spec, 'traced', traced, 'positions', positions, 'stops', stops, flush=True)

    run([length] * 4, True)
    run([cuts[0], cuts[-1], length, length], True)
    run([cuts[1], length, length, length], False)


def check_pair(exe, root, tmp, command, ids, rows, single):
    cuts = (14, 15, 16) if single else (15, 31, 33)
    length = len(rows) // 2
    split = command.index('reset')
    prompts = [command[:split], command[split+1:]]
    base = [exe, '--image-pair', '2', root, ','.join(map(str, cuts))]
    bad = subprocess.run([*base, *prompts[0]], input=b'', capture_output=True)
    assert bad.returncode == 1 and not bad.stdout and b'even number' in bad.stderr
    trace = tmp / 'pair'
    # A/B then B/A. The token streams in the single-image case are identical.
    # Keep both histories live through the first image before cancelling either.
    order = (0, 1, 1, 0)
    args = list(base)
    for j, key in enumerate(order):
        if j:
            args.append('reset')
        args.extend(prompts[key])

    def run(stops):
        actions, replies, indices = [], [], []
        for pair in (0, 2):
            start = 0
            for end in (*cuts, length):
                for lane in (0, 1):
                    stop = stops[pair + lane]
                    if end > stop:
                        continue
                    key = order[pair + lane]
                    offset = key * length
                    indices.extend(range(offset + start, offset + end))
                    prefix = f'slot {lane} '
                    if end == length:
                        replies.append(prefix + ' '.join(map(str, ids[key])))
                    else:
                        replies.append(prefix + f'prefilled {end}')
                        actions.append('cancel' if end == stop else 'next')
                        if end == stop:
                            replies.append(prefix + 'cancelled')
                start = end
        assert len(indices) == sum(stops)
        drain()
        got = subprocess.run(args, input='\n'.join(actions) + '\n', text=True,
                             env=dict(os.environ, KESTREL_STEP_TRACE=str(trace)),
                             stdout=subprocess.PIPE, check=True, timeout=480)
        drain()
        assert got.stdout.splitlines() == replies, got.stdout
        actual = np.memmap(trace, '<u4', 'r').reshape(len(indices), rows.shape[1])
        for step, index in enumerate(indices):
            assert np.array_equal(actual[step], rows[index].view('<u4')), (step, index)
        print('PASS pair', cuts, 'positions', len(indices), 'stops', stops, flush=True)

    run([length] * 4)
    run([length, cuts[1], cuts[-1], length])


def audit(exe, pixels, root, tmp, single=False, test_chunks=False, pair=False):
    processor = pinned_processor(root)
    encoded = SINGLE if single else ENCODED
    paths = {}
    for size in encoded:
        path = tmp / f'{size[0]}.png'
        Image.frombytes('RGB', size, rgb(*size)).save(path)
        paths[size] = path

    good = 'png:' + str(next(iter(paths.values())))
    failures = [['text:missing'], ['png:' + str(tmp / 'missing')], ['reset', good],
                [good, 'reset'], [good, 'reset', 'text:missing'], [good] * 9, ['invalid']]
    for parts in failures:
        bad = subprocess.run([exe, '--image-chat', '2', root, *parts], capture_output=True)
        assert bad.returncode == 1 and not bad.stdout, parts
    bad = subprocess.run([exe, '--image-chat', '2048', root, good], capture_output=True)
    assert bad.returncode == 1 and not bad.stdout and b'capacity' in bad.stderr
    print('PASS image admission failures=8')

    projections = project(pixels, root, encoded=encoded)
    prompts, mappings, command = [], [], []
    orders = [(key,) for key in paths] if single else [tuple(paths), tuple(reversed(paths))]
    for order in orders:
        chunks = [ImageChunk(image=paths[key].read_bytes()) for key in order]
        parts = ['png:' + str(paths[key]) for key in order]
        # Tekken moves a single trailing picture before the caption.
        caption = 0 if single else len(parts)
        chunks.insert(caption, TextChunk(text='aab'))
        parts.insert(caption, 'text:aab')
        ref = processor.encode_chat_completion(
            ChatCompletionRequest(messages=[UserMessage(content=chunks)]))
        ids = list(ref.tokens)
        slots = [i for i, token in enumerate(ids) if token == 10]
        if single:
            assert slots == [14] and ids[15:] == [13, 1097, 1419, 4]
        else:
            assert len(slots) == 30 and ids.count(12) == 6 and ids.count(13) == 2
        vectors = np.concatenate([projections[key] for key in order])
        assert vectors.shape == (len(slots), 3072)
        mappings.append(dict(zip(slots, vectors)))
        prompts.append(ids)
        if command:
            command.append('reset')
        command.extend(parts)
    assert len(prompts[0]) == len(prompts[1])
    if single:
        assert prompts[0] == prompts[1]
    trace_path = tmp / 'trace'
    drain()
    output = subprocess.check_output(
        [exe, '--image-chat', '2', root, *command, 'reset', *command],
        env=dict(os.environ, KESTREL_STEP_TRACE=str(trace_path)), text=True)
    drain()
    ids = [list(map(int, line.split())) for line in output.splitlines()]
    assert len(ids) == 4 and ids[:2] == ids[2:] and all(len(row) == 2 for row in ids)
    histories = [prompt + [row[0]] for prompt, row in zip(prompts, ids[:2])]
    length = len(histories[0])
    positions = 2 * length
    rows = np.memmap(trace_path, '<f4', 'r').reshape(2, positions, 248 * 3072 + 262144)
    assert np.isfinite(rows).all()
    assert np.array_equal(rows[0].view('<u4'), rows[1].view('<u4'))
    print('PASS reset positions', positions, 'ids', ids[:2], 'trace', digest(rows[0]), flush=True)
    trace = rows[0, :, :247*3072].reshape(positions, 247, 3072)
    weights = output_weights(root)
    for j, prompt in enumerate(prompts):
        for pos, token in enumerate(prompt):
            row = (mappings[j][pos] if token == 10
                   else unpack(weights['tok_embeddings.weight'][token]))
            np.testing.assert_array_equal(trace[j*length+pos, :3], np.tile(row, (3, 1)))
    swapped = np.stack(list(mappings[0].values())) != np.stack(list(mappings[1].values()))
    assert np.all(np.any(swapped, axis=1))
    delta = np.abs(rows[0, length-2, -262144:] - rows[0, -2, -262144:])
    assert delta.max() > 2e-4
    if single:
        pos = prompts[0].index(10)
        difference = rows[0, :length].view('<u4') != rows[0, length:].view('<u4')
        assert np.flatnonzero(difference.any(axis=1))[0] == pos
        assert np.array_equal(trace[pos + 1, :3], trace[length + pos + 1, :3])
        print('PASS identical tokens first_changed_position', pos, 'equal_leading_rows', pos)
    print('PASS placeholders', sum(map(len, mappings)),
          'controls', sum(p.count(12) + p.count(13) for p in prompts), 'swapped_values', swapped.sum(),
          'last_prompt_logit_delta', delta.max(), flush=True)
    params = json.loads((root / 'params.json').read_text())
    eps = params['norm_eps']
    plan = stages(params['hybrid_layer_pattern'])
    assert eps == 1e-5 and len(plan) == 72
    states = compare_prefix(root, plan, trace, histories, eps, image_rows=mappings)
    best = compare_readout(rows[0], weights, states, eps)
    np.testing.assert_array_equal(best.reshape(2, length)[:, -2:], ids[:2])
    print('PASS image chat greedy', ids[:2], 'stages=72 reset=bitwise')
    if test_chunks:
        check_chunks(exe, root, tmp, command, ids, rows[0], single)
    if pair:
        check_pair(exe, root, tmp, command, ids, rows[0], single)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--single', action='store_true')
    parser.add_argument('--chunks', action='store_true')
    parser.add_argument('--pair', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        audit(args.exe, args.pixels, args.checkpoint, Path(tmp), args.single, args.chunks, args.pair)
