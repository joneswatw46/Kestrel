"""Replay v15 histories from scratch and check every position, including earlier turns."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from hybrid_forward import compare_prefix
from hybrid_map import stages
from prefix import unpack
from text_logits import compare_readout, output_weights
from text_recovery import drain
from vision_history import COLORS, audit as histories
from vision_history_rows import audit as projections
from vision_project import digest


def commands(paths, old, new):
    first = ['text:aab', paths[old]]
    second = first + ['reply:aab', 'text:你好']
    if new:
        second.append(paths[new])
    return first, second, second + ['reply:你好', 'text:aab']


def reject(exe, root, picture):
    cases = [['reply:aab', picture], [picture, 'reply:'], [picture, 'reply:aab'],
             [picture, 'reply:aab', 'text:'], [picture, 'reply:aab', 'reply:aab', picture],
             [picture, 'reset', picture, 'reply:aab'], [picture, 'reply:aab'] * 8 + [picture],
             [picture, 'reply:' + ' a' * 2048, 'text:aab']]
    for parts in cases:
        bad = subprocess.run([exe, '--image-history', '1', root, *parts], capture_output=True)
        assert bad.returncode == 1 and not bad.stdout, parts
    for mode in ('--image-chat', '--image-chunks', '--image-pair'):
        args = [] if mode == '--image-chat' else ['14']
        bad = subprocess.run([exe, mode, '1', root, *args, picture, 'reply:aab', 'text:aab'],
                             input=b'', capture_output=True)
        assert bad.returncode == 1 and not bad.stdout and b'expected text:' in bad.stderr
    print('PASS history admission failures', len(cases), 'single-turn modes unchanged=3')


def replay(exe, root, path, parts, size, count):
    command = [exe, '--image-history', str(count), root]
    # Repeat both requests in the same process. At most eight PNG files in total.
    for i, request in enumerate(parts * 2):
        if i:
            command.append('reset')
        command.extend(request)
    drain()
    output = subprocess.check_output(command, env=dict(os.environ, KESTREL_STEP_TRACE=str(path)),
                                     text=True)
    drain()
    answers = [list(map(int, line.split())) for line in output.splitlines()]
    assert len(answers) == 4 and answers[:2] == answers[2:]
    assert all(len(row) == count and all(0 <= i < 262144 for i in row) for row in answers)
    rows = np.memmap(path, '<f4', 'r').reshape(2, 2, size, 248 * 3072 + 262144)
    assert np.isfinite(rows).all()
    assert np.array_equal(rows[0].view('<u4'), rows[1].view('<u4'))
    print('PASS replay', size, 'ids', answers[:2], 'reset=bitwise', digest(rows[0]), flush=True)
    return answers[:2], rows[0]


def audit(exe, pixels, root, tmp):
    prompts = histories(root)
    vectors = projections(pixels, root)
    paths = {}
    for tag, color in COLORS.items():
        path = tmp / (tag + '.png')
        Image.new('RGB', (28, 28), color).save(path)
        paths[tag] = 'png:' + str(path)
    reject(exe, root, paths['A'])

    keys = [('A', None), ('B', None), ('A', 'B'), ('B', 'B'), ('A', 'A'), ('B', 'A')]
    traces, answers, tips = {}, {}, {}
    for i in range(0, len(keys), 2):
        pair = keys[i:i+2]
        args = [commands(paths, *k) for k in pair]
        lengths = [19, 25 if i == 0 else 27, 31 if i == 0 else 33]
        assert prompts[pair[0]] == prompts[pair[1]] and len(prompts[pair[0]]) == lengths[2]
        ids, block = replay(exe, root, tmp / f'full{i}', [a[2] for a in args], lengths[2]+1, 2)
        for j, key in enumerate(pair):
            traces[key], answers[key] = block[j], ids[j]
        for turn, length in enumerate(lengths[:2]):
            if turn == 0 and i:
                for key in pair:
                    original = (key[0], None)
                    assert np.array_equal(traces[key][:length].view('<u4'),
                                          traces[original][:length].view('<u4'))
                    tips[key, length] = tips[original, length]
                continue
            ids, short = replay(exe, root, tmp / f'turn{i}-{turn}', [a[turn] for a in args], length, 1)
            for j, key in enumerate(pair):
                assert np.array_equal(short[j].view('<u4'), traces[key][:length].view('<u4'))
                tips[key, length] = ids[j][0]

    base = ('A', 'B')
    for key, pos in [(('B', 'B'), 14), (('A', 'A'), 23), (('B', 'A'), 14)]:
        assert prompts[key] == prompts[base]
        changed = traces[key].view('<u4') != traces[base].view('<u4')
        assert np.flatnonzero(changed.any(axis=1))[0] == pos
        delta = np.abs(traces[key][-2, -262144:] - traces[base][-2, -262144:]).max()
        assert delta > 2e-4
        print('PASS swap', key, 'first', pos, 'last_prompt_logit_delta', delta, flush=True)

    params = json.loads((root / 'params.json').read_text())
    eps = params['norm_eps']
    plan = stages(params['hybrid_layer_pattern'])
    assert eps == 1e-5 and len(plan) == 72
    weights = output_weights(root)
    sequences, mappings = [], []
    for key in keys:
        seq = prompts[key] + answers[key][:1]
        mapping = {14: vectors[key[0]]}
        if key[1]:
            mapping[23] = vectors[key[1]]
        for pos, token in enumerate(seq):
            row = mapping[pos] if token == 10 else unpack(weights['tok_embeddings.weight'][token])
            np.testing.assert_array_equal(traces[key][pos, :3*3072], np.tile(row, 3))
        sequences.append(seq)
        mappings.append(mapping)
    rows = np.concatenate([traces[key] for key in keys])
    assert len(rows) == 200
    trace = rows[:, :247*3072].reshape(len(rows), 247, 3072)
    states = compare_prefix(root, plan, trace, sequences, eps, image_rows=mappings)
    best = compare_readout(rows, weights, states, eps)
    start = 0
    for key, seq in zip(keys, sequences):
        for length in (19, 27 if key[1] else 25):
            assert best[start+length-1] == tips[key, length]
        start += len(seq)
        np.testing.assert_array_equal(best[start-2:start], answers[key])
    print('PASS history stages=72 positions=200 earlier_turns=12 reset=bitwise', digest(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        audit(args.exe, args.pixels, args.checkpoint, Path(tmp))
