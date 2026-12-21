"""Check short discarded branches across identical v15 IDs with different images."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from text_recovery import drain
from vision_answer import run, verify
from vision_history import COLORS, audit as histories
from vision_history_rows import audit as projections
from vision_turns import commands, replay


def check_branch(exe, root, path, parts, initial, fresh, discarded):
    # The final prediction has not yet been consumed by the model.
    limit = discarded + 1
    args = [exe, '--image-rewind', '2', root, str(limit)]
    for i, request in enumerate(parts * 2):
        if i:
            args.append('reset')
        args.extend(request)
    drain()
    output = subprocess.check_output(args, text=True,
                                     env=dict(os.environ, KESTREL_STEP_TRACE=str(path)))
    drain()
    answers = [list(map(int, line.split())) for line in output.splitlines()]
    ids, history = fresh
    expected = []
    for first, last in zip(initial, ids):
        expected.extend([first[1][:limit], last])
    assert answers == expected * 2
    size = history.shape[1] + discarded
    rows = np.memmap(path, '<u4', 'r').reshape(2, 2, size, history.shape[2])
    for j, (seq, generated, trace) in enumerate(initial):
        prefix = len(seq) - len(generated) + 1
        end = prefix + discarded
        assert np.array_equal(trace[:prefix].view('<u4'), history[j, :prefix].view('<u4'))
        for repeat in rows:
            assert np.array_equal(repeat[j, :end], trace[:end].view('<u4'))
            assert np.array_equal(repeat[j, end:], history[j, prefix:].view('<u4'))
    print('PASS branch', path.name, 'discarded', discarded, 'positions', 4 * size,
          'reset=bitwise', flush=True)


def audit(exe, pixels, root, tmp):
    prompts = histories(root)
    paths = {}
    for key, color in COLORS.items():
        path = tmp / (key + '.png')
        Image.new('RGB', (28, 28), color).save(path)
        paths[key] = 'png:' + str(path)
    initial, runs = [], []
    for old in ('A', 'B'):
        first = commands(paths, old, None)[0]
        prompt = prompts[old, None][:19]
        assert prompt[-1] == 4
        result = run(exe, root, tmp / old, first, prompt, 5)
        assert len(result[1]) == 5 and 2 not in result[1]
        initial.append(result)
        runs.append((result, old))

    baseline = None
    for new in ('B', 'A'):
        pair = [('A', new), ('B', new)]
        parts = [commands(paths, *key)[2] for key in pair]
        assert all(prompts[key] == prompts['A', 'B'] for key in pair)
        fresh = replay(exe, root, tmp / ('fresh-' + new), parts, len(prompts[pair[0]]) + 1, 2)
        ids, history = fresh
        if baseline is None:
            baseline = history[0]
        for j, key in enumerate(pair):
            assert ids[j] == [34, 1073]
            runs.append(((prompts[key] + ids[j][:-1], ids[j], history[j]), key))
            if key != ('A', 'B'):
                changed = baseline.view('<u4') != history[j].view('<u4')
                pos = np.flatnonzero(changed.any(axis=1))[0]
                assert pos == (14 if key[0] == 'B' else 23)
                delta = np.abs(baseline[-2, -262144:] - history[j, -2, -262144:]).max()
                assert delta > 2e-4
                print('PASS image swap', key, 'first', pos, 'last_prompt_delta', delta, flush=True)
        for count in (0, 1, 3, 4):
            check_branch(exe, root, tmp / f'{new}-{count}', parts, initial, fresh, count)

    # Every shorter branch is a bitwise prefix of one of the two full branches.
    verify(root, projections(pixels, root), runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        audit(args.exe, args.pixels, args.checkpoint, Path(tmp))
