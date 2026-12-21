"""Replay single draft proposals on the SM120 target, including the discarded rows."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from text_recovery import drain
from vision_answer import rewind, run, verify
from vision_history import COLORS, audit as histories
from vision_history_rows import audit as projections
from vision_turns import commands


# Sealed first-answer panel from basalt-28qcqm30. Zero-based target predictions.
GREEDY = [34, 1073, 2731, 14852, 1376, 3236, 6040, 3515, 1418, 1097, 1419, 4784]
PROPOSALS = [1073, 2731, 14852, 1376, 3236, 1418, 1063, 1418, 1097, 1419, 4784]


def audit(exe, pixels, root, text_only, tmp):
    prompt = histories(root)['A', None]
    path = tmp / 'image.png'
    Image.new('RGB', (28, 28), COLORS['A']).save(path)
    parts, _, history = commands({'A': 'png:' + str(path)}, 'A', None)
    count = len(GREEDY)
    command = [exe, '--image-trial', str(count), root]
    for invalid in ('', '10', '262144', '1073,', '1073,,1234', ','.join(map(str, PROPOSALS))):
        bad = subprocess.run([*command, invalid, *parts], capture_output=True)
        assert bad.returncode == 1 and not bad.stdout, invalid

    bad = subprocess.run([text_only, '--image-trial', str(count), root, '1073', *parts],
                         capture_output=True)
    assert bad.returncode == 1 and not bad.stdout
    assert b'image generation requires KESTREL_TEKKEN and KESTREL_PNG' in bad.stderr
    print('PASS invalid trials=6 text_only=1', flush=True)
    clean = run(exe, root, tmp / 'clean', parts, prompt[:19], count)
    seq, ids, trace = clean
    assert ids == GREEDY and len(seq) == 30
    runs = [(clean, 'A')]
    # The final proposal predicts the last output. It cannot be consumed.
    candidates = PROPOSALS[:-1]
    rejected = [i for i, token in enumerate(candidates, 1) if token != ids[i]]
    assert rejected == [6, 7]
    output = tmp / 'trials'
    drain()
    result = subprocess.check_output(
        [*command, ','.join(map(str, candidates)), *parts, 'reset', *parts],
        text=True, env=dict(os.environ, KESTREL_STEP_TRACE=str(output)))
    drain()
    assert [list(map(int, line.split())) for line in result.splitlines()] == [ids] * 2
    rows = np.memmap(output, '<f4', 'r').reshape(2, len(seq) + len(rejected), trace.shape[1])
    assert np.isfinite(rows).all()
    np.testing.assert_array_equal(rows[0].view('<u4'), rows[1].view('<u4'))

    # A rejected candidate occupies a diagnostic row, never a committed slot.
    trial_rows = [19 + i + offset for offset, i in enumerate(rejected)]
    committed = np.delete(rows[0], trial_rows, axis=0)
    np.testing.assert_array_equal(committed.view('<u4'), trace.view('<u4'))
    for index, pos in zip(rejected, trial_rows):
        keep = 19 + index
        proposal = candidates[index-1]
        wrong = np.vstack([committed[:keep], rows[0, pos]])
        scores = wrong[-1, -262144:]
        assert not np.allclose(scores, trace[keep, -262144:], atol=2e-4, rtol=2e-4)
        runs.append(((seq[:keep] + [proposal], [int(scores.argmax())], wrong), 'A'))
        print('PASS target reject index', index, 'proposal', proposal, 'target', ids[index],
              'keep', keep, 'suffix', len(trace)-keep, 'reset=bitwise', flush=True)
    print('PASS target trials', len(candidates), 'rejected', len(rejected),
          'committed=bitwise', len(committed), flush=True)

    # The original history rewind shares the same snapshot and restore path.
    follow = run(exe, root, tmp / 'follow', history, prompt, 2)
    assert follow[1] == [34, 1073] and len(prompt) == 31
    rewind(exe, root, tmp / 'rewind', history, clean, follow, 19, count)
    runs.append((follow, 'A'))
    verify(root, projections(pixels, root), runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix')
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('text_only')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        audit(args.prefix, args.pixels, args.checkpoint, args.text_only, Path(tmp))
