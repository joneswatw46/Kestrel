"""Live Nano source against independent target histories, including discarded rows."""
import argparse
from pathlib import Path
import struct
import tempfile

import numpy as np
from PIL import Image

from draft_policy import experiment
from mtp_recursive import (ANCHORS, COLORS, GREEDY, check_reference, digest, drafts,
                           histories, projections, recursive_rows, run, target, verify)


class Panel:
    def __init__(self, exe, pixels, root, tmp):
        self.root, self.pixels = root, pixels
        path = tmp / 'image.png'
        Image.new('RGB', (28, 28), COLORS['A']).save(path)
        parts = ['text:aab', 'png:' + str(path)]
        prompt = histories(root)['A', None][:19]
        clean = run(exe, root, tmp / 'baseline', parts, prompt, len(GREEDY))
        self.seq, ids, self.trace = clean
        assert ids == GREEDY
        assert digest(self.trace) == '866b775f64b72dc1a213c6b349e23e5c638b26c31da8e8c6c8e2a9f2e3371008'
        scores = drafts(exe, root, clean, return_scores=True)
        self.runs = target(exe, root, tmp, parts, clean, scores.argmax(2).tolist(),
                           live_scores=scores)
        # EVD-100 includes every embedding, layer and logit in the original branches.
        original = np.concatenate([sample[2] for sample, _ in self.runs])
        assert digest(original) == 'dc7ba271d41944a7fa7563890114cf313f6ff0354e8d4117ca9f3bd54f4976ff'
        print('PASS live anchors positions', len(original), digest(original), flush=True)
        self.scores = dict(zip(ANCHORS, scores))
        self.branches = {tuple(sample[0]): sample[2] for sample, _ in self.runs}
        # Any CPU decision or correction can shift the next seed. Reconstruct
        # all other possible three-step windows from the clean target history.
        tokens = self.seq[1:] + [ids[-1]]
        states = self.trace[:, 247*3072:248*3072]
        anchors = [p for p in range(18, 28) if p not in ANCHORS]
        windows = []
        for p in anchors:
            payload = b''.join(struct.pack('<II', i, tokens[i]) + states[i].tobytes()
                               + struct.pack('<I', 3 if i == p else 1) for i in range(p+1))
            windows.append(recursive_rows(exe, root, payload, p+3)[-3:])
        windows = np.stack(windows)
        check_reference(root, tokens, states, windows, anchors)
        self.scores.update(zip(anchors, windows['output']))

    def check(self, policy, clean, actual, draft, result):
        np.testing.assert_array_equal(clean, self.trace.view('<u4'))
        batches = [d for d in result['depths'] if d > 1]
        assert result.get('batch_calls', 0) == len(batches)
        assert result.get('batch_rows', 0) == sum(batches)
        index = list(range(19))
        cursor, hits = 19, 0
        scores = []
        for depth in result['depths']:
            pos = len(index) - 19
            assert 0 <= depth <= min(3, 11 - pos)
            if policy == 'fixed':
                assert depth == (min(3, 11 - pos) if pos else 0)
            keep = 0
            if depth:
                ref = self.scores[17 + pos][:depth]
                scores.append(ref)
                ids = ref.argmax(1).tolist()
                while keep < depth and ids[keep] == GREEDY[pos + keep]:
                    keep += 1
                if keep < depth:
                    # Include the entire rejected suffix, not just the mismatch.
                    key = tuple(self.seq[:len(index)] + ids)
                    if actual is not None:
                        branch = np.vstack([actual[index], actual[cursor:cursor+depth]]).view('<f4')
                        if key in self.branches:
                            assert branch.tobytes() == self.branches[key].tobytes()
                        else:
                            assert np.isfinite(branch).all()
                            best = int(branch[-1, -262144:].argmax())
                            self.runs.append(((list(key), [best], branch), 'A'))
                            self.branches[key] = branch
                    assert key in self.branches, ('unverified trial', pos, ids)
                    cursor += depth
            hits += keep
            count = min(keep + 1, 11 - pos)
            index.extend(range(cursor, cursor + count))
            cursor += count
        assert hits == result['accepted'] and len(index) == len(clean)
        if actual is not None:
            assert cursor == len(actual)
            np.testing.assert_array_equal(actual[index], clean)
        if draft:
            expected = np.concatenate(scores)
            assert draft.read_bytes() == expected.tobytes()
            print('PASS live scores', policy, 'target_trace', actual is not None,
                  'depths', result['depths'], 'hits', hits, 'values', expected.size,
                  digest(expected), flush=True)
        elif actual is not None:
            print('PASS live off', len(index), 'committed rows', flush=True)

    def verify(self):
        verify(self.root, projections(self.pixels, self.root), self.runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix')
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        panel = Panel(args.prefix, args.pixels, args.checkpoint, tmp)
        experiment(args.prefix, args.checkpoint, tmp, panel)
