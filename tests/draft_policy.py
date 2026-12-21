"""Paired depth experiment on the real Nano target, recorded by default."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
from time import perf_counter_ns

import numpy as np
from PIL import Image

from mtp_target import GREEDY, PROPOSALS
from text_recovery import drain
from vision_history import COLORS


def experiment(exe, root, tmp, live=None, *, round_timing=False):
    picture = tmp / 'a.png'
    Image.new('RGB', (28, 28), COLORS['A']).save(picture)
    prompt = ['text:aab', 'png:' + str(picture)]
    candidates = PROPOSALS[:-1]
    batch = 'live' if live else ','.join(map(str, candidates))
    assert len(GREEDY) == 12 and len(candidates) == 10

    def run(policy, trace=None, draft=None, *, timed=False):
        args = [exe, '--image-answer', '12', root]
        if policy:
            args = [exe, '--image-policy', '12', root, policy, '3', batch]
        env = os.environ.copy()
        env.pop('KESTREL_STEP_TRACE', None)
        env.pop('KESTREL_DRAFT_TRACE', None)
        env.pop('KESTREL_INTERRUPT_TRIALS', None)
        env.pop('KESTREL_ROUND_TIMING', None)
        env.pop('KESTREL_COMMIT_STREAM', None)
        if timed:
            env['KESTREL_ROUND_TIMING'] = '1'
        if trace:
            env['KESTREL_STEP_TRACE'] = str(trace)
        if draft:
            env['KESTREL_DRAFT_TRACE'] = str(draft)
        drain()
        start = perf_counter_ns()
        p = subprocess.run([*args, *prompt], text=True, capture_output=True, env=env)
        elapsed = perf_counter_ns() - start
        assert p.returncode == 0, p.stderr[-600:]
        assert list(map(int, p.stdout.split())) == GREEDY
        if not policy:
            return
        line, = [s for s in p.stderr.splitlines() if s.startswith('policy=')]
        data = dict(re.findall(r'(\w+)=([\w,]+)', line))
        assert data.pop('policy') == policy
        depths = list(map(int, data.pop('depths').rstrip(',').split(',')))
        assert ('keeps' in data) == timed
        keeps = data.pop('keeps', None)
        metrics = {k: int(v) for k, v in data.items()}
        if timed:
            metrics['keeps'] = list(map(int, keeps.rstrip(',').split(',')))
        assert len(depths) == metrics['calls'] and sum(depths) == metrics['proposed']
        assert all(0 <= d <= 3 for d in depths) and depths[0] == 0
        if policy == 'off':
            assert not sum(depths)
        elif policy == 'fixed':
            assert max(depths) == 3
        else:
            assert sum(depths) and metrics['decision_ns'] > 0
        return dict(metrics, depths=depths, elapsed_ns=elapsed)

    def rows(path):
        return np.memmap(path, '<u4', 'r').reshape(-1, 248 * 3072 + 262144)

    run(None, tmp / 'clean')
    clean = rows(tmp / 'clean')
    assert len(clean) == 30
    policies = ['off', 'fixed', 'cpu']
    for policy in policies:
        draft = tmp / (policy + '.scores') if live and policy != 'off' else None
        result = run(policy, tmp / policy, draft, timed=round_timing)
        actual = rows(tmp / policy)
        if live:
            live.check(policy, clean, actual, draft, result)
            if draft:
                # No target trace means prefill must still supply the right hidden rows.
                scores = tmp / (policy + '.prefill')
                live.check(policy, clean, None, scores, run(policy, draft=scores))
            continue
        # A refused trial replays its accepted inputs from the saved boundary.
        index = list(range(19))
        cursor = 19
        hits = 0
        for depth in result['depths']:
            pos = len(index) - 19
            keep = 0
            while keep < depth and candidates[pos - 1 + keep] == GREEDY[pos + keep]:
                keep += 1
            hits += keep
            if keep < depth:
                cursor += depth
            count = min(keep + 1, 11 - pos)
            index.extend(range(cursor, cursor + count))
            cursor += count
        assert hits == result['accepted'] and cursor == len(actual) and len(index) == 30
        for pos, row in enumerate(index):
            np.testing.assert_array_equal(actual[row], clean[pos])
        print('PASS committed rows', policy, len(index), 'trial rows', cursor - len(index),
              result['depths'], flush=True)

    if live:
        live.verify()
    # Rotate order. One process per observation, including startup and teardown.
    samples = {p: [] for p in policies}
    for shift in range(len(policies)):
        for i, policy in enumerate(policies[shift:] + policies[:shift]):
            # Alternate which side runs first. Keep synchronized measurements
            # out of the normal end-to-end summary.
            order = [False, True] if round_timing else [False]
            for timed in (reversed(order) if i % 2 else order):
                data = run(policy, timed=timed)
                if live:
                    live.check(policy, clean, None, None, data)
                if not timed:
                    samples[policy].append(data)
                print('PROFILE' if timed else 'SAMPLE', policy, json.dumps(data), flush=True)
    for policy, group in samples.items():
        ns = statistics.median(s['elapsed_ns'] for s in group)
        decisions = sum(s['decision_ns'] for s in group) / sum(s['calls'] for s in group)
        print('SUMMARY', policy, 'median_ms', ns / 1e6, 'tok_s', 12e9 / ns,
              'mean_decision_ns', decisions, 'decode_ms',
              statistics.median(s['decode_ns'] for s in group) / 1e6, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        experiment(args.exe, args.checkpoint, Path(folder))
