"""Paired depth experiment on the real Nano target, recorded by default."""
import argparse
import json
import os
from pathlib import Path
import statistics
import tempfile
from time import perf_counter_ns

from recursive_paths import GREEDY, LIMIT, PROMPT, capture_policy, decode_costs, policy_records


def check_sample(p, policy, elapsed, *, live, timed):
    """Check one complete process observation before it can enter a rotation."""
    assert p.stdout == ' '.join(map(str, GREEDY)) + '\n', p.stdout
    reports = list(policy_records(p.stderr, 'policy='))
    if policy is None:
        assert not reports, reports
        return
    line, = reports
    row = {}
    for field in line.split():
        key, sep, value = field.partition('=')
        assert sep and value and key not in row, field
        row[key] = value

    required = {'policy', 'decode_ns', 'decision_ns', 'calls', 'proposed', 'accepted', 'depths'}
    # In live mode the off arm never constructs a draft source.
    if live and policy != 'off':
        required.update(('draft_ns', 'verify_ns', 'batch_calls', 'batch_rows'))
    if timed:
        required.add('keeps')
        phases = ('plain', 'snapshot', 'stage', 'rollback', 'replay', 'correction', 'bonus')
        required.update(f'{phase}_{suffix}' for phase in phases for suffix in ('count', 'ns'))
    assert row.keys() == required, (policy, required ^ row.keys())
    assert row['policy'] == policy
    draft, verify, decision, decode = decode_costs(row, live=live)
    assert 0 < decode <= elapsed, (decode, elapsed)

    def number(text):
        assert text.isascii() and text.isdecimal(), text
        return int(text)

    def sequence(name):
        text = row.pop(name)
        assert text.endswith(','), text
        return list(map(number, text[:-1].split(',')))

    row.pop('policy')
    depths = sequence('depths')
    keeps = sequence('keeps') if timed else None
    metrics = {k: number(v) for k, v in row.items()}
    assert len(depths) == metrics['calls'] and sum(depths) == metrics['proposed']
    assert all(d <= 3 for d in depths) and depths[0] == 0
    assert metrics['accepted'] <= metrics['proposed']
    if policy == 'off':
        assert not sum(depths)
    elif policy == 'fixed':
        assert max(depths) == 3
    else:
        assert policy == 'cpu' and sum(depths) and decision > 0
    if timed:
        assert len(keeps) == len(depths) and sum(keeps) == metrics['accepted']
        assert all(k <= d for k, d in zip(keeps, depths))
        metrics['keeps'] = keeps
        assert metrics['plain_ns'] + draft + verify + decision <= decode
        assert sum(metrics[k + '_ns'] for k in phases if k != 'plain') <= verify
    return dict(metrics, depths=depths, elapsed_ns=elapsed)


def recorded_rows(policy, candidates, result):
    """Replay the committed prefix even for timed samples without a trace."""
    index = list(range(PROMPT))
    cursor, hits = PROMPT, 0
    for depth in result['depths']:
        pos = len(index) - PROMPT
        assert pos < LIMIT, (pos, depth)
        available = min(3, LIMIT - pos) if pos else 0
        assert depth <= available and (policy != 'fixed' or depth == available), (pos, depth)
        keep = 0
        while keep < depth and candidates[pos - 1 + keep] == GREEDY[pos + keep]:
            keep += 1
        hits += keep
        if keep < depth:
            # A refused trial replays accepted inputs from the saved boundary.
            cursor += depth
        count = min(keep + 1, LIMIT - pos)
        index.extend(range(cursor, cursor + count))
        cursor += count
    assert hits == result['accepted'] and len(index) == PROMPT + LIMIT, result
    return index, cursor


def experiment(exe, root, tmp, live=None, *, round_timing=False):
    import numpy as np
    from PIL import Image
    from mtp_target import PROPOSALS
    from text_recovery import drain
    from vision_history import COLORS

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
        env.pop('KESTREL_CPU_TRACE', None)
        if timed:
            env['KESTREL_ROUND_TIMING'] = '1'
        if trace:
            env['KESTREL_STEP_TRACE'] = str(trace)
        if draft:
            env['KESTREL_DRAFT_TRACE'] = str(draft)
        drain()
        start = perf_counter_ns()
        p = capture_policy([*args, *prompt], env)
        elapsed = perf_counter_ns() - start
        return check_sample(p, policy, elapsed, live=bool(live), timed=timed)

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
        index, cursor = recorded_rows(policy, candidates, result)
        assert cursor == len(actual)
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
                else:
                    recorded_rows(policy, candidates, data)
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
