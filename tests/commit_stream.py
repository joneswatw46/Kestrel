"""Compare live policy line delivery with synchronized group delivery on SM120."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import monotonic_ns

from PIL import Image

from cpu_rounds import replay
from mtp_recursive import COLORS, GREEDY
from recursive_paths import check_path
from text_recovery import drain


# EVD-109 includes the discarded target rows, not just the answer.
TRACES = {
    'answer': (30, '866b775f64b72dc1a213c6b349e23e5c638b26c31da8e8c6c8e2a9f2e3371008'),
    'fixed': (39, '95518851c0ea090c902e6635efab8f6229e3f7a9153c10076225517602842c9b'),
    'cpu': (31, '5e071f52d490bda7f1b22cc121f628a6c66c1da066b639c4b4bad884f6f8e936'),
}
# Expected depths, accepted totals and cumulative ends from the EVD-107 panel.
POLICIES = {
    'off': ([0] * 11, 0, [*range(1, 11), 12]),
    'fixed': ([0, 3, 3, 3, 3, 1], 6, [1, 5, 7, 8, 10, 12]),
    'cpu': ([0, 1, 0, 0, 0, 0, 1, 0, 0, 0], 1, [1, *range(3, 11), 12]),
}


def run(exe, checkpoint, prompt, policy, stream, trace=None, *, cpu_trace=False):
    env = os.environ.copy()
    env.pop('KESTREL_CPU_TRACE', None)
    if cpu_trace:
        assert trace and policy == 'cpu'
        env['KESTREL_CPU_TRACE'] = '1'
    for name in ('STEP_TRACE', 'DRAFT_TRACE', 'INTERRUPT_TRIALS', 'ROUND_TIMING', 'COMMIT_STREAM'):
        env.pop('KESTREL_' + name, None)
    if trace:
        env['KESTREL_STEP_TRACE'] = str(trace)
    if stream:
        env['KESTREL_COMMIT_STREAM'] = '1'
    args = [exe, '--image-answer', '12', checkpoint]
    if policy != 'answer':
        args = [exe, '--image-policy', '12', checkpoint, policy, '3', 'live']
    drain()
    events, received = [], []
    output = b''
    with tempfile.TemporaryFile() as err:
        start = monotonic_ns()
        with subprocess.Popen([*args, *prompt, 'reset', *prompt], bufsize=0,
                              stdout=subprocess.PIPE, stderr=err, env=env) as child:
            while data := os.read(child.stdout.fileno(), 4096):
                stamp = monotonic_ns() - start
                # Timestamp the delimiter. A split read does not deliver a full ID
                # until its space/newline arrives. Keep coalesced reads intact.
                count = data.count(b' ') + data.count(b'\n')
                events.append([stamp, len(data), count])
                received.extend([stamp] * count)
                output += data
            rc = child.wait()
            elapsed = monotonic_ns() - start
        err.seek(0)
        log = err.read().decode()
    drain()
    assert rc == 0 and output == (' '.join(map(str, GREEDY)) + '\n').encode() * 2, (rc, output, log)
    rows = [dict(field.split('=', 1) for field in line.split())
            for line in log.splitlines() if line.startswith('policy=')]
    if cpu_trace:
        # Persist both inputs before the first assertion, even on failure.
        print('CPU_TRACE', json.dumps(rows), flush=True)
    assert len(rows) == (0 if policy == 'answer' else 2), rows
    if not cpu_trace:
        assert all('cpu_rounds' not in row for row in rows)
    # Check both sides of reset before comparing either to the fixed panel.
    paths = []
    for i, row in enumerate(rows):
        assert row['policy'] == policy and 'keeps' not in row
        try:
            observed = list(map(int, row['depths'].removesuffix(',').split(',')))
            check_path(row, observed, replay(row) if cpu_trace else None)
            paths.append(observed)
        except (AssertionError, KeyError, ValueError) as reason:
            raise AssertionError(dict(request=i, stream=stream, reports=rows)) from reason
    commits = []
    for i, (row, observed) in enumerate(zip(rows, paths)):
        depths, accepted, ends = POLICIES[policy]
        # Adaptive decisions depend on elapsed time. Preserve both reports
        # on failure, including which side of the reset diverged.
        assert observed == depths, dict(request=i, stream=stream, expected=depths,
                                        observed=observed, reports=rows)
        assert (int(row['proposed']), int(row['accepted'])) == (sum(depths), accepted)
        assert ('commits' in row) == stream
        if stream:
            # On this Linux build steady_clock and CLOCK_MONOTONIC share an
            # epoch. Reject samples that don't satisfy the causal bounds.
            pairs = [tuple(map(int, p.split(':'))) for p in row['commits'].rstrip(',').split(',')]
            assert [end for end, _ in pairs] == ends, pairs
            last = commits[-1][1] if commits else 0
            begin = 12 * i
            for end, stamp in pairs:
                offset = stamp - start
                assert last < offset <= received[begin] <= elapsed, (pairs, received)
                begin = 12 * i + end
                commits.append([begin, offset])
                last = offset
    if trace:
        rows_per_answer, expected = TRACES['answer' if policy == 'off' else policy]
        size = rows_per_answer * 1024000 * 4
        with trace.open('rb') as src:
            raw = src.read(size)
            assert len(raw) == size and src.read() == raw
        assert hashlib.sha256(raw).hexdigest() == expected
        print('PASS trace', policy, rows_per_answer, expected, flush=True)
    return dict(policy=policy, stream=stream, pid=child.pid, ppid=os.getpid(), start_ns=start,
                elapsed_ns=elapsed, events=events, commits=commits,
                decode_ns=[int(r['decode_ns']) for r in rows],
                decision_ns=[int(r['decision_ns']) for r in rows])


def experiment(exe, checkpoint, tmp, *, cpu_trace=False):
    image = tmp / 'a.png'
    Image.new('RGB', (28, 28), COLORS['A']).save(image)
    prompt = ['text:aab', 'png:' + str(image)]
    policies = list(POLICIES)
    for policy in ['answer', *policies]:
        run(exe, checkpoint, prompt, policy, policy != 'answer', tmp / 'trace',
            cpu_trace=cpu_trace and policy == 'cpu')
    for shift in range(3):
        for j, policy in enumerate(policies[shift:] + policies[:shift]):
            first = bool((shift + j) % 2)
            for stream in (first, not first):
                row = run(exe, checkpoint, prompt, policy, stream)
                print('PAIR', json.dumps(dict(rotation=shift + 1, **row)), flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions are required')
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint')
    parser.add_argument('--cpu-trace', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        experiment(args.exe, args.checkpoint, Path(directory), cpu_trace=args.cpu_trace)
