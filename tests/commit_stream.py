"""Compare live policy line delivery with synchronized group delivery on SM120."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import monotonic_ns

from cpu_rounds import replay
from recursive_paths import GREEDY, check_path, check_rows, commit_stamps, decode_costs, histories


# EVD-109 includes the discarded target rows, not just the answer.
TRACES = {
    'answer': (30, '866b775f64b72dc1a213c6b349e23e5c638b26c31da8e8c6c8e2a9f2e3371008'),
    'fixed': (39, '95518851c0ea090c902e6635efab8f6229e3f7a9153c10076225517602842c9b'),
    'cpu': (31, '5e071f52d490bda7f1b22cc121f628a6c66c1da066b639c4b4bad884f6f8e936'),
}
ROW_BYTES = 1024000 * 4
# EVD-107, PASS batch anchor 23. The first 28 rows end at the last
# discarded proposal, before restoring the prompt and six committed IDs.
ANCHOR_23 = '61214268e7eae2b5665810ebdea3494d8ec364694a741d0c05f9a85cbea23f84'
# Expected depths, accepted totals and cumulative ends from the EVD-107 panel.
POLICIES = {
    'off': ([0] * 11, 0, [*range(1, 11), 12]),
    'fixed': ([0, 3, 3, 3, 3, 1], 6, [1, 5, 7, 8, 10, 12]),
    'cpu': ([0, 1, 0, 0, 0, 0, 1, 0, 0, 0], 1, [1, *range(3, 11), 12]),
}


def check_delivery(policy, stream, rc, output, stderr):
    """Require two complete answers and unambiguous, LF-terminated reports."""
    line = (' '.join(map(str, GREEDY)) + '\n').encode()
    expected = line * 2
    if rc or output != expected:
        # Count only the matching, delimited prefix. A final digit at EOF
        # doesn't deliver an ID, even when it was the last expected digit.
        offset = next((i for i, (x, y) in enumerate(zip(output, expected)) if x != y),
                      min(len(output), len(expected)))
        complete, pending = divmod(offset, len(line))
        raise AssertionError(dict(policy=policy, stream=stream, rc=rc, matched_bytes=offset,
                                  complete_lines=complete, pending_ids=line[:pending].count(b' '),
                                  output=output, stderr=stderr))
    rows = []
    try:
        for report in stderr.decode().splitlines(keepends=True):
            if not report.startswith('policy='):
                continue
            assert report.endswith('\n'), 'unterminated policy report'
            row = {}
            for field in report.split():
                key, value = field.split('=', 1)
                assert key not in row and value, field
                if key in ('depths', 'commits', 'cpu_rounds'):
                    assert value.endswith(',') and ',,' not in value, field
                row[key] = value
            assert row['policy'] == policy and ('commits' in row) == stream
            rows.append(row)
        assert len(rows) == (0 if policy == 'answer' else 2), 'policy report count'
    except (AssertionError, ValueError) as reason:
        raise AssertionError(dict(policy=policy, stream=stream, rc=rc, reports_read=len(rows),
                                  stderr=stderr)) from reason
    return rows


def pair_timings(policy, rows):
    """Preserve validated counters in request order, including the reset."""
    fields = ['decode_ns', 'decision_ns']
    # The ordinary paths have no live draft. Absence is distinct from
    # a measured zero and the old reports cannot supply missing counters.
    if policy in ('fixed', 'cpu'):
        fields.extend(('draft_ns', 'verify_ns'))
    return {key: [int(row[key]) for row in rows] for key in fields}


def check_intervals(decode_ns, received, commits):
    """Bound decoding by the final publish, never by the gap between reads."""
    if commits:
        ends = [stamp for end, stamp in commits if end % len(GREEDY) == 0]
        assert len(ends) == 2, commits
        bounds = [ends[0], ends[1] - ends[0]]
    else:
        # Both lines may arrive together. The first read is not a lower
        # bound on when the second request started. Charge only known work.
        bounds = [received[0], received[len(GREEDY)] - decode_ns[0]]
    for i, cost in enumerate(decode_ns):
        assert 0 <= cost <= bounds[i], dict(request=i, decode_ns=cost, bound_ns=bounds[i])


def complete_reference(exe, checkpoint, prompt, env, trace, reference):
    """Fill the one rejected window absent from the fixed-depth trace."""
    from text_recovery import drain

    path = trace.with_name('anchor-23')
    env = dict(env, KESTREL_STEP_TRACE=str(path))
    env.pop('KESTREL_CPU_TRACE', None)
    env.pop('KESTREL_COMMIT_STREAM', None)
    args = [exe, '--image-policy', '12', checkpoint, 'at=5', '3', 'live']
    drain()
    result = subprocess.run([*args, *prompt, 'reset', *prompt], env=env, capture_output=True)
    drain()
    rows = check_delivery('at=5', False, result.returncode, result.stdout, result.stderr)
    assert all(row['proposed'] == '3' and row['accepted'] == '0' for row in rows)
    assert result.stderr.count(b'proposed=3 accepted=0 ') == 2
    depths = [0] * 6 + [3] + [0] * 4
    with path.open('rb') as src:
        first = src.read(33 * ROW_BYTES)
        assert len(first) == 33 * ROW_BYTES and src.read(len(first) + 1) == first, 'anchor reset'
        digest = hashlib.sha256(memoryview(first)[:28 * ROW_BYTES]).hexdigest()
        assert digest == ANCHOR_23, ('anchor 23', digest)
        check_rows(io.BytesIO(first), ROW_BYTES, [depths], reference, record=True)


def run(exe, checkpoint, prompt, policy, stream, trace=None, *, cpu_trace=False, reference=None):
    from text_recovery import drain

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
        log = err.read()
    drain()
    rows = check_delivery(policy, stream, rc, output, log)
    if cpu_trace:
        # Persist both inputs before checking either CPU decision path.
        print('CPU_TRACE', json.dumps(rows), flush=True)
    if not cpu_trace:
        assert all('cpu_rounds' not in row for row in rows)
    # Check both sides of reset before comparing either to the fixed panel.
    paths = []
    previous_stamp = start
    for i, row in enumerate(rows):
        assert 'keeps' not in row
        try:
            observed = list(map(int, row['depths'].removesuffix(',').split(',')))
            if not cpu_trace:
                decode_costs(row)
            check_path(row, observed, replay(row) if cpu_trace else None, previous_stamp)
            if cpu_trace and stream:
                previous_stamp = commit_stamps(row)[-1]
            paths.append(observed)
        except (AssertionError, IndexError, KeyError, ValueError) as reason:
            raise AssertionError(dict(request=i, stream=stream, reports=rows)) from reason
    if cpu_trace:
        # A timing change may move the rollback point or the reset boundary.
        # Check both physical histories before enforcing the original depths.
        assert reference
        with trace.open('rb') as src:
            if any(key not in reference for depths in paths for key in histories(depths)):
                complete_reference(exe, checkpoint, prompt, env, trace, reference)
            sizes = check_rows(src, ROW_BYTES, paths, reference)
        print('CPU_TRACE_CHECKED rows', sizes, flush=True)
    commits = []
    for i, (row, observed) in enumerate(zip(rows, paths)):
        depths, accepted, ends = POLICIES[policy]
        # Adaptive decisions depend on elapsed time. Preserve both reports
        # on failure, including which side of the reset diverged.
        assert observed == depths, dict(request=i, stream=stream, expected=depths,
                                        observed=observed, reports=rows)
        assert (int(row['proposed']), int(row['accepted'])) == (sum(depths), accepted)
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
    timings = pair_timings(policy, rows)
    if rows:
        check_intervals(timings['decode_ns'], received, commits)
    if trace:
        rows_per_answer, expected = TRACES['answer' if policy == 'off' else policy]
        size = rows_per_answer * ROW_BYTES
        with trace.open('rb') as src:
            raw = src.read(size)
            assert len(raw) == size and src.read() == raw
        assert hashlib.sha256(raw).hexdigest() == expected
        if reference is not None and policy == 'fixed':
            check_rows(io.BytesIO(raw), ROW_BYTES, [paths[0]], reference, record=True)
        print('PASS trace', policy, rows_per_answer, expected, flush=True)
    return dict(policy=policy, stream=stream, pid=child.pid, ppid=os.getpid(), start_ns=start,
                elapsed_ns=elapsed, events=events, commits=commits, **timings)


def experiment(exe, checkpoint, tmp, *, cpu_trace=False):
    from PIL import Image
    from mtp_recursive import COLORS

    image = tmp / 'a.png'
    Image.new('RGB', (28, 28), COLORS['A']).save(image)
    prompt = ['text:aab', 'png:' + str(image)]
    policies = list(POLICIES)
    reference = {} if cpu_trace else None
    for policy in ['answer', *policies]:
        run(exe, checkpoint, prompt, policy, policy != 'answer', tmp / 'trace',
            cpu_trace=cpu_trace and policy == 'cpu', reference=reference)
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
    parser.add_argument('--cpu-trace', action='store_true',
                        help='verify CPU decisions and physical rows, replaying anchor 23 if needed')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        experiment(args.exe, args.checkpoint, Path(directory), cpu_trace=args.cpu_trace)
