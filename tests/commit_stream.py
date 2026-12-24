"""Compare live policy line delivery with synchronized group delivery on SM120."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from time import monotonic_ns

from cpu_rounds import replay
from recursive_paths import (GREEDY, check_anchor_report, check_path, check_rows, check_trace_row,
                             clear_replay_traces, commit_stamps, decode_costs, histories, ordinary_reports)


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
ANSWER = (' '.join(map(str, GREEDY)) + '\n').encode()


def check_delivery(policy, stream, rc, output, stderr):
    """Require two complete answers and unambiguous, LF-terminated reports."""
    line = ANSWER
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
    # Ordinary paired runs never enable indexed interruptions or phase
    # timing. Only the CPU diagnostic may add a per-round trace, on both
    # answers. Do not silently drop conflicting fields before comparison.
    fields = {'policy', 'calls', 'depths', 'proposed', 'accepted', 'decode_ns', 'decision_ns'}
    if policy != 'off':
        fields.update(('draft_ns', 'verify_ns', 'batch_calls', 'batch_rows'))
    if stream:
        fields.add('commits')
    try:
        for report in ordinary_reports(stderr.decode()):
            row = {}
            for field in report.split():
                key, value = field.split('=', 1)
                assert key not in row and value, field
                # int() also accepts signs, underscores and Unicode digits.
                # Check the native decimal spelling before any conversion.
                width = {'depths': 1, 'commits': 2, 'cpu_rounds': 6}.get(key)
                if width:
                    assert value.endswith(','), field
                    for entry in value[:-1].split(','):
                        parts = entry.split(':')
                        assert len(parts) == width and all(
                            n.isascii() and n.isdecimal() for n in parts), field
                elif key != 'policy':
                    assert value.isascii() and value.isdecimal(), field
                row[key] = value
            if not rows and policy == 'cpu' and 'cpu_rounds' in row:
                fields.add('cpu_rounds')
            assert row.keys() == fields, row.keys() ^ fields
            assert row['policy'] == policy
            if policy == 'at=5':
                # The missing anchor-23 reference must stage and reject one
                # three-token batch on each side of the reset.
                check_anchor_report(report, len(rows), anchor=5, depth=3, keep=0,
                                    live=True, trailing=4)
            rows.append(row)
        assert len(rows) == (0 if policy == 'answer' else 2), 'policy report count'
    except (AssertionError, ValueError) as reason:
        raise AssertionError(dict(policy=policy, stream=stream, rc=rc, reports_read=len(rows),
                                  stderr=stderr)) from reason
    return rows


def timing_fields(policy):
    # The ordinary paths have no live draft. Absence is distinct from
    # a measured zero and the old reports cannot supply missing counters.
    fields = ('decode_ns', 'decision_ns')
    if policy in ('fixed', 'cpu'):
        fields += ('draft_ns', 'verify_ns')
    return fields


def pair_timings(policy, rows):
    """Preserve validated counters in request order, including the reset."""
    return {key: [int(row[key]) for row in rows] for key in timing_fields(policy)}


def check_intervals(decode_ns, received, commits, *, seed_ns=0):
    """Bound each decode by its own publications, never by gaps between reads."""
    minimum = [seed_ns, seed_ns]
    if commits:
        ends = [stamp for end, stamp in commits if end % len(GREEDY) == 0]
        assert len(ends) == 2, commits
        bounds = [ends[0], ends[1] - ends[0]]
        # replay_policy measures elapsed before publish(true). Only the
        # earlier groups are guaranteed to fall inside the timed interval.
        for i in range(2):
            inside = [stamp for end, stamp in commits
                      if i * len(GREEDY) < end < (i + 1) * len(GREEDY)]
            if inside:
                minimum[i] += inside[-1] - inside[0]
    else:
        # Both lines may arrive together. The first read is not a lower
        # bound on when the second request started. Charge only known work.
        bounds = [received[0], received[len(GREEDY)] - decode_ns[0]]
    for i, cost in enumerate(decode_ns):
        assert minimum[i] <= cost <= bounds[i], dict(request=i, decode_ns=cost,
                                                     minimum_ns=minimum[i], bound_ns=bounds[i])


def check_events(policy, stream, elapsed, events, commits, decode_ns):
    """Replay pipe reads against the exact two answers, including split IDs."""
    expected = ANSWER * 2
    stamps = []
    for stamp, size, count in events:
        assert all(type(v) is int for v in (stamp, size, count))
        assert (stamps[-1] if stamps else 0) <= stamp <= elapsed and size > 0
        chunk = expected[len(stamps):len(stamps) + size]
        assert len(chunk) == size and chunk.count(b' ') + chunk.count(b'\n') == count
        stamps.extend([stamp] * size)
    assert len(stamps) == len(expected)
    # A delimiter completes an ID. Its first digit is already observable
    # even when the reader receives that delimiter in a later read.
    first = [stamps[0]] + [stamps[i + 1] for i, b in enumerate(expected[:-1]) if b in b' \n']
    if stream:
        ends = [base + n for base in (0, len(GREEDY)) for n in POLICIES[policy][2]]
        assert [end for end, _ in commits] == ends
        begin = previous = 0
        for end, stamp in commits:
            assert type(end) is int and type(stamp) is int
            assert previous < stamp <= first[begin], (begin, stamp, first[begin])
            begin, previous = end, stamp
    else:
        assert not commits
    # Each CPU answer starts cold and proposes one token in round two.
    # CpuController ignores a zero-cost seed, which would force depth zero.
    # That observation finishes before the first publication.
    check_intervals(decode_ns, first, commits, seed_ns=1 if policy == 'cpu' else 0)
    # A read can end mid-ID, finish several groups, or span the reset.
    return [stamp for stamp, byte in zip(stamps, expected) if byte in b' \n']


def delivery_metrics(received, elapsed_ns):
    """Receiver gaps for this fixed prompt, not GPU reset or generation time."""
    n = len(GREEDY)
    assert len(received) == 2 * n and GREEDY[:2] == [34, 1073]
    boundary = received[n - 1]
    metrics = dict(elapsed_ns=elapsed_ns, tok_s=len(received) * 1_000_000_000 / elapsed_ns)
    # ID 34 is a control token. 1073 is ordinary but still precedes the answer.
    for name, index in (('first_ns', 0), ('ordinary_ns', 1), ('line_ns', n - 1)):
        metrics[name] = received[index]
        gap = received[n + index] - boundary
        metrics['reset_' + name] = gap if gap > 0 else None
    return metrics


def percentiles_ns(samples):
    """Nearest ranks, including the maximum, in integer nanoseconds."""
    ordered = sorted(samples)
    return {f'p{p}': ordered[(len(ordered) * p - 1) // 100] for p in (50, 95, 99, 100)}


def group_metrics(groups):
    """Compare complete groups within each answer, excluding the reset."""
    lags, gaps = [], []
    for received, commits in groups:
        previous = None
        for end, stamp in commits:
            arrival = received[end - 1]
            lags.append(arrival - stamp)
            if previous is not None:
                gaps.append(arrival - previous)
            previous = arrival if end % len(GREEDY) else None
    unresolved = gaps.count(0)
    return dict(groups=len(lags), delivery_lag_ns=percentiles_ns(lags),
                intervals=len(gaps), unresolved=unresolved,
                group_gap_ns=None if unresolved else percentiles_ns(gaps))


def check_pair_events(row, index=None):
    """Check the live sample before starting another trial, and again on replay."""
    policy, stream, commits = row['policy'], row['stream'], row['commits']
    received = check_events(policy, stream, row['elapsed_ns'], row['events'], commits,
                            row['decode_ns'])
    if stream and policy != 'off':
        # replay_policy publishes the seed before any draft. Only a
        # positive-depth round charges draft + verify, between the
        # preceding publication and its own (including the final one).
        depths = POLICIES[policy][0]
        stamps = [stamp for _, stamp in commits]
        for i in range(2):
            start_group = i * len(depths)
            budget = sum(stamps[k] - stamps[k - 1]
                         for k, depth in enumerate(depths, start_group) if depth)
            spent = row['draft_ns'][i] + row['verify_ns'][i]
            assert spent <= budget, dict(index=index, request=i, spent=spent, budget=budget, row=row)
    if policy == 'cpu':
        # In this panel the first hit commits two IDs and triggers cooldown.
        # Its cost per ID must reach the seed cost (at least 1 ns). The
        # second proposal misses and must also be observed to stop drafting.
        # Decision time includes the leading part of each observation.
        for i in range(2):
            spent = row['draft_ns'][i] + row['verify_ns'][i]
            assert spent + row['decision_ns'][i] >= 3, (index, i, row)
            # The seed and four ordinary observations that clear cooldown
            # each take at least 1 ns, separate from draft + verification.
            assert row['decode_ns'][i] >= 5 + max(3, spent), (index, i, row)
            if stream:
                first = i * len(POLICIES['cpu'][0])
                assert commits[first + 1][1] - commits[first][1] >= 2, (index, i, row)
    return received


def check_pairs(records):
    """Require the full interleaved panel before comparing paired costs."""
    assert len(records) == 18, len(records)
    # Legacy timing-only panels have no process fields. When provenance is
    # present, every replay must reject partial or mixed process records.
    has_processes = any('pid' in row or 'ppid' in row for row in records)
    parent = records[0].get('ppid')
    children = set()
    samples = {}
    streamed = {}
    decisions = {False: [], True: []}
    previous_end = 0
    for index, row in enumerate(records):
        rotation, slot = divmod(index, 6)
        policy = ('off', 'fixed', 'cpu')[(rotation + slot // 2) % 3]
        stream = bool((rotation + slot // 2 + slot % 2) % 2)
        assert type(row['rotation']) is int and row['rotation'] == rotation + 1, index
        assert row['policy'] == policy and row['stream'] is stream, index
        assert isinstance(row.get('commits'), list), index
        if has_processes:
            pid, ppid = row.get('pid'), row.get('ppid')
            # Linux pid_t is signed 32-bit. Check representability without
            # applying the replay host's PID allocation limit to the capture.
            if (not all(type(n) is int and 0 < n < 1 << 31 for n in (pid, ppid))
                    or pid == ppid or ppid != parent or pid in children):
                raise ValueError('missing, ambiguous or mixed PAIR process identity')
            children.add(pid)
        start, elapsed = row['start_ns'], row['elapsed_ns']
        assert type(start) is int and type(elapsed) is int and start >= previous_end and elapsed > 0
        previous_end = start + elapsed
        # Both readings come from the same signed monotonic nanosecond
        # clock. Relative intervals alone would admit a shifted panel.
        assert previous_end < 1 << 63, (index, start, elapsed)
        fields = timing_fields(policy)
        # Only successful, untraced runs produce PAIR rows. Never ignore
        # conflicting interruption, failure or diagnostic fields in a replay.
        expected = {'rotation', 'policy', 'stream', 'start_ns', 'elapsed_ns',
                    'events', 'commits', *fields}
        if has_processes:
            expected.update(('pid', 'ppid'))
        assert row.keys() == expected, (index, row.keys() ^ expected)
        for field in fields:
            values = row.get(field)
            assert isinstance(values, list) and len(values) == 2, (index, field)
            assert all(type(n) is int and n >= 0 for n in values), (index, field)
        for i in range(2):
            assert sum(row[key][i] for key in fields[1:]) <= row['decode_ns'][i], (index, i)
        if policy == 'cpu':
            decisions[stream].extend(row['decision_ns'])
        else:
            assert row['decision_ns'] == [0, 0], (index, row['decision_ns'])
        received = check_pair_events(row, index)
        samples.setdefault((policy, stream), []).append(delivery_metrics(received, elapsed))
        if stream:
            streamed.setdefault(policy, []).append((received, row['commits']))

    # Never silently select only the runs with resolvable delivery gaps.
    summaries = []
    for (policy, stream), group in samples.items():
        assert len(group) == 3
        summary = dict(policy=policy, stream=stream)
        for key in group[0]:
            values = [sample[key] for sample in group]
            summary[key] = median(values) if None not in values else None
        if stream:
            summary.update(group_metrics(streamed[policy]))
        if policy == 'cpu':
            # run() verifies the exact depth sequence for both answers.
            # Every round, even at depth zero, calls the controller once.
            count = len(decisions[stream]) * len(POLICIES[policy][0])
            total = sum(decisions[stream])
            summary.update(cpu_decisions=count, decision_total_ns=total,
                           decision_mean_ns=total / count)
        summaries.append(summary)
    return summaries


def _read_pairs(report):
    """Verify one saved experiment before using its delivery statistics."""
    if not __debug__:
        raise RuntimeError('assertions are required')

    def unique_fields(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'duplicate field {key!r}')
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f'invalid JSON number {value}')

    records = []
    summary = None
    for number, line in enumerate(report, 1):
        if not line.lstrip().startswith('PAIR'):
            continue
        tag, _, payload = line.partition(' ')
        if (tag not in ('PAIR', 'PAIR_SUMMARY') or not line.endswith('\n') or line.endswith('\r\n')
                or summary is not None):
            raise ValueError(f'unexpected or incomplete PAIR line {number}')
        try:
            value = json.loads(payload, object_pairs_hook=unique_fields,
                               parse_constant=invalid_constant)
        except ValueError as error:
            raise ValueError(f'line {number}: {error}') from error
        if tag == 'PAIR':
            if not isinstance(value, dict):
                raise ValueError(f'invalid PAIR object on line {number}')
            records.append(value)
        else:
            if not isinstance(value, list):
                raise ValueError(f'invalid PAIR_SUMMARY on line {number}')
            summary = value
    if summary is None:
        raise ValueError('missing PAIR_SUMMARY')
    expected = check_pairs(records)
    # JSON object order is irrelevant, but Python equality treats False as
    # zero and loses the distinction between integer and floating counters.
    if json.dumps(summary, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
        raise ValueError('PAIR_SUMMARY disagrees with the recorded panel')
    return records, expected


def replay_pairs(report):
    """Return the verified delivery summary in its original format."""
    return _read_pairs(report)[1]


def _matched_pairs(records):
    # A verified panel has exactly one off run per rotation and delivery mode.
    baseline = {(r['rotation'], r['stream']): r for r in records if r['policy'] == 'off'}
    for row in records:
        if row['policy'] != 'off':
            yield baseline[row['rotation'], row['stream']], row


def replay_performance(report):
    """Compare complete-ID delivery and end-to-end rates before aggregation.

    The panel runner starts a new child for each sample. Check process provenance
    as a necessary condition, not a substitute for the external build, checkpoint
    and hardware receipt. Deltas are candidate minus off. A coalesced reset read
    makes only its affected latency deltas unobservable.
    """
    records, _ = _read_pairs(report)
    if 'pid' not in records[0]:
        raise ValueError('missing PAIR process identity')
    metrics = {}
    for row in records:
        received = check_pair_events(row)
        metrics[row['pid']] = delivery_metrics(received, row['elapsed_ns'])

    comparisons = []
    for off, row in _matched_pairs(records):
        base, trial = metrics[off['pid']], metrics[row['pid']]
        delta = {key: None if None in (base[key], value) else value - base[key]
                 for key, value in trial.items()}
        comparisons.append(dict(rotation=row['rotation'], policy=row['policy'], stream=row['stream'],
                                off_pid=off['pid'], pid=row['pid'], off=base, candidate=trial,
                                delta=delta, speedup=base['elapsed_ns'] / trial['elapsed_ns']))
    return comparisons


def replay_costs(report):
    """Compare each run to off in its own rotation and delivery mode."""
    records, _ = _read_pairs(report)
    comparisons = []
    for off, row in _matched_pairs(records):
        elapsed = row['elapsed_ns'] - off['elapsed_ns']
        answers = []
        for i in range(2):
            delta = row['decode_ns'][i] - off['decode_ns'][i]
            draft = row['draft_ns'][i]
            decision = row['decision_ns'][i]
            verify = row['verify_ns'][i]
            # Non-verified work includes ordinary steps and output. The
            # difference may be negative. Do not assume a per-row price.
            rest = row['decode_ns'][i] - draft - decision - verify
            answers.append(dict(decode_delta_ns=delta, draft_ns=draft, decision_ns=decision,
                                verify_ns=verify, other_decode_delta_ns=rest - off['decode_ns'][i],
                                residual_ns=delta - draft - decision))
        comparisons.append(dict(rotation=row['rotation'], policy=row['policy'], stream=row['stream'],
                                elapsed_delta_ns=elapsed, answers=answers,
                                outside_decode_delta_ns=elapsed - sum(a['decode_delta_ns'] for a in answers),
                                residual_ns=elapsed - sum(a['draft_ns'] + a['decision_ns'] for a in answers)))
    return comparisons


def read_trace_pair(src, policy, rows):
    """Keep the first answer for its digest and locate the first reset difference."""
    first = src.read(rows * ROW_BYTES)
    assert len(first) == rows * ROW_BYTES, ('short trace', policy, 0, *divmod(len(first), ROW_BYTES))
    for row in range(rows):
        start = row * ROW_BYTES
        check_trace_row(src, first[start:start + ROW_BYTES], ('reset mismatch', policy, 1, row), 'word')
    assert not src.read(1), ('extra trace bytes', policy, 1, rows)
    return first


def gpu_paths(checkpoint, trace, paths):
    """Independently check every distinct physical path before recording timings."""
    import numpy as np
    from mtp_eos import gpu_reference

    keys = [key for depths in paths for key in histories(depths)]
    ids = {}
    order = [ids.setdefault(key, len(ids)) for key in keys]
    tails = [key for key in ids if isinstance(key, tuple)]
    leaves = [key for key in tails if not any(other[:-1] == key for other in tails)]
    arr = np.memmap(trace, '<f4', 'r').reshape(len(keys), ROW_BYTES // 4)
    # Capture all actual paths, including duplicates and the reset. Missing
    # causal parents are an error, even if the terminal text happens to match.
    branches = [[ids[key[:i]] for i in range(1, len(key)+1)] for key in leaves]
    for index, parent in enumerate(branches):
        assert [tails[child - 19] for child in parent] == [
            leaves[index][:i] for i in range(1, len(parent)+1)]
    gpu_reference(checkpoint, 'paths', trace=arr, order=order,
                  parents=np.array([row + [-1] * (max(map(len, branches)) - len(row))
                                    for row in branches]),
                  suffixes=np.array([list(row) + [-1] * (max(map(len, leaves)) - len(row))
                                     for row in leaves]))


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
        first = read_trace_pair(src, 'at=5', 33)
        digest = hashlib.sha256(memoryview(first)[:28 * ROW_BYTES]).hexdigest()
        assert digest == ANCHOR_23, ('anchor 23', digest)
        check_rows(io.BytesIO(first), ROW_BYTES, [depths], reference, record=True)
    if 'KESTREL_L4_PYTHON' in os.environ:
        gpu_paths(checkpoint, path, [depths, depths])


def trial_environment(policy, stream, trace, cpu_trace):
    env = os.environ.copy()
    clear_replay_traces(env)
    if cpu_trace:
        assert trace and policy == 'cpu'
        env['KESTREL_CPU_TRACE'] = '1'
    if trace:
        env['KESTREL_STEP_TRACE'] = str(trace)
    if stream:
        env['KESTREL_COMMIT_STREAM'] = '1'
    return env


def run(exe, checkpoint, prompt, policy, stream, trace=None, *, cpu_trace=False, reference=None):
    from text_recovery import drain

    env = trial_environment(policy, stream, trace, cpu_trace)
    args = [exe, '--image-answer', '12', checkpoint]
    if policy != 'answer':
        args = [exe, '--image-policy', '12', checkpoint, policy, '3', 'live']
    drain()
    events = []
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
        depths, accepted, _ = POLICIES[policy]
        # Adaptive decisions depend on elapsed time. Preserve both reports
        # on failure, including which side of the reset diverged.
        assert observed == depths, dict(request=i, stream=stream, expected=depths,
                                        observed=observed, reports=rows)
        assert (int(row['proposed']), int(row['accepted'])) == (sum(depths), accepted)
        if stream:
            # On this Linux build steady_clock and CLOCK_MONOTONIC share an
            # epoch. Reject samples that don't satisfy the causal bounds.
            pairs = [tuple(map(int, p.split(':'))) for p in row['commits'].rstrip(',').split(',')]
            commits.extend([len(GREEDY) * i + end, stamp - start] for end, stamp in pairs)
    timings = pair_timings(policy, rows)
    sample = dict(policy=policy, stream=stream, pid=child.pid, ppid=os.getpid(), start_ns=start,
                  elapsed_ns=elapsed, events=events, commits=commits, **timings)
    if rows:
        check_pair_events(sample)
    if trace:
        rows_per_answer, expected = TRACES['answer' if policy == 'off' else policy]
        with trace.open('rb') as src:
            raw = read_trace_pair(src, policy, rows_per_answer)
        assert hashlib.sha256(raw).hexdigest() == expected
        if reference is not None and policy == 'fixed':
            check_rows(io.BytesIO(raw), ROW_BYTES, [paths[0]], reference, record=True)
        if 'KESTREL_L4_PYTHON' in os.environ and policy == 'fixed':
            gpu_paths(checkpoint, trace, paths)
        print('PASS trace', policy, rows_per_answer, expected, flush=True)
    return sample


def trace_trials(exe, checkpoint, prompt, tmp, *, cpu_trace):
    reference = {} if cpu_trace else None
    for policy in ['answer', *POLICIES]:
        # answer and off expect the same digest. Require a fresh file
        # from each child and only retain the in-memory reference rows.
        with tempfile.TemporaryDirectory(dir=tmp, prefix=policy + '-') as trial:
            run(exe, checkpoint, prompt, policy, policy != 'answer', Path(trial) / 'trace',
                cpu_trace=cpu_trace and policy == 'cpu', reference=reference)


def experiment(exe, checkpoint, tmp, *, cpu_trace=False):
    from PIL import Image
    from mtp_recursive import COLORS

    image = tmp / 'a.png'
    Image.new('RGB', (28, 28), COLORS['A']).save(image)
    prompt = ['text:aab', 'png:' + str(image)]
    policies = list(POLICIES)
    trace_trials(exe, checkpoint, prompt, tmp, cpu_trace=cpu_trace)
    records = []
    for shift in range(3):
        for j, policy in enumerate(policies[shift:] + policies[:shift]):
            first = bool((shift + j) % 2)
            for stream in (first, not first):
                row = run(exe, checkpoint, prompt, policy, stream)
                record = json.dumps(dict(rotation=shift + 1, **row))
                print('PAIR', record, flush=True)
                records.append(json.loads(record))
    print('PAIR_SUMMARY', json.dumps(check_pairs(records)), flush=True)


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
