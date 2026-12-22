"""Check Nano's 12-ID stream against the ten recorded recursive windows."""
import hashlib
import io
import os
import subprocess
import sys
from itertools import product

from cpu_rounds import read_rounds, replay


# Device tests import this module. Optimized Python removes even the
# trace reads inside assertions, so refuse it before any trial starts.
if not __debug__:
    raise RuntimeError('assertions are required')


# EVD-087 target. EVD-107 (3748faf2) recursive top-1, in seed order 18..27.
# Each window starts from the committed target, never a previous draft suffix.
GREEDY = [34, 1073, 2731, 14852, 1376, 3236, 6040, 3515, 1418, 1097, 1419, 4784]
WINDOWS = [
    (1073, 2731, 14852), (2731, 14852, 1376), (14852, 1376, 3236),
    (1376, 3236, 1046), (3236, 1046, 32909), (1418, 1097, 1419),
    (1063, 7464, 9513), (1418, 1419, 4784), (1097, 1419, 4784),
    (1419, 4784, 32909),
]
LIMIT = len(GREEDY) - 1
PROMPT = 19
# Complete both answers at a fixed offset, or cancel the first and
# switch offsets. Each two-step switch has a same-depth control.
IMAGE_RESETS = ((0, 0, 3), (0, 1, 2), (1, 0, 2), (0, 0, 2), (1, 1, 2))


def clear_replay_traces(env=None):
    """Keep model settings, but let each MTP trial own its diagnostic output."""
    if env is None:
        env = os.environ
    for name in ('STEP_TRACE', 'DRAFT_TRACE', 'INTERRUPT_TRIALS', 'ROUND_TIMING',
                 'COMMIT_STREAM', 'CPU_TRACE', 'MIXER_TRACE', 'CONV_TRACE',
                 'INDEXER12_TRACE', 'INDEXER12_KEYS', 'INDEXER12_QUERIES', 'INDEXER12_SCALES',
                 'FP8_PROJECTION_TRACE'):
        env.pop('KESTREL_' + name, None)


def step(pos, depth):
    assert 0 <= pos < LIMIT and 0 <= depth <= (min(3, LIMIT - pos) if pos else 0)
    keep = 0
    while keep < depth and WINDOWS[pos - 1][keep] == GREEDY[pos + keep]:
        keep += 1
    return keep, min(LIMIT, pos + keep + 1)


def histories(depths, *, reject_first=False):
    """Causal key for each physical write, including repeated and discarded rows."""
    yield from range(PROMPT)
    pos = 0
    for depth in depths:
        keep, end = step(pos, depth)
        if keep < depth and not (reject_first and keep == 0):
            # A rejected trial is rewound in full. Even accepted inputs in it
            # must be written again before the correction can be consumed.
            for n in range(1, depth + 1):
                yield tuple(GREEDY[:pos]) + WINDOWS[pos - 1][:n]
        for n in range(pos + 1, end + 1):
            yield tuple(GREEDY[:n])
        pos = end
    assert pos == LIMIT


def check_rows(src, row_bytes, paths, reference, *, record=False):
    """Read successive requests without assuming a fixed reset offset."""
    sizes = []
    for request, depths in enumerate(paths):
        for i, key in enumerate(histories(depths)):
            raw = src.read(row_bytes)
            assert len(raw) == row_bytes, ('short trace', request, i, key)
            digest = hashlib.sha256(raw).digest()
            if record:
                reference.setdefault(key, digest)
            assert key in reference and reference[key] == digest, (
                'trace mismatch', request, i, key, digest.hex())
        sizes.append(i + 1)
    assert not src.read(1), 'extra trace bytes'
    return sizes


def commit_stamps(row):
    return [int(pair.split(':')[1]) for pair in row['commits'].removesuffix(',').split(',')]


def decode_costs(row, *, live=True):
    """Check the non-overlapping totals even when per-round tracing is off."""
    def ns(name):
        value = row[name + '_ns']
        # replay_policy prints signed 64-bit chrono::nanoseconds. An
        # inflated decode interval can otherwise hide impossible totals.
        assert len(value) <= 19 and value.isascii() and value.isdecimal(), (name, value)
        count = int(value)
        assert count < 1 << 63, (name, value)
        return count

    elapsed, decision = ns('decode'), ns('decision')
    # Only the CPU branch runs safe_depth and controller.observe.
    assert row['policy'] == 'cpu' or decision == 0, (row['policy'], decision)
    draft, verify = (0, 0) if row['policy'] == 'off' or not live else (ns('draft'), ns('verify'))
    assert decision + draft + verify <= elapsed, (decision, draft, verify, elapsed)
    return draft, verify, decision, elapsed


def check_retry_scores(src, rows, writes):
    """Check the discard, every stop and the retry, including rejected tails."""
    for request in range(2):
        for attempt in range(writes + 2):
            for step, expected in enumerate(rows):
                actual = src.read(len(expected))
                if actual != expected:
                    # Live logits are packed float32. Preserve the first
                    # damaged token even if a later word is truncated.
                    byte = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                                len(actual))
                    word = byte // 4 * 4
                    raise AssertionError(('draft mismatch', request, attempt, step, len(actual),
                                          'token', word // 4, actual[word:word+4].hex(),
                                          expected[word:word+4].hex()))
    assert not src.read(1), 'extra draft bytes'


def capture_policy(args, env, panel=None):
    """Decode only after checking the exit status. Text mode rewrites CR and CRLF."""
    data = None if panel is None else panel.encode()
    run = subprocess.run(args, input=data, capture_output=True, check=True, env=env)
    return subprocess.CompletedProcess(run.args, run.returncode, run.stdout.decode(), run.stderr.decode())


def policy_records(stderr, prefixes):
    """Validate the original terminator before splitting fields on whitespace."""
    for line in stderr.splitlines(keepends=True):
        if line.lstrip().startswith(prefixes):
            assert line.startswith(prefixes) and line.endswith('\n') and '\r' not in line, line
            yield line


def ordinary_reports(stderr):
    """A timing sample cannot include an interrupted or cancelled sweep."""
    for line in policy_records(stderr, ('discarded=', 'draft_requests=', 'policy=')):
        assert line.startswith('policy='), line
        yield line


def check_anchor_report(report, request, anchor, depth, keep, live, trailing, *, writes=None):
    """Check one completed answer, with an indexed sweep only when requested."""
    depths = [0] * (anchor + 1) + [depth] + [0] * trailing
    expected = dict(policy=f'at={anchor}', calls=str(len(depths)), proposed=str(depth),
                    accepted=str(keep), depths=''.join(f'{n},' for n in depths))
    if writes is not None:
        expected['request'] = str(request)
    timing = {'decode_ns', 'decision_ns'}
    if live:
        # A sweep adds a discard and the stops *after* staging completed.
        # Depth one takes the ordinary single-row path.
        batches = int(depth > 1)
        if batches and writes is not None:
            batches += 1 + writes - depth
        expected.update(batch_calls=str(batches), batch_rows=str(batches * depth))
        timing.update(('draft_ns', 'verify_ns'))
    assert report.startswith('policy='), report
    row = {}
    for field in report.split():
        key, sep, value = field.partition('=')
        assert sep and value and key not in row, (request, field)
        row[key] = value
    assert {k: v for k, v in row.items() if k not in timing} == expected, (request, row)
    assert timing <= row.keys(), (request, row)
    decode_costs(row, live=live)


def check_reset_pair(result, ids, anchor, depth, keep, live):
    """Two complete, nonterminal runs of the same short anchored branch."""
    assert result.stdout == (' '.join(map(str, ids)) + '\n') * 2
    lines = list(policy_records(result.stderr, ('discarded=', 'draft_requests=', 'policy=')))
    assert len(lines) == 2, lines
    trailing = len(ids) - anchor - keep - 3
    assert trailing >= 0
    for request, report in enumerate(lines):
        assert f'proposed={depth} accepted={keep} ' in report, (request, report)
        if live:
            assert report.endswith(f' batch_calls=1 batch_rows={depth}\n'), (request, report)
        check_anchor_report(report, request, anchor, depth, keep, live, trailing)


def check_interrupted(stderr, anchor, depth, keep, writes, live, trailing, *, cancelled_writes=None):
    """Pair each completed sweep with its retry, except a cancelled first answer."""
    # Only cross-anchor cancellation emits depth records. check_switched
    # verifies those separately, including their order and exact limits.
    prefixes = ('discarded=', 'policy=')
    if cancelled_writes is None:
        prefixes += ('draft_requests=',)
    lines = list(policy_records(stderr, prefixes))
    requests = range(2)
    if cancelled_writes is not None:
        assert len(lines) == 3, lines
        marker = lines.pop(0)
        assert marker == f'discarded=1 interrupted={cancelled_writes} request=0\n', marker
        requests = (1,)
    else:
        assert len(lines) == 4, lines
    for request in requests:
        marker, report = lines.pop(0), lines.pop(0)
        assert marker == f'discarded=1 interrupted={writes} request={request}\n', marker
        check_anchor_report(report, request, anchor, depth, keep, live, trailing, writes=writes)


def check_switched(result, ids, target, draft, first, second, *, count, depth=3, cancel=True,
                   proposals=None):
    """Compare two live requests to their own reference traces.

    Different anchors cancel request zero immediately after the last rollback.
    With the same anchor both images complete and publish identical IDs.
    Each reference row is a byte buffer, from a file mapping or a host fixture.
    Only independent proposal IDs can justify a shorter window at EOS.
    """
    # Identical IDs can end exactly at the requested limit or at an early
    # EOS. Only the latter leaves room to stage EOS as an anchored input.
    assert len(ids) == count or (len(ids) < count and ids[-1] == 2)
    assert 2 not in ids[:-1]
    assert (first[0] != second[0]) == cancel
    if not cancel:
        assert first[:2] == second[:2]
    if proposals is not None:
        assert len(proposals) == 2
        assert cancel or proposals[0] == proposals[1]
    assert result.stdout == (' '.join(map(str, ids)) + '\n') * (1 if cancel else 2), result.stdout
    stops = []
    expected_limits = []
    for request, (anchor, keep, start, rows, scores) in enumerate((first, second)):
        remaining = len(ids) - anchor - 2  # Last output is never consumed.
        # An early EOS may be staged and accepted, but the cache must
        # rewind and replay only the inputs before it. At a plain length
        # limit even staging the final prediction would be incorrect.
        assert 0 <= anchor and remaining > 0 and 1 <= depth <= count - anchor - 2
        width = len(scores)
        if proposals is None:
            assert width == depth
        else:
            window = proposals[request]
            assert 1 <= width == len(window) <= depth and 2 not in window[:-1]
            assert width == depth or window[-1] == 2
            prefix = ids[anchor+1:anchor+1+width]
            assert keep == next((i for i, token in enumerate(prefix) if token != window[i]),
                                len(prefix))
        assert width <= remaining + (ids[-1] == 2) and 0 <= keep <= width
        consumed = min(keep, remaining)
        replay = consumed < width
        writes = width + (consumed if replay else 0) + int(consumed < remaining)
        stops.append(writes)
        assert len(rows) == start + remaining + (width if replay else 0)
        # Prefill and ordinary inputs, discarded trial, interrupted prefixes,
        # then a full retry and continuation unless this answer is cancelled.
        retry = not cancel or request == 1
        segments = [rows[:start], rows[start:start+width]]
        segments.extend(rows[start:start+n] for n in range(1, writes+1))
        if retry:
            segments.append(rows[start:])
        for segment, block in enumerate(segments):
            for i, row in enumerate(block):
                expected = bytes(row)
                assert target.read(len(expected)) == expected, ('target', request, segment, i)
        attempts = 1 + writes + retry
        if cancel:
            expected_limits.append(f'draft_requests={request} limits=' + f'{depth},' * attempts + '\n')
        for attempt in range(attempts):
            for step, row in enumerate(scores):
                expected = bytes(row)
                assert draft.read(len(expected)) == expected, ('draft', request, attempt, step)
    assert not target.read(1), 'extra target bytes'
    assert not draft.read(1), 'extra draft bytes'
    # requests.print follows replay_policy for each request. The cancelled
    # request has no policy report. Checking the two depth lines separately
    # would accept a delayed first report after the second interruption.
    records = list(policy_records(result.stderr, ('discarded=', 'draft_requests=', 'policy=')))
    limits = [line for line in records if line.startswith('draft_requests=')]
    assert limits == expected_limits, ('draft requests', limits, expected_limits)
    if cancel:
        order = [line.partition('=')[0] for line in records]
        assert order == ['discarded', 'draft_requests', 'discarded', 'policy', 'draft_requests'], (
            'request order', order)
    anchor, keep, _, _, scores = second
    check_interrupted(result.stderr, anchor, len(scores), keep, stops[1], True,
                      max(0, len(ids) - anchor - keep - 3),
                      cancelled_writes=stops[0] if cancel else None)


def check_costs(row, rounds, previous_stamp=None):
    # For live, nonempty proposals replay_policy measures before..verified
    # per round. Only the leading decision is outside draft + verification.
    # decision_ns also counts observe() and decisions on ordinary rounds.
    draft, verify, decision, elapsed = decode_costs(row)
    trial = sum(ns for _, _, proposed, _, _, ns in rounds if proposed)
    assert 0 <= trial - draft - verify <= decision, (trial, draft, verify, decision)
    if 'commits' in row:
        stamps = commit_stamps(row)
        assert len(stamps) == len(rounds)
        for i, stamp in enumerate(stamps):
            if previous_stamp is not None:
                gap = stamp - previous_stamp
                assert gap >= rounds[i][-1], (i, gap, rounds[i][-1])
            previous_stamp = stamp
        # The first round finishes before the first publication. The last
        # starts after the penultimate publication and ends before elapsed
        # is captured. Its final synchronization is outside the timer.
        if len(rounds) >= 2:
            minimum = rounds[0][-1] + (stamps[-2] - stamps[0]) + rounds[-1][-1]
            assert elapsed >= minimum, dict(decode_ns=elapsed, minimum_ns=minimum)


def check_path(row, depths, rounds=None, previous_stamp=None, *, reject_first=False):
    """Validate the observed path even when it differs from the timing panel."""
    assert len(depths) == int(row['calls'])
    if rounds is not None:
        assert len(rounds) == len(depths)
        check_costs(row, rounds, previous_stamp)
    pos = hits = discarded = restores = 0
    batches = []
    ends = []
    for i, depth in enumerate(depths):
        keep, end = step(pos, depth)
        if rounds is not None:
            # No EOS or empty live proposal occurs in these windows.
            assert rounds[i][1:5] == (depth, depth, keep, end - pos), (i, pos, rounds[i], keep)
        staged = 0 if reject_first and not keep else depth
        if staged > 1:
            batches.append(staged)
        if keep < staged:
            discarded += depth
            restores += 1
        hits += keep
        pos = end
        ends.append(pos)
    assert pos == LIMIT and hits == int(row['accepted']) and sum(depths) == int(row['proposed'])
    if row['policy'] != 'off':
        assert (int(row['batch_calls']), int(row['batch_rows'])) == (len(batches), sum(batches))
    ends[-1] += 1  # Last prediction is returned without consuming a row.
    if 'commits' in row:
        assert ends == [int(p.split(':')[0]) for p in row['commits'].removesuffix(',').split(',')]
    return LIMIT + discarded, restores


def paths(pos=1):
    if pos == LIMIT:
        yield []
        return
    for depth in range(min(3, LIMIT - pos) + 1):
        _, end = step(pos, depth)
        for tail in paths(end):
            yield [depth, *tail]


def trace_faults(layouts):
    # Use distinct bytes for different causal histories, including coincident
    # last tokens. Only the fixed run and anchor 23 may supply reference rows.
    fixed = [0, 3, 3, 3, 3, 1]
    anchor = [0] * 6 + [3] + [0] * 4
    reference = {}

    def encode(depths):
        return b''.join(hashlib.sha256(str(key).encode()).digest()[:4] for key in histories(depths))

    for depths in (fixed, anchor):
        check_rows(io.BytesIO(encode(depths)), 4, [depths], reference, record=True)
    assert len(reference) == 40
    # Both answers can have 32 rows while rejecting at different positions.
    # Reusing the first answer after reset must fail at row 25 of answer two.
    left = [0, 1, 1, 2, 0, 0, 0, 0]
    right = [0, 1, 2, 2, 0, 0, 0, 0]
    pair = [left, right]
    data = encode(left) + encode(right)
    assert check_rows(io.BytesIO(data), 4, pair, reference) == [32, 32]
    try:
        check_rows(io.BytesIO(encode(left) * 2), 4, pair, reference)
    except AssertionError as error:
        assert error.args[0][:3] == ('trace mismatch', 1, 25)
    else:
        raise AssertionError('missed stale trace after reset')
    faults = 0
    for depths in layouts:
        pair = [depths, fixed]
        data = bytearray(encode(depths) + encode(fixed))
        sizes = check_rows(io.BytesIO(data), 4, pair, reference)
        for i in range(sizes[0]):
            data[4*i] ^= 1
            try:
                check_rows(io.BytesIO(data), 4, pair, reference)
            except AssertionError as error:
                assert error.args[0][:3] == ('trace mismatch', 0, i)
                faults += 1
            else:
                raise AssertionError(('missed trace fault', depths, i))
            data[4*i] ^= 1
    return faults


def recursive_run(exe, mode, inputs, reject_first):
    args = [exe, mode] + (['--reject-first'] if reject_first else [])
    env = dict(os.environ, KESTREL_CPU_TRACE='1')
    if mode in ('--recursive-paths', '--recursive-cpu'):
        env['KESTREL_ROUND_TIMING'] = '1'
    return subprocess.run(args, input='\n'.join(inputs) + '\n',
                          capture_output=True, text=True, check=True, env=env)


def check_phases(row, rounds, reject_first):
    """Count work for the 12-ID panel. There is no accepted EOS in these rows."""
    counts = dict(plain=0, snapshot=0, stage=0, rollback=0, replay=0, correction=0, bonus=0)
    assert row['keeps'] == ''.join(f'{r[3]},' for r in rounds)
    for _, _, proposed, keep, committed, _ in rounds:
        if not proposed:
            counts['plain'] += 1
            continue
        counts['snapshot'] += 1
        if keep < proposed:
            counts['correction'] += 1
            if reject_first and not keep:
                continue
            counts['rollback'] += 1
            counts['replay'] += keep
        elif committed > keep:
            counts['bonus'] += 1
        counts['stage'] += proposed
    for phase, expected in counts.items():
        value = row[phase + '_count']
        assert value == str(expected), ('phase', phase, value, expected)


def run_panel(exe, mode, cases, *, reject_first=False):
    inputs = [' '.join(map(str, row)) for row in [GREEDY, *WINDOWS]]
    inputs.extend(cases)
    result = recursive_run(exe, mode, inputs, reject_first)
    assert result.stdout == (' '.join(map(str, GREEDY)) + '\n') * len(cases)
    lines = result.stderr.splitlines()
    assert len(lines) == len(cases) * 2
    for i in range(len(cases)):
        row = dict(f.split('=', 1) for f in lines[2*i].split())
        assert row['policy'] == 'cpu' and 'commits' in row
        depths = list(map(int, row['depths'].removesuffix(',').split(',')))
        rounds = [tuple(map(int, r.split(':'))) for r in row['cpu_rounds'].removesuffix(',').split(',')]
        n, r = check_path(row, depths, rounds, reject_first=reject_first)
        check_phases(row, rounds, reject_first)
        physical = []
        for key in list(histories(depths, reject_first=reject_first))[PROMPT:]:
            physical.append(f'{len(key)-1}:{key[-1]},')
        assert len(physical) == n
        layout = ''.join(physical)
        feedback = ''
        if mode == '--recursive-cpu':
            values = ''.join(f'{p}:{a}:{c}:{ns},' for _, _, p, a, c, ns in rounds)
            feedback = f'observed={values} '
        assert lines[2*i+1] == f'{feedback}writes={n} restores={r} physical={layout}'
        yield row, depths, rounds, layout, n, r


def timing_faults(row, depths, rounds):
    faults = 0
    # A real clock may charge time to both decisions and drafting.
    verify = int(row['verify_ns'])
    check_costs(dict(row, decision_ns='1', draft_ns='1', verify_ns=str(verify - 2)), rounds)
    stamps = row['commits'].split(',')
    # Delay an interior publication and all that follow by 17 ns. A slow
    # terminal sync must not raise the bound. Charging only round costs
    # or only publication gaps would miss the one-tick undercount.
    delayed = []
    for i, pair in enumerate(stamps[:-1]):
        end, stamp = map(int, pair.split(':'))
        extra = (17 if i else 0) + (1_000_000 if i == len(rounds) - 1 else 0)
        delayed.append(f'{end}:{stamp + extra},')
    bound = int(row['decode_ns']) + 17
    control = dict(row, commits=''.join(delayed), decode_ns=str(bound))
    check_path(control, depths, replay(control))
    cheap = dict(control, decode_ns=str(bound - 1))
    try:
        check_path(cheap, depths, replay(cheap))
    except AssertionError as error:
        assert error.args == (dict(decode_ns=bound - 1, minimum_ns=bound),)
        faults += 1
    else:
        raise AssertionError(('missed CPU stream undercount', cheap))
    end, stamp = stamps[1].split(':')
    stamps[1] = f'{end}:{int(stamp) - 1}'
    for bad in (dict(row, draft_ns=str(int(row['decode_ns']) + 1)),
                dict(row, verify_ns='0'), dict(row, decision_ns=row['decode_ns']),
                dict(row, draft_ns='-1', verify_ns=str(verify + 1)),
                dict(row, commits=','.join(stamps))):
        try:
            check_path(bad, depths, rounds)
        except AssertionError:
            faults += 1
        else:
            raise AssertionError(('missed CPU timing fault', bad))
    return faults


def paired_answers(exe, mode, cases):
    """Compare complete answers, including feedback received after a skipped batch."""
    baseline = run_panel(exe, mode, cases)
    candidate = run_panel(exe, mode, cases, reject_first=True)
    affected = skipped = restored = old_writes = new_writes = 0
    count = 0
    for case, control, fast in zip(cases, baseline, candidate):
        old, depths, reference, _, writes, rewinds = control
        row, actual, rounds, _, reduced, remaining = fast
        assert actual == depths
        if mode == '--recursive-cpu':
            assert replay(row) == rounds
            rates = iter(map(int, case.split()))
        pos = removed = misses = elapsed = 0
        assert len(reference) == len(rounds)
        for before, after in zip(reference, rounds):
            assert before[:-1] == after[:-1]
            _, _, proposed, accepted, committed, ns = after
            # Identify first misses from the original recording, independently
            # of the reported acceptance and physical-write counts.
            miss = proposed > 0 and WINDOWS[pos-1][0] != GREEDY[pos]
            cost = 1
            if mode == '--recursive-cpu':
                cost = next(rates) if proposed else 100
            assert before[-1] - ns == (cost * proposed if miss else 0)
            assert ns == cost * (committed + (proposed if 0 < accepted < proposed else 0))
            if miss:
                removed += proposed
                misses += 1
            elapsed += ns
            pos += committed
        assert writes - reduced == removed and rewinds - remaining == misses
        assert decode_costs(row) == (0, sum(r[-1] for r in rounds if r[2]), 0, elapsed)
        affected += int(bool(misses))
        skipped += removed
        restored += misses
        old_writes += writes
        new_writes += reduced
        assert int(old['decode_ns']) == sum(r[-1] for r in reference)
        count += 1
        yield control
    assert count == len(cases) and old_writes > new_writes
    print('PASS first miss', mode, 'answers', len(cases), 'affected', affected,
          'writes', old_writes, new_writes, 'skipped', skipped, 'avoided restores', restored)


def adaptive(exe):
    # Ordinary writes cost 100 ns. Straddle the 95% growth and 100% backoff
    # thresholds. Include cheap replay and a late stall after fast proposals.
    costs = list(product((47, 94, 95, 99, 100, 153), repeat=4))
    cases = [' '.join(map(str, c)) for c in costs]
    observed = {}
    writes = restores = decisions = faults = 0
    previous = 0
    for i, (row, depths, rounds, layout, n, r) in enumerate(paired_answers(exe, '--recursive-cpu', cases)):
        assert replay(row) == rounds
        rates = iter(costs[i])
        for _, _, proposed, keep, committed, ns in rounds:
            per_write = next(rates) if proposed else 100
            trial = proposed if keep < proposed else 0
            assert ns == per_write * (trial + committed), (costs[i], depths, ns)
        assert int(row['decode_ns']) == sum(t[-1] for t in rounds)
        check_costs(row, rounds, previous)
        previous = commit_stamps(row)[-1]
        faults += timing_faults(row, depths, rounds)
        path = ''.join(map(str, depths))
        assert observed.setdefault(path, layout) == layout
        writes += n
        restores += r
        decisions += len(rounds)
    assert set(observed) == {
        '0100001000', '01100001', '01110000', '01111000', '01112000',
        '01120000', '01121000', '01200001', '01220000', '01230000',
    }
    fixed = set(histories([0, 3, 3, 3, 3, 1]))
    missing = {p: len(set(histories(list(map(int, p)))) - fixed) for p in observed}
    assert {p: k for p, k in missing.items() if k} == {'01220000': 2, '01230000': 3}
    assert len(set(observed.values())) == 7
    print('PASS recursive CPU costs', len(cases), 'rounds', decisions, 'paths', len(observed),
          'layouts', len(set(observed.values())), 'writes', writes, 'restores', restores,
          'timing faults', faults)


def check_eos(row, trace, target, windows, costs, start, stop=0, seed_ns=100, *, reject_first=False):
    """Replay from the last committed seed, charging only generated draft rows."""
    rounds = read_rounds(row)
    if target == [2]:
        # The prompt predicts EOS. Publish once without training the policy
        # or charging a write to the deterministic clock.
        assert not stop and not rounds and row['commits'] == f'1:{start},'
        assert decode_costs(row) == (0, 0, 0, 0)
        assert row['batch_calls'] == row['batch_rows'] == '0'
        assert trace == 'observed= requests= writes=0 restores=0 physical='
        return []
    check_costs(row, rounds, start)
    requests, writes, ends, batches = [], [], [], []
    pos = restores = drafting = verification = interrupted = 0
    rates = iter(costs)
    for limit, requested, proposed, accepted, committed, ns in rounds:
        assert pos < len(target) - 1
        assert limit == (min(3, LIMIT - pos) if pos else 0)
        window = windows[pos - 1][:requested] if requested else ()
        if 2 in window:
            window = window[:window.index(2) + 1]
        assert proposed == len(window)
        if proposed:
            requests.append(f'{pos}:{requested}:{proposed},')
        staged = 0 if reject_first and proposed and window[0] != target[pos] else proposed
        if staged > 1:
            batches.append(staged)
        keep = 0
        while keep < proposed and window[keep] == target[pos + keep]:
            keep += 1
        end = min(pos + keep + 1, len(target))
        assert (accepted, committed) == (keep, end - pos)
        # A staged EOS is returned but never retained. Rejected suffixes
        # likewise require a full rewind before writing the committed prefix.
        before = len(writes)
        rewind = keep < staged or pos + keep == len(target)
        if rewind:
            restores += 1
            writes.extend(enumerate(window, pos))
        writes.extend((i, target[i]) for i in range(pos, min(end, len(target) - 1)))
        if proposed:
            trial = next(rates) * (len(writes) - before)
            assert ns == 10 * proposed + trial
            drafting += 10 * proposed
            verification += trial
            if pos == 6 and stop:
                # The failed attempt runs in the preceding publication
                # callback. It adds wall time but no controller observation.
                attempt = writes[before:before + stop]
                assert len(attempt) == stop
                writes[before:before] = attempt
                requests.append(requests[-1])
                # A stop during replay rolls back again, including when
                # all IDs matched but the staged terminal row was removed.
                restores += 1 + int(stop > staged and rewind)
                if staged > 1 and stop > staged:
                    batches.append(staged)
                interrupted = 10 * proposed + costs[2] * stop
                start += interrupted
                ends[-1] = pos, start
        else:
            assert ns == (seed_ns if not pos else 100)
        pos = end
        start += ns
        ends.append((pos, start))
    assert pos in (len(target) - 1, len(target))
    ends[-1] = len(target), start
    assert row['commits'] == ''.join(f'{n}:{t},' for n, t in ends)
    assert bool(interrupted) == bool(stop)
    assert decode_costs(row) == (drafting, verification, 0, interrupted + sum(r[-1] for r in rounds))
    assert (int(row['batch_calls']), int(row['batch_rows'])) == (len(batches), sum(batches))
    physical = ''.join(f'{i}:{token},' for i, token in writes)
    observed = ''.join(f'{p}:{a}:{c}:{ns},' for _, _, p, a, c, ns in rounds)
    assert trace == (f'observed={observed} requests={"".join(requests)} writes={len(writes)} '
                     f'restores={restores} physical={physical}')
    return [r[1] for r in rounds]


def short_eos(exe, reject_first=False):
    # Only the terminal publication is cancelled. A successful request also
    # performs a separate 100 ns continuation probe after returning EOS.
    cases = [(0, 1073), (1, 1073), *product((2, 3), (1073, 1418, 2))]
    for words, draft in cases:
        target = GREEDY[:words] + [2]
        windows = WINDOWS.copy()
        windows[0] = (draft, -1, -1)
        data = [str(len(target)), ' '.join(map(str, target))]
        data.extend(' '.join(map(str, row)) for row in windows)
        fresh = '0 2000 100 40 40 40 40'
        data.append(fresh)
        if words:
            data.append(f'{words} 1000 100 40 40 40 40')
        data.append(fresh)
        run = recursive_run(exe, '--recursive-cooldown', data, reject_first)
        answer = ' '.join(map(str, target)) + '\n'
        # Only groups preceding the last one reach the reader. A rejected
        # first draft adds a separate correction group for the longest case.
        published = int(words >= 2) + int(words == 3 and draft != 1073)
        assert run.stdout == answer + ''.join(f'{t} ' for t in target[:published]) + answer
        lines = run.stderr.splitlines()
        assert len(lines) == 4 + bool(words)
        row = dict(f.split('=', 1) for f in lines[0].split())
        path = check_eos(row, lines[1], target, windows, (40,), 0, reject_first=reject_first)
        assert len(path) == published + bool(words)
        elapsed = int(row['decode_ns'])
        if words:
            next_depth = 1 if words == 1 else 2 if draft == 1073 else 0
            assert lines[2] == f'next={next_depth} cancelled={words} {lines[1]}'
        retry = dict(f.split('=', 1) for f in lines[-2].split())
        assert check_eos(retry, lines[-1], target, windows, (40,), 2 * elapsed + 100,
                         reject_first=reject_first) == path
        assert retry['cpu_rounds'] == row['cpu_rounds'] and lines[-1] == lines[1]
    print('PASS short EOS resets', len(cases), 'terminal cancellations', len(cases) - 1)


def adaptive_eos(exe, reject_first=False):
    # Synthetic EOS on the second or third live proposal. The 12-ID budget
    # stays fixed so a shorter answer cannot explain a shorter request.
    count = 0
    for words, seed, draft in ((10, 3, (2,)), (10, 6, (2,)), (7, 6, (6040, 2)),
                               (8, 6, (6040, 2)), (10, 6, (6040, 2))):
        target = GREEDY[:words] + [2]
        windows = WINDOWS.copy()
        windows[seed - 1] = draft + (-1,) * (3 - len(draft))
        # A one-tick change in the third trial crosses the backoff threshold
        # only when the replay and correction are charged. Then restart cold.
        costs = [(40, 40, ns, 40) for ns in (72, 73, 72)]
        data = [str(len(target)), ' '.join(map(str, target))]
        data.extend(' '.join(map(str, row)) for row in [*windows, *costs])
        result = recursive_run(exe, '--recursive-eos', data, reject_first)
        assert result.stdout == (' '.join(map(str, target)) + '\n') * len(costs)
        lines = result.stderr.splitlines()
        assert len(lines) == 2 * len(costs)
        start = 0
        for i, rates in enumerate(costs):
            row = dict(f.split('=', 1) for f in lines[2*i].split())
            path = check_eos(row, lines[2*i+1], target, windows, rates, start, reject_first=reject_first)
            assert path[:3] == [0, 1, 2]
            if seed == 3:
                assert path[3:] == [0, 0, 0, 0, 1]
            else:
                assert path[3] == 3
                if words == 10 and len(draft) == 2:
                    assert path[4:] == ([1] if rates[2] == 72 else [0, 0])
            start = commit_stamps(row)[-1] + 100  # Separate continuation probe.
            count += 1
    print('PASS adaptive early EOS cases', count)


def retry_panels(reject_first=False):
    # Two fully accepted windows bring the next request to three. Include
    # a short EOS proposal and a late rejection followed by a correction.
    for words, draft, writes in (
        (10, WINDOWS[5], 4), (10, (6040, 2), 4), (10, (6040, 3515, 2), 6),
        (10, (6040, 3515, 1418), 4), (10, (2,), 2),
        # An accepted EOS and a correction EOS both leave only words in KV.
        (7, (6040, 2), 3), (8, (6040, 3515, 2), 5), (8, (6040, 3515, 1418), 5),
    ):
        target = GREEDY[:words] + [2]
        windows = WINDOWS.copy()
        windows[5] = draft + (-1,) * (3 - len(draft))
        if reject_first and draft[0] != target[6]:
            # No staged writes, but the single correction can still fail.
            writes = 1
        data = [str(len(target)), ' '.join(map(str, target))]
        data.extend(' '.join(map(str, row)) for row in windows)
        yield target, windows, writes, data


def adaptive_retry(exe, reject_first=False):
    cases = 0
    for target, windows, writes, data in retry_panels(reject_first):
        trials = [(stop, (40, 40, rate, 40)) for rate in (72, 73) for stop in range(writes + 1)]
        data.extend(' '.join(map(str, (stop, *rates))) for stop, rates in trials)
        result = recursive_run(exe, '--recursive-retry', data, reject_first)
        assert result.stdout == (' '.join(map(str, target)) + '\n') * len(trials)
        lines = result.stderr.splitlines()
        assert len(lines) == 2 * len(trials)
        start = 0
        for i, (stop, rates) in enumerate(trials):
            row = dict(f.split('=', 1) for f in lines[2*i].split())
            path = check_eos(row, lines[2*i+1], target, windows, rates, start, stop,
                             reject_first=reject_first)
            assert path[:4] == [0, 1, 2, 3]
            if not stop:
                control = row['cpu_rounds']
            assert row['cpu_rounds'] == control
            start = commit_stamps(row)[-1] + 100
            cases += 1
    print('PASS adaptive retries', cases)


def adaptive_reset(exe, reject_first=False):
    # Cancel instead of retrying. Only the first prompt ID changes, so
    # all shifted inputs to the draft are identical across the boundary.
    cases = 0
    for target, windows, writes, header in retry_panels(reject_first):
        draft = tuple(t for t in windows[5] if t >= 0)
        # An accepted EOS must be removed, just like a rejected tail.
        keep = 0
        while keep < len(draft) and draft[keep] == target[6 + keep] != 2:
            keep += 1
        staged = () if reject_first and draft[0] != target[6] else draft
        rewind = keep != len(staged)
        begin = 6 if rewind else 6 + keep
        end = min(6 + keep + 1, len(target) - 1)
        trial = [*enumerate(staged, 6), *enumerate(target[begin:end], begin)]
        assert len(trial) == writes
        for first, seed, rate in ((120, 99, 72), (80, 101, 73)):
            costs = (40, 40, rate, 40)
            fresh = f'0 2000 {seed} 40 40 {rate} 40'
            data = [*header, fresh]
            for stop in range(1, writes + 1):
                data.extend((f'{stop} 1000 {first} 40 40 {rate} 40', fresh))
            result = recursive_run(exe, '--recursive-reset', data, reject_first)
            # The six-ID group's publication callback was interrupted. Only
            # the prior three IDs had reached the caller, without a newline.
            answer = ' '.join(map(str, target)) + '\n'
            prefix = ' '.join(map(str, target[:3])) + ' '
            assert result.stdout == answer + (prefix + answer) * writes
            lines = result.stderr.splitlines()
            assert len(lines) == 2 + 3 * writes
            start = 0
            for stop in range(writes + 1):
                if stop:
                    # Unwind the trial, plus an earlier restore if replay
                    # had already begun. A fully accepted bonus needs none.
                    physical = ''.join(f'{i}:{t},' for i, t in [*enumerate(target[:6]), *trial[:stop]])
                    restores = 1 + int(rewind and stop > len(staged))
                    assert lines[3*stop-1] == (
                        f'cancelled={stop} observed=0:0:1:{first},1:1:2:90,2:2:3:140, '
                        f'requests=1:1:1,3:2:2,6:3:{len(draft)}, writes={6 + stop} '
                        f'restores={restores} physical={physical}')
                    start += first + 90 + 140 + 10 * len(draft) + rate * stop
                row = dict(f.split('=', 1) for f in lines[3*stop].split())
                path = check_eos(row, lines[3*stop+1], target, windows, costs, start,
                                 seed_ns=seed, reject_first=reject_first)
                assert path[:4] == [0, 1, 2, 3]
                if stop:
                    assert row['cpu_rounds'] == cold
                    cases += 1
                else:
                    cold = row['cpu_rounds']
                start = commit_stamps(row)[-1] + 100
    print('PASS adaptive cancel and reset', cases)


def cooldown_panels():
    # Reject the first ID at depth one or two. At depth two also
    # distinguish a clipped EOS from a discarded two-row trial.
    target = GREEDY[:10] + [2]
    for pos, draft in ((1, (1418,)), (3, (1418, 1097)), (3, (2,))):
        windows = WINDOWS.copy()
        windows[pos - 1] = draft + (-1,) * (3 - len(draft))
        data = [str(len(target)), ' '.join(map(str, target))]
        data.extend(' '.join(map(str, row)) for row in windows)
        yield target, windows, data, pos, draft


def adaptive_cooldown(exe, reject_first=False):
    cases = 0
    for target, windows, header, pos, draft in cooldown_panels():
        fresh = '0 2000 100 40 40 40 40'
        data = [*header, fresh]
        trials = list(product((80, 100, 120), range(5)))
        # After three 100 ns updates the stale mean is 100 + (seed-100)*27/64.
        # Straddle 80 and 112 ns, where the two reset probes change decisions.
        trials.extend((seed, 3) for seed in (52, 53, 128, 129))
        output = answer = ' '.join(map(str, target)) + '\n'
        for seed, plain in trials:
            stop = pos + 1 + plain
            data.extend((f'{stop} 1000 {seed} 40 40 40 40', fresh))
            output += ' '.join(map(str, target[:stop - 1])) + ' ' + answer
        result = recursive_run(exe, '--recursive-cooldown', data, reject_first)
        assert result.stdout == output
        lines = result.stderr.splitlines()
        assert len(lines) == 2 + 3 * len(trials)
        start = 0
        for i in range(len(trials) + 1):
            if i:
                seed, plain = trials[i - 1]
                stop = pos + 1 + plain
                # One correction follows the rejection. Only the next
                # four ordinary steps count towards ending the cooldown.
                staged = () if reject_first else draft
                charge = 10 * len(draft) + 40 * (len(staged) + 1)
                observed = f'0:0:1:{seed},'
                requests = ''
                if pos == 3:
                    observed += '1:1:2:90,'
                    requests += '1:1:1,'
                observed += f'{len(draft)}:0:1:{charge},' + '0:0:1:100,' * plain
                requests += f'{pos}:{1 if pos == 1 else 2}:{len(draft)},'
                writes = [*enumerate(target[:pos]), *enumerate(staged, pos),
                          *enumerate(target[pos:stop], pos)]
                physical = ''.join(f'{p}:{t},' for p, t in writes)
                assert lines[3*i-1] == (
                    f'next={int(plain == 4)} cancelled={stop} observed={observed} '
                    f'requests={requests} writes={len(writes)} restores={int(bool(staged))} physical={physical}')
                start += seed + (90 if pos == 3 else 0) + charge + 100 * plain
            row = dict(f.split('=', 1) for f in lines[3*i].split())
            path = check_eos(row, lines[3*i+1], target, windows, (40,) * 4, start,
                             reject_first=reject_first)
            before = [0, 1] if pos == 1 else [0, 1, 2]
            assert path[:len(before) + 5] == before + [0, 0, 0, 0, 1]
            if i:
                assert row['cpu_rounds'] == cold
                cases += 1
            else:
                cold = row['cpu_rounds']
            start = commit_stamps(row)[-1] + 100
    print('PASS adaptive cooldown reset', cases)


def offline(exe):
    scripts = [[0, *tail] for tail in paths()]
    assert len(scripts) == 3760
    cases = [''.join(map(str, script)) for script in scripts]
    writes = restores = faults = 0
    layouts = {}
    for i, (row, depths, rounds, layout, n, r) in enumerate(paired_answers(exe, '--recursive-paths', cases)):
        assert depths == scripts[i]
        layouts[layout] = depths
        writes += n
        restores += r
        for field in ('batch_calls', 'batch_rows'):
            try:
                check_path(dict(row, **{field: str(int(row[field]) + 1)}), depths, rounds)
            except AssertionError:
                faults += 1
            else:
                raise AssertionError((i, field))
    assert len(layouts) == 84
    print('PASS recursive paths', len(scripts), 'rounds', sum(map(len, scripts)),
          'physical layouts', len(layouts), 'trace faults', trace_faults(layouts.values()),
          'writes', writes, 'restores', restores, 'batch faults', faults)


if __name__ == '__main__':
    offline(sys.argv[1])
    adaptive(sys.argv[1])
    for reject_first in (False, True):
        print('First rejection shortcut:', reject_first)
        short_eos(sys.argv[1], reject_first)
        adaptive_eos(sys.argv[1], reject_first)
        adaptive_retry(sys.argv[1], reject_first)
        adaptive_reset(sys.argv[1], reject_first)
        adaptive_cooldown(sys.argv[1], reject_first)
