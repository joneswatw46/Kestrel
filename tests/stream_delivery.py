"""Check the SM120 receiver against two real host replay reports, without a GPU."""
import io
from itertools import combinations, permutations
import json
import os
from statistics import median
import struct
import subprocess
import sys

from commit_stream import (ANSWER, POLICIES, check_delivery, check_intervals, check_pair_events,
                           check_pairs, group_metrics, pair_timings, percentiles_ns, replay_costs,
                           replay_pairs, replay_performance, trial_environment)
from draft_policy import check_sample, recorded_rows
from recursive_paths import (GREEDY, IMAGE_RESETS, WINDOWS, capture_policy, check_interrupted,
                             check_reset_pair, check_retry_scores, check_switched, decode_costs)


def single_samples():
    """Exercise both recorded and live report formats without the device imports."""
    def check(report, policy, live, timed, output=ANSWER):
        process = subprocess.CompletedProcess([], 0, output.decode(), report)
        return check_sample(process, policy, 100, live=live, timed=timed)

    assert check('', None, False, False) is None
    faults = controls = 0
    recorded = {'off': ([0] * 11, 0), 'fixed': ([0, 3, 3, 3, 3], 7), 'cpu': ([0, 1, 1, 1, 1, 0, 0, 0], 3)}
    for policy in POLICIES:
        for live, timed in ((False, False), (True, False), (True, True)):
            depths, accepted = POLICIES[policy][:2] if live else recorded[policy]
            fields = dict(policy=policy, decode_ns=100, decision_ns=10 if policy == 'cpu' else 0,
                          calls=len(depths), proposed=sum(depths), accepted=accepted,
                          depths=''.join(f'{n},' for n in depths))
            if live and policy != 'off':
                batches = [d for d in depths if d > 1]
                fields.update(draft_ns=10, verify_ns=60, batch_calls=len(batches),
                              batch_rows=sum(batches))
            if timed:
                keeps = {'off': [0] * 11, 'fixed': [0, 3, 1, 0, 1, 1], 'cpu': [0, 1] + [0] * 8}[policy]
                fields['keeps'] = ''.join(f'{n},' for n in keeps)
                for name, count in zip(('plain', 'snapshot', 'stage', 'rollback', 'replay',
                                        'correction', 'bonus'),
                                       {'off': (11, 0, 0, 0, 0, 0, 0), 'fixed': (1, 5, 13, 3, 2, 3, 1),
                                        'cpu': (8, 2, 2, 1, 0, 1, 1)}[policy]):
                    fields[name + '_count'] = fields[name + '_ns'] = count
            line = ' '.join(f'{k}={v}' for k, v in fields.items()) + '\n'
            result = check(line, policy, live, timed)
            assert result['depths'] == depths and result['elapsed_ns'] == 100
            assert all(result[k] == v for k, v in fields.items() if isinstance(v, int))
            if live and not timed:
                # The same panel runs in line and synchronized group mode.
                commits = ''.join(f'{end}:{10 * end},' for end in POLICIES[policy][2])
                for stream, report in ((False, line), (True, line[:-1] + f' commits={commits}\n')):
                    pair = check_delivery(policy, stream, 0, ANSWER * 2, report.encode() * 2)
                    assert len(pair) == 2 and pair[0] == pair[1]
            if timed:
                assert result['keeps'] == keeps
            if not live:
                # The recorded source uses the first proposal from each seed.
                candidates = [window[0] for window in WINDOWS]
                index, cursor = recorded_rows(policy, candidates, result)
                assert len(index) == 30 and index[-1] == cursor - 1
                assert cursor == {'off': 30, 'fixed': 36, 'cpu': 31}[policy]
                for bad in (dict(result, depths=depths[:-1]), dict(result, depths=depths + [0]),
                            dict(result, accepted=accepted + 1)):
                    try:
                        recorded_rows(policy, candidates, bad)
                    except AssertionError:
                        continue
                    raise AssertionError(('missed recorded path fault', bad))
            controls += 1
            bad = [line + line, line[:-1], line[:-1] + '\r\n', line.replace('100', '101'),
                   'discarded=1 interrupted=2 request=0\n' + line, line + 'draft_requests=0 limits=2,\n',
                   line.replace('depths=0,', 'depths=0,,'), line[:-1] + ' decode_ns=1\n']
            for key, value in fields.items():
                if key.endswith('_ns'):
                    pair = f' {key}={value}'
                    bad.extend(line.replace(pair, replacement)
                               for replacement in ('', pair + pair, pair + '.5'))
            if live and policy != 'off':
                bad.append(line.replace('verify_ns=60', 'verify_ns=100'))
            for report, out in [(b, ANSWER) for b in bad] + [(line, ANSWER[:-1])]:
                try:
                    check(report, policy, live, timed, out)
                except (AssertionError, ValueError):
                    faults += 1
                    continue
                raise AssertionError(('missed single sample fault', report, out))
    print('PASS single samples', controls, 'faults', faults)


def timing():
    # Paired runs have no cpu_rounds. Include simultaneous reads of both
    # lines and an earlier final commit followed by a delayed read.
    received = [200] * 24
    for commits in ([], [(1, 10), (12, 100), (13, 110), (24, 200)]):
        check_intervals([100, 100], received, commits)
        for costs, request in (([100, 101], 1), ([201, 0], 0)):
            try:
                check_intervals(costs, received, commits)
            except AssertionError as error:
                assert error.args[0]['request'] == request
            else:
                raise AssertionError(('missed interval', commits, costs))
    off = dict(policy='off', decode_ns='100', decision_ns='0')
    assert decode_costs(off) == (0, 0, 0, 100)
    cpu = dict(off, policy='cpu', decision_ns='10', draft_ns='50', verify_ns='40')
    assert decode_costs(cpu) == (50, 40, 10, 100)
    maximum = (1 << 63) - 1
    assert decode_costs(dict(off, decode_ns=str(maximum))) == (0, 0, 0, maximum)
    assert pair_timings('answer', []) == dict(decode_ns=[], decision_ns=[])
    assert pair_timings('off', [off, off]) == dict(decode_ns=[100, 100], decision_ns=[0, 0])
    # Two answers can have identical totals and different cost splits.
    # Averages, copied first-answer costs and transposed columns all lose data.
    for policy in ('fixed', 'cpu'):
        first = dict(cpu, policy=policy, decision_ns='0' if policy == 'fixed' else '10')
        second = dict(first, draft_ns='20', verify_ns='70')
        for reports in ([first, second], [second, first]):
            saved = json.loads(json.dumps(pair_timings(policy, reports)))
            assert set(saved) == {'decode_ns', 'decision_ns', 'draft_ns', 'verify_ns'}
            for i, report in enumerate(reports):
                assert all(type(values[i]) is int and values[i] == int(report[key])
                           for key, values in saved.items())
    for row in (dict(off, decode_ns='-1'), dict(off, decode_ns='1_00'),
                dict(cpu, decode_ns=str(maximum + 1)), dict(off, decode_ns='9' * 4096),
                dict(off, decision_ns='1'), dict(cpu, policy='fixed', decision_ns='1'),
                dict(off, decision_ns='101'), dict(off, policy='fixed'),
                dict(cpu, draft_ns='-1'), dict(cpu, verify_ns='41')):
        try:
            decode_costs(row)
        except (AssertionError, KeyError):
            continue
        raise AssertionError(('missed cost', row))


def report_roundtrip(records, summary):
    panel = ''.join('PAIR ' + json.dumps(row) + '\n' for row in records)
    footer = 'PAIR_SUMMARY ' + json.dumps(summary, sort_keys=True) + '\n'
    report = panel + footer
    assert replay_pairs(io.StringIO('PASS trace\n' + report)) == summary

    def reject(text):
        assert text != report
        for replay in (replay_pairs, replay_costs):
            try:
                replay(io.StringIO(text))
            except (AssertionError, ValueError):
                continue
            raise AssertionError('accepted ambiguous or stale report')

    for bad in (panel, footer + panel, report + footer, report + panel,
                report[:-1], report.replace('\n', '', 1)):
        reject(bad)
    # The final value still agrees with the expected rotation or percentile.
    reject(report.replace('{', r'{"rotat\u0069on":0,', 1))
    reject(report.replace('{', '{"pid":NaN,', 1))
    reject(panel + 'PAIR_SUMMARY null\n' + footer)
    reject(report.replace('"p50":', '"p50":0,"p50":', 1))
    reject(panel + footer.replace('"stream": false', '"stream": 0', 1))
    reject(panel + footer.replace('"elapsed_ns": 300', '"elapsed_ns": 300.0', 1))
    reject(panel + footer.replace('"p50":', '"p50":1', 1))
    # A valid panel from another trial must not silently reuse this summary.
    changed = [dict(row, events=[[251, 2 * len(ANSWER), 24]]) for row in records]
    assert check_pairs(changed) != summary
    reject(''.join('PAIR ' + json.dumps(row) + '\n' for row in changed) + footer)


def matched_costs(records):
    # Different off baselines in each cell. Both policies have equal
    # two-answer decode totals but gain on one answer and lose on the other.
    rows = []
    for row in records:
        k = 2 * row['rotation'] + row['stream']
        if row['policy'] == 'off':
            row = dict(row, elapsed_ns=270 + k, decode_ns=[90 + k, 110 - k])
        else:
            row = dict(row, elapsed_ns=270 + (2 if row['policy'] == 'fixed' else 6),
                       decode_ns=[90, 110])
        rows.append(row)
    report = ''.join('PAIR ' + json.dumps(row) + '\n' for row in rows)
    report += 'PAIR_SUMMARY ' + json.dumps(check_pairs(rows)) + '\n'
    results = replay_costs(io.StringIO(report))
    assert len(results) == 12
    for result, row in zip(results, (r for r in rows if r['policy'] != 'off')):
        assert all(result[key] == row[key] for key in ('rotation', 'stream', 'policy'))
        k = 2 * row['rotation'] + row['stream']
        gap = (2 if row['policy'] == 'fixed' else 6) - k
        assert result['elapsed_delta_ns'] == result['outside_decode_delta_ns'] == gap
        draft_total = 25 if row['policy'] == 'cpu' and row['stream'] else 60
        assert result['residual_ns'] == gap - draft_total - sum(row['decision_ns'])
        first, reset = result['answers']
        for i, answer, delta in ((0, first, -k), (1, reset, k)):
            for field in ('draft_ns', 'verify_ns', 'decision_ns'):
                assert answer[field] == row[field][i]
            assert answer['decode_delta_ns'] == delta
            assert answer['residual_ns'] == delta - row['draft_ns'][i] - row['decision_ns'][i]
            assert answer['other_decode_delta_ns'] + row['verify_ns'][i] == answer['residual_ns']


def check_replays(summary, costs, performance):
    """Cross-check derived replay tables. This cannot authenticate the raw PAIR log."""
    def check_field(row, name, expected):
        # Plain equality also accepts False for zero and floats for counts.
        value = row[name]
        assert type(value) is type(expected) and value == expected, (name, value, expected)

    assert len(summary) == 6 and len(costs) == len(performance) == 12
    samples, seen, minimum_off = {}, set(), {}
    gaps = ('reset_first_ns', 'reset_ordinary_ns', 'reset_line_ns')
    for cost, pair in zip(costs, performance):
        key = tuple(pair[k] for k in ('rotation', 'policy', 'stream'))
        rotation, policy, stream = key
        assert type(rotation) is int and rotation in (1, 2, 3) and type(stream) is bool
        assert policy in ('cpu', 'fixed') and key not in seen
        for name in ('rotation', 'policy', 'stream'):
            check_field(cost, name, pair[name])
        seen.add(key)
        for label, pid, row in (('off', pair['off_pid'], pair['off']),
                                (policy, pair['pid'], pair['candidate'])):
            assert type(pid) is int and 0 < pid < 1 << 31
            # Both candidates in a cell must refer to the very same off run.
            cell = samples.setdefault((label, stream), {})
            assert cell.setdefault(rotation, (pid, row)) == (pid, row)
            for name in ('first_ns', 'ordinary_ns', 'line_ns', 'elapsed_ns'):
                assert type(row[name]) is int, (key, label, name)
            assert 0 < row['elapsed_ns'] < 1 << 63
            # A streamed ID cannot precede the first positive commit stamp.
            earliest = 1 if stream else 0
            assert earliest <= row['first_ns'] <= row['ordinary_ns'] <= row['line_ns'] <= row['elapsed_ns']
            check_field(row, 'tok_s', 2 * len(GREEDY) * 1_000_000_000 / row['elapsed_ns'])
            # A coalesced read obscures only an initial segment of reset gaps.
            previous = 0
            for name in gaps:
                gap = row[name]
                if gap is None:
                    assert not previous
                else:
                    assert type(gap) is int, (key, label, name)
                    assert 0 < gap <= row['elapsed_ns'] - row['line_ns'] and gap >= previous
                    previous = gap
        for name, base in pair['off'].items():
            trial = pair['candidate'][name]
            check_field(pair['delta'], name, None if None in (base, trial) else trial - base)
        check_field(pair, 'speedup', pair['off']['elapsed_ns'] / pair['candidate']['elapsed_ns'])
        check_field(cost, 'elapsed_delta_ns', pair['delta']['elapsed_ns'])
        answers = cost['answers']
        assert len(answers) == 2
        # Coercion during addition can hide an invalid operand even if both
        # residuals are correct. Check every cost before doing arithmetic.
        for record in (cost, *answers):
            for name, value in record.items():
                if name.endswith('_ns'):
                    assert type(value) is int, (key, name, value)
        # Both policies use the same off run. For each answer, the larger
        # of the two inferred lower bounds must fit both comparisons.
        bounds = minimum_off.setdefault(pair['off_pid'], [0, 0])
        for i, answer in enumerate(answers):
            parts = (answer['draft_ns'], answer['decision_ns'], answer['verify_ns'])
            assert min(parts) >= 0 and (policy == 'cpu' or answer['decision_ns'] == 0)
            minimum = sum(parts)
            if policy == 'cpu':
                # The two observed proposals need at least 2 + 1 ns.
                # The seed and four cooldown rounds are outside draft
                # and verification, but can include decision time.
                assert minimum >= 3
                spent = answer['draft_ns'] + answer['verify_ns']
                minimum = max(minimum, 5 + max(3, spent))
            bounds[i] = max(bounds[i], minimum - answer['decode_delta_ns'])
            assert answer['residual_ns'] == (answer['decode_delta_ns'] - answer['draft_ns']
                                               - answer['decision_ns'])
            assert answer['residual_ns'] == answer['verify_ns'] + answer['other_decode_delta_ns']
        outside = cost['outside_decode_delta_ns']
        assert cost['elapsed_delta_ns'] == outside + sum(a['decode_delta_ns'] for a in answers)
        assert cost['residual_ns'] == outside + sum(a['residual_ns'] for a in answers)

    assert len({pid for cell in samples.values() for pid, _ in cell.values()}) == 18
    # A merged read cannot bound the reset alone. Check cumulative times
    # after both policies contributed their bounds. In whole-line mode,
    # decode finishes before even the first ID is written. A streamed
    # answer can still be decoding until its final group.
    for cost, pair in zip(costs, performance):
        off_min = trial_min = 0
        end = 'line_ns' if pair['stream'] else 'first_ns'
        for i, floor in enumerate(minimum_off[pair['off_pid']]):
            off_min += floor
            trial_min += floor + cost['answers'][i]['decode_delta_ns']
            for label, duration in (('off', off_min), ('candidate', trial_min)):
                row = pair[label]
                limit = row['line_ns'] + (row['reset_' + end] or 0) if i else row[end]
                assert duration <= limit, (pair['off_pid'], label, i, duration, limit)
    assert {(r['policy'], r['stream']) for r in summary} == set(samples)
    resolved = {}
    for group in summary:
        policy, stream = key = (group['policy'], group['stream'])
        assert type(stream) is bool
        rows = [row for _, row in samples[key].values()]
        assert len(rows) == 3
        resolved[key] = {name: sum(row[name] is not None for row in rows) for name in gaps}
        for name in rows[0]:
            values = [row[name] for row in rows]
            check_field(group, name, None if None in values else median(values))
        if stream:
            check_field(group, 'groups', 6 * len(POLICIES[policy][2]))
            check_field(group, 'intervals', group['groups'] - 6)
            unresolved = group['unresolved']
            assert type(unresolved) is int and 0 <= unresolved <= group['intervals']
            assert (group['group_gap_ns'] is None) == (unresolved > 0)
            last_read = max(r['line_ns'] + (r['reset_line_ns'] or 0) for r in rows)
            for name in ('delivery_lag_ns', 'group_gap_ns'):
                if name == 'group_gap_ns' and unresolved:
                    continue
                ranks = [group[name][rank] for rank in ('p50', 'p95', 'p99', 'p100')]
                assert all(type(value) is int for value in ranks), (key, name, ranks)
                # At most 66 groups in this panel. Nearest-rank p99 must
                # equal the maximum. A zero gap would be unresolved.
                low = 1 if name == 'group_gap_ns' else 0
                p50, p95, p99, maximum = ranks
                assert low <= p50 <= p95 <= p99 == maximum <= last_read, (key, name, ranks)
        if policy == 'cpu':
            total = sum(a['decision_ns'] for c in costs if (c['policy'], c['stream']) == key
                        for a in c['answers'])
            check_field(group, 'cpu_decisions', 6 * len(POLICIES[policy][0]))
            check_field(group, 'decision_total_ns', total)
            check_field(group, 'decision_mean_ns', total / group['cpu_decisions'])
    return resolved


def matched_performance(records):
    # Make every off cell distinct. Fixed is slower and CPU is faster in each.
    rows = []
    for i, row in enumerate(records):
        cell = 2 * row['rotation'] + row['stream']
        shift = {'off': cell, 'fixed': 9, 'cpu': 1}[row['policy']]
        events = [[stamp + shift, size, count] for stamp, size, count in row['events']]
        events[3][0] += shift
        rows.append(dict(row, pid=101 + i, ppid=100, events=events, elapsed_ns=280 + shift))

    def panel(samples):
        return ''.join('PAIR ' + json.dumps(row) + '\n' for row in samples)

    def footer(samples):
        return 'PAIR_SUMMARY ' + json.dumps(check_pairs(samples)) + '\n'

    saved = footer(rows)
    results = replay_performance(io.StringIO(panel(rows) + saved))
    summary = replay_pairs(io.StringIO(panel(rows) + saved))
    costs = replay_costs(io.StringIO(panel(rows) + saved))
    resolved = check_replays(summary, costs, results)
    assert all(count == 3 for cell in resolved.values() for count in cell.values())
    # The raw records have already passed. Catch a subsequent table mix-up.
    cpu = next(row for row in summary if row['policy'] == 'cpu' and row['stream'])
    first, retry = costs[0]['answers']
    lag = cpu['delivery_lag_ns']
    for source, field, wrong in ((results[0], 'off_pid', results[0]['pid']),
                                 (results[0], 'pid', 1 << 31),
                                 (results[0], 'pid', results[-1]['pid']),
                                 (costs[0], 'rotation', 2),
                                 (costs[0], 'rotation', float(costs[0]['rotation'])),
                                 (costs[0], 'stream', int(costs[0]['stream'])),
                                 (costs[0], 'answers', costs[0]['answers'][:1]),
                                 (costs[0], 'residual_ns', float(costs[0]['residual_ns'])),
                                 (retry, 'decision_ns', False),
                                 (first, 'residual_ns', float(first['residual_ns'])),
                                 (summary[0], 'stream', int(summary[0]['stream'])),
                                 (summary[0], 'elapsed_ns', float(summary[0]['elapsed_ns'])),
                                 (cpu, 'groups', float(cpu['groups'])),
                                 (cpu, 'unresolved', float(cpu['unresolved'])),
                                 (lag, 'p95', float(lag['p95'])),
                                 (lag, 'p50', -1),
                                 (lag, 'p95', lag['p99'] + 1),
                                 (lag, 'p100', lag['p99'] + 1),
                                 (cpu, 'delivery_lag_ns', dict.fromkeys(lag, 1000)),
                                 (cpu, 'decision_total_ns', float(cpu['decision_total_ns'])),
                                 (results[0]['delta'], 'reset_line_ns', False),
                                 (summary[0], 'reset_first_ns', None),
                                 (results[0]['candidate'], 'tok_s', 12e9 / results[0]['candidate']['elapsed_ns'])):
        old = source[field]
        source[field] = wrong
        try:
            check_replays(summary, costs, results)
        except AssertionError:
            pass
        else:
            raise AssertionError(('accepted mismatched replay', field))
        finally:
            source[field] = old
    # Corrupt one nonmedian arrival and its matching delta together.
    # Ordering and all summary values still agree.
    changed = json.loads(json.dumps(results))
    trial = next(p for p in changed if p['rotation'] == 1 and p['stream']
                 and p['policy'] == 'fixed')
    trial['candidate']['first_ns'] = 0
    trial['delta']['first_ns'] = -trial['off']['first_ns']
    try:
        check_replays(summary, costs, changed)
    except AssertionError:
        pass
    else:
        raise AssertionError('accepted streamed ID without a positive commit timestamp')

    def shift_decode(cost, side, shift):
        # Keep all residual equations intact while moving a decode delta.
        answer = cost['answers'][side]
        answer['decode_delta_ns'] += shift
        answer['residual_ns'] += shift
        answer['other_decode_delta_ns'] += shift
        cost['outside_decode_delta_ns'] -= shift

    for side in (0, 1):
        for fault in ('negative', 'decision', 'off', 'candidate'):
            bad = json.loads(json.dumps(costs))
            cost = bad[0]
            assert cost['policy'] == 'fixed'
            answer = cost['answers'][side]
            if fault == 'decision':
                answer['draft_ns'] -= 1
                answer['decision_ns'] += 1
            elif fault == 'negative':
                answer['other_decode_delta_ns'] += answer['verify_ns'] + 1
                answer['verify_ns'] = -1
            else:
                # Retry: 90 + 170 ns just exceeds the 259 ns final read.
                shift_decode(cost, side, -70 if fault == 'off' else 170)
            try:
                check_replays(summary, bad, results)
            except AssertionError:
                continue
            raise AssertionError(('accepted impossible timing', side, fault))
    # Rotation three, whole lines: first IDs arrived at 101/203 ns
    # (off) and 104/209 ns (fixed). Raise the off floor by shifting
    # both comparisons, or raise fixed alone with CPU floors of 85/99.
    for side, bounds in enumerate(((-11, 19), (-13, 20))):
        for shift in bounds:
            changed = json.loads(json.dumps(costs))
            trials = [c for c in changed if c['rotation'] == 3 and not c['stream']
                      and (shift < 0 or c['policy'] == 'fixed')]
            for cost in trials:
                shift_decode(cost, side, shift)
            check_replays(summary, changed, results)
            for cost in trials:
                shift_decode(cost, side, 1 if shift > 0 else -1)
            try:
                check_replays(summary, changed, results)
            except AssertionError:
                continue
            raise AssertionError(('accepted whole-line decode after first ID', side, shift))
    # The first CPU answer spends 80 ns on proposals and 3 ns on
    # decisions. Its minimum is 85, not 83: the off read at 101 ns
    # leaves exactly 16 ns for the difference.
    changed = json.loads(json.dumps(costs))
    cpu = next(c for c in changed if c['rotation'] == 3 and not c['stream']
               and c['policy'] == 'cpu')
    shift_decode(cpu, 0, -16)
    check_replays(summary, changed, results)
    shift_decode(cpu, 0, -1)
    try:
        check_replays(summary, changed, results)
    except AssertionError:
        pass
    else:
        raise AssertionError('accepted CPU costs without a timed seed and cooldown')
    # Fixed requires at least 140 ns before reset, CPU requires 113 ns
    # after it. Either comparison alone still fits if we add another ns.
    shared = json.loads(json.dumps(costs))
    fixed, cpu = [c for c in shared if c['rotation'] == 1 and c['stream']]
    assert (fixed['policy'], cpu['policy']) == ('fixed', 'cpu')
    shift_decode(fixed, 0, -50)
    shift_decode(cpu, 1, -81)
    check_replays(summary, shared, results)
    shift_decode(cpu, 1, -1)
    try:
        check_replays(summary, shared, results)
    except AssertionError:
        pass
    else:
        raise AssertionError('accepted conflicting decode bounds for the same off run')
    assert len(results) == 12
    for result in results:
        cell = 2 * result['rotation'] + result['stream']
        shift = {'fixed': 9, 'cpu': 1}[result['policy']]
        base = rows[result['off_pid'] - 101]
        assert base['policy'] == 'off'
        assert all(base[k] == result[k] for k in ('stream', 'rotation'))
        assert result['off']['tok_s'] == 24e9 / (280 + cell)
        assert result['candidate']['tok_s'] == 24e9 / (280 + shift)
        assert result['delta']['tok_s'] == 24e9 / (280 + shift) - 24e9 / (280 + cell)
        assert result['speedup'] == (280 + cell) / (280 + shift)
        for field in ('elapsed_ns', 'first_ns', 'ordinary_ns', 'line_ns', 'reset_first_ns'):
            assert result['delta'][field] == shift - cell
        assert result['delta']['reset_line_ns'] == 0

    # With one read per commit, zero lag is possible but no gap can be zero.
    def read_groups(row):
        tokens = (ANSWER * 2).split()
        events = []
        previous = 0
        for end, stamp in row['commits']:
            size = sum(len(token) + 1 for token in tokens[previous:end])
            events.append([stamp, size, end - previous])
            previous = end
        return dict(row, events=events)

    spaced = [read_groups(r) if r['stream'] else r for r in rows]
    stats = check_pairs(spaced)
    pairs = replay_performance(io.StringIO(panel(spaced) + footer(spaced)))
    check_replays(stats, costs, pairs)
    for group in stats:
        if group['stream']:
            assert group['delivery_lag_ns']['p100'] == 0
            gaps = group['group_gap_ns']
            old = gaps['p50']
            gaps['p50'] = 0
            try:
                check_replays(stats, costs, pairs)
            except AssertionError:
                pass
            else:
                raise AssertionError('accepted zero gap in resolved stream')
            finally:
                gaps['p50'] = old

    # One unresolved reset in either run invalidates only that observed gap.
    for index in (0, 3):
        events = [[190, len(ANSWER) + 3, 13], [250, len(ANSWER) - 3, 11]]
        mixed = rows.copy()
        mixed[index] = dict(rows[index], events=events)
        comparisons = replay_performance(io.StringIO(panel(mixed) + footer(mixed)))
        counts = check_replays(check_pairs(mixed), costs, comparisons)
        cell = (mixed[index]['policy'], mixed[index]['stream'])
        assert counts[cell] == dict(reset_first_ns=2, reset_ordinary_ns=3, reset_line_ns=3)
        for result in comparisons:
            affected = 101 + index in (result['pid'], result['off_pid'])
            assert (result['delta']['reset_first_ns'] is None) == affected
            assert result['delta']['reset_ordinary_ns'] is not None

    def reject(text, readers=(replay_pairs, replay_costs, replay_performance)):
        for reader in readers:
            try:
                reader(io.StringIO(text))
            except (AssertionError, ValueError):
                continue
            raise AssertionError(('accepted an incomplete or mixed experiment', reader.__name__))

    reject(panel(rows[:-1]) + saved)
    # json.loads accepts CR as trailing whitespace. Preserve the native
    # LF contract for each of the eighteen samples and the final summary.
    lines = (panel(rows) + saved).splitlines(keepends=True)
    for i, line in enumerate(lines):
        reject(''.join([*lines[:i], line[:-1] + '\r\n', *lines[i+1:]]))
    reject(panel(rows) + saved.replace('"elapsed_ns": 284', '"elapsed_ns": 283', 1))
    # Sliding the last run leaves every median and paired delta intact.
    last = rows[-1]
    latest = (1 << 63) - 1 - last['elapsed_ns']
    boundary = [*rows[:-1], dict(last, start_ns=latest)]
    assert check_pairs(boundary) == summary
    reject(panel([*rows[:-1], dict(last, start_ns=latest + 1)]) + saved)
    # Complete legacy panels retain their original summaries and costs.
    legacy = [{k: v for k, v in row.items() if k not in ('pid', 'ppid')} for row in rows]
    for reader in (replay_pairs, replay_costs):
        assert reader(io.StringIO(panel(legacy) + saved)) == reader(io.StringIO(panel(rows) + saved))
    reject(panel(legacy) + saved, (replay_performance,))
    for field, value in (('returncode', 1), ('interrupted', 1), ('cpu_rounds', [])):
        for i, row in enumerate(rows):
            bad = dict(row, **{field: value})
            reject(panel([*rows[:i], bad, *rows[i+1:]]) + saved)
        reject(panel([dict(legacy[0], **{field: value}), *legacy[1:]]) + saved,
               (replay_pairs, replay_costs))
    reject(panel([legacy[0], *rows[1:]]) + saved)
    reject(panel([*legacy[:-1], rows[-1]]) + saved)
    # False-like placeholders cannot stand for a line-mode commit list.
    assert rows[0]['commits'] == []
    for invalid in (False, None, 0, '', {}):
        reject(panel([dict(rows[0], commits=invalid), *rows[1:]]) + saved)
    # A uniformly invalid parent still passes equality across all 18 runs.
    reject(panel([dict(row, ppid=1 << 31) for row in rows]) + saved)
    for key, values in [('ppid', (None, 0, 99, 100.0)), ('pid', (None, -1, True, 100, 101, 1 << 31))]:
        for value in values:
            bad = rows[-1].copy()
            if value is None:
                del bad[key]
            else:
                bad[key] = value
            reject(panel([*rows[:-1], bad]) + saved)


def trial_traces():
    from pathlib import Path
    import tempfile
    from unittest.mock import patch
    from commit_stream import read_trace_pair, trace_trials

    # Keep the first bad physical row and FP32 word, even with another
    # later mismatch or a reset truncated in the middle of that word.
    first = bytes(range(36))
    with patch('commit_stream.ROW_BYTES', 12):
        assert read_trace_pair(io.BytesIO(first * 2), 'fixed', 3) == first
        for offset in range(len(first)):
            row, byte = divmod(offset, 12)
            changed = bytearray(first)
            changed[offset] ^= 1
            changed[-1] ^= 2
            for reset in (changed, first[:offset]):
                try:
                    read_trace_pair(io.BytesIO(first + reset), 'fixed', 3)
                except AssertionError as error:
                    word = offset - offset % 4
                    assert error.args[0] == ('reset mismatch', 'fixed', 1, row,
                                             min(12, len(reset) - row * 12), 'word', byte // 4,
                                             reset[word:word+4].hex(), first[word:word+4].hex())
                else:
                    raise AssertionError(('missed reset difference', offset))
        for bad in (first[:-1], first * 2 + b'x'):
            try:
                read_trace_pair(io.BytesIO(bad), 'fixed', 3)
            except AssertionError:
                continue
            raise AssertionError('accepted wrong trace length')

    inherited = {'KESTREL_' + key: 'old' for key in (
        'STEP_TRACE', 'DRAFT_TRACE', 'INTERRUPT_TRIALS', 'ROUND_TIMING', 'COMMIT_STREAM',
        'CPU_TRACE', 'MIXER_TRACE', 'CONV_TRACE', 'INDEXER12_TRACE', 'INDEXER12_KEYS',
        'INDEXER12_QUERIES', 'INDEXER12_SCALES', 'FP8_PROJECTION_TRACE')}
    with patch.dict(os.environ, inherited, KESTREL_FP8_KV='0'):
        for policy in POLICIES:
            for stream in (False, True):
                env = trial_environment(policy, stream, None, False)
                expected = {'KESTREL_COMMIT_STREAM': '1'} if stream else {}
                assert {k: env[k] for k in inherited if k in env} == expected
                assert env['KESTREL_FP8_KV'] == '0'
        traced = trial_environment('cpu', True, 'new', True)
        assert {k: traced[k] for k in inherited if k in traced} == {
            'KESTREL_CPU_TRACE': '1', 'KESTREL_STEP_TRACE': 'new', 'KESTREL_COMMIT_STREAM': '1'}
        assert inherited.items() <= os.environ.items()

    # The two ordinary traces are identical. A missing off trace must
    # never be satisfied by the preceding answer, even after a reset.
    def capture(exe, checkpoint, prompt, policy, stream, trace, **options):
        seen.append(policy)
        if policy != missing:
            trace.write_bytes(b'answer\n' * 2)
        assert trace.read_bytes() == b'answer\n' * 2

    for missing in (None, 'off'):
        seen = []
        with tempfile.TemporaryDirectory() as tmp, patch('commit_stream.run', capture):
            try:
                trace_trials('exe', 'checkpoint', [], Path(tmp), cpu_trace=True)
            except FileNotFoundError:
                assert missing == 'off' and seen == ['answer', 'off']
            else:
                assert missing is None, 'accepted stale answer trace'
                assert seen == ['answer', *POLICIES]


def paired_panel():
    # A single read can contain both answers, with no observable reset gap.
    records = []
    for rotation, order in enumerate(('off fixed cpu', 'fixed cpu off', 'cpu off fixed'), 1):
        first_modes = (True, False, True) if rotation == 2 else (False, True, False)
        for policy, first in zip(order.split(), first_modes):
            for stream in (first, not first):
                ends = POLICIES[policy][2]
                commits = [[base + end, 10 * (base + end)] for base in (0, 12) for end in ends]
                row = dict(rotation=rotation, policy=policy, stream=stream,
                           start_ns=300 * len(records), elapsed_ns=300,
                           decode_ns=[90, 100], decision_ns=[0, 0],
                           events=[[250, 2 * len(ANSWER), 24]], commits=commits if stream else [])
                if policy != 'off':
                    row.update(draft_ns=[10, 50], verify_ns=[80, 50])
                if policy == 'cpu':
                    row.update(verify_ns=[70, 40], decision_ns=[rotation, 5 if stream else 9])
                    if stream:
                        # Leave 1 ns for the cold seed in the exact-boundary
                        # samples, without changing either proposal window.
                        for group in commits:
                            if group[0] in (10, 22):
                                group[1] -= 1
                        # Only groups 1→3 and 7→8 contain a live proposal.
                        row.update(draft_ns=[10, 15], verify_ns=[13, 12])
                records.append(row)
    together = check_pairs(records)
    assert len(together) == 6
    report_roundtrip(records, together)
    matched_costs(records)
    for sample in together:
        for name in ('first_ns', 'ordinary_ns', 'line_ns'):
            assert sample[name] == 250 and sample['reset_' + name] is None
        assert sample['tok_s'] == 80_000_000
        if sample['policy'] == 'cpu':
            total = 21 if sample['stream'] else 33
            assert sample['cpu_decisions'] == 60 and sample['decision_total_ns'] == total
            assert sample['decision_mean_ns'] == total / 60
        else:
            assert 'cpu_decisions' not in sample
        if sample['stream']:
            assert sample['groups'] == 6 * len(POLICIES[sample['policy']][2])
            assert sample['unresolved'] == sample['intervals'] == sample['groups'] - 6
            assert sample['group_gap_ns'] is None
        else:
            assert 'group_gap_ns' not in sample

    # Read up to the first digit of 1073, split the line at reset,
    # and receive the two delimiters in the second answer separately.
    size = len(ANSWER)
    separate = []
    for row in records:
        delay = (9, 3, 6)[row['rotation'] - 1]
        events = [[95, 4, 1], [110, 4, 1], [150, size - 8, 10],
                  [191, 3, 1], [200 + delay, 5, 1], [250, size - 8, 10]]
        separate.append(dict(row, events=events, elapsed_ns=280 + delay))
    matched_performance(separate)
    for sample in check_pairs(separate):
        assert (sample['first_ns'], sample['ordinary_ns'], sample['line_ns']) == (95, 110, 150)
        assert (sample['reset_first_ns'], sample['reset_ordinary_ns'],
                sample['reset_line_ns']) == (41, 56, 100)
        assert sample['elapsed_ns'] == 286 and sample['tok_s'] == 24_000_000_000 / 286

    # One ambiguous repetition invalidates only the affected median.
    for count, width in ((1, 3), (2, 8)):
        events = [[190, size + width, 12 + count], [250, size - width, 12 - count]]
        mixed = check_pairs([dict(separate[0], events=events), *separate[1:]])
        assert mixed[0]['reset_first_ns'] is None
        assert mixed[0]['reset_ordinary_ns'] == (56 if count == 1 else None)
        assert mixed[0]['reset_line_ns'] == 100
        assert mixed[1]['reset_first_ns'] == 41

    def reject(rows):
        try:
            check_pairs(rows)
        except AssertionError:
            return
        raise AssertionError('accepted corrupt paired panel')

    reject(records[:-1])
    reject(records[:1] + records)
    reject(records[1::-1] + records[2:])
    reject([records[0], dict(records[1], start_ns=299), *records[2:]])
    # A coalesced read can mask an impossible decode cost if the read,
    # elapsed time and next start were shifted together.
    huge = 1 << 63
    reject([*records[:-2], dict(records[-2], elapsed_ns=huge + 250, decode_ns=[huge, 100],
                                 events=[[huge + 250, 2 * size, 24]]),
            dict(records[-1], start_ns=huge + 10000)])
    reject([*records[:2], dict(records[2], verify_ns=[80, 51]), *records[3:]])
    reject([*records[:2], dict(records[2], draft_ns=[10]), *records[3:]])
    for index in (0, 1, 2, 3):
        # Leave headroom so the ordinary total-cost bound cannot catch it.
        for decision in ([1, 0], [0, 1]):
            bad = dict(records[index], decision_ns=decision, decode_ns=[91, 101])
            reject([*records[:index], bad, *records[index + 1:]])

    # CPU cooldown requires a 2 ns hit, four timed ordinary rounds and
    # a timed miss. A leading decision can contribute to the hit.
    for index, row in enumerate(records):
        if row['policy'] != 'cpu':
            continue
        if row['stream']:
            # The second proposal still has ample time. Shrinking the
            # first window alone must fail even if both together fit.
            commits = [pair.copy() for pair in row['commits']]
            for start in (0, len(POLICIES['cpu'][0])):
                commits[start + 1][1] = commits[start][1] + 2
            edge = dict(row, commits=commits, draft_ns=[2, 2], verify_ns=[6, 6])
        else:
            edge = dict(row, decode_ns=[8, 15], draft_ns=[0, 2],
                        verify_ns=[2, 8], decision_ns=[1, 0])
        check_pairs([*records[:index], edge, *records[index + 1:]])
        for side in range(2):
            if row['stream']:
                commits = [pair.copy() for pair in edge['commits']]
                commits[side * len(POLICIES['cpu'][0]) + 1][1] -= 1
                bad = dict(edge, commits=commits)
            else:
                costs = edge['decode_ns'].copy()
                costs[side] -= 1
                bad = dict(edge, decode_ns=costs)
            reject([*records[:index], bad, *records[index + 1:]])
        if not row['stream']:
            reject([*records[:index], dict(edge, decision_ns=[0, 0]), *records[index + 1:]])

    # All three policies end at IDs 10 and 12. Delay just the penultimate
    # group of answer two to make the two lower bounds distinct. Keep
    # components below even the invalid duration to isolate this check.
    for index, row in enumerate(records):
        if not row['stream']:
            continue
        commits = [[end, stamp + (10 if end == 22 else 0)] for end, stamp in row['commits']]
        exact = dict(row, commits=commits)
        if row['policy'] == 'fixed':
            exact.update(draft_ns=[10, 10], verify_ns=[60, 60])
        check_pairs([*records[:index], exact, *records[index + 1:]])
        for side, costs in enumerate(([89, 100], [90, 99])):
            bad = dict(exact, decode_ns=costs)
            if row['policy'] == 'cpu':
                # The interior publications alone fit exactly, but a
                # zero-duration seed cannot enable the next proposal.
                try:
                    check_pair_events(bad)
                except AssertionError as exc:
                    assert exc.args[0]['request'] == side
                    assert exc.args[0]['minimum_ns'] == costs[side] + 1
                else:
                    raise AssertionError('accepted a CPU proposal without a timed seed')
            reject([*records[:index], bad, *records[index + 1:]])

        # The first answer allows 110 ns (fixed) or 20 + 10 ns (CPU).
        # Delay the next seed to give the retry 1 ns less. Decisions can
        # occur outside those windows, even with both costs at the limit.
        if row['policy'] != 'off':
            limit = 110 if row['policy'] == 'fixed' else 30
            shifted = [[end, stamp + (end == 13)] for end, stamp in row['commits']]
            edge = dict(row, commits=shifted, decode_ns=[120, 120], draft_ns=[10, 10],
                        verify_ns=[limit - 10, limit - 11])
            assert check_pair_events(edge) == [250] * 24
            check_pairs([*records[:index], edge, *records[index + 1:]])
            for side in range(2):
                verify = edge['verify_ns'].copy()
                verify[side] += 1
                bad = dict(edge, verify_ns=verify)
                try:
                    check_pair_events(bad)
                except AssertionError as exc:
                    assert exc.args == (dict(index=None, request=side, spent=limit - side + 1,
                                             budget=limit - side, row=bad),)
                else:
                    raise AssertionError('accepted over-budget sample before panel replay')
                reject([*records[:index], bad, *records[index + 1:]])

    # Split the first digit from its delimiter on either side of reset.
    for base in (0, 12):
        size = len(ANSWER) if base else 0
        prefix = [[120, size, base]] if base else []
        for delta in (0, -1):
            events = prefix + [[10 * (base + 1) + delta, 1, 0],
                               [250, 2 * len(ANSWER) - size - 1, 24 - base]]
            rows = [records[0], dict(records[1], events=events), *records[2:]]
            if delta:
                reject(rows)
            else:
                check_pairs(rows)


def group_delivery():
    # The long reset gap and the intra-group reads must not enter the sample.
    commits = [(1, 8), (5, 11), (12, 18), (13, 1000), (17, 1009), (24, 1018)]
    received = [10] + [12] * 3 + [15] + [20] * 7 + [1001] + [1010] * 4 + [1020] * 7
    stats = group_metrics([(received, commits)])
    assert stats['intervals'] == 4 and stats['unresolved'] == 0
    assert stats['group_gap_ns'] == dict(p50=5, p95=10, p99=10, p100=10)
    assert stats['delivery_lag_ns'] == dict(p50=2, p95=4, p99=4, p100=4)
    assert percentiles_ns(range(101)) == dict(p50=50, p95=95, p99=99, p100=100)
    received[:5] = [15] * 5
    merged = group_metrics([(received, commits)])
    assert merged['unresolved'] == 1 and merged['group_gap_ns'] is None
    assert merged['delivery_lag_ns']['p100'] == 7


def eos_costs(exe):
    # Correction EOS, bonus EOS, first rejection and accepted EOS.
    # The accepted EOS is staged, then only the ordinary prefix is replayed.
    for interrupt in (False, True):
        env = os.environ.copy()
        env.pop('KESTREL_INTERRUPT_TRIALS', None)
        if interrupt:
            env['KESTREL_INTERRUPT_TRIALS'] = '1'
        result = subprocess.run([exe, '--eos-costs'], capture_output=True, check=True, env=env)
        assert result.stdout == b'1 2 3 4\n' * 8
        lines = iter(result.stderr.decode().splitlines())
        for depth, writes, ordinary in ((3, 5, 1), (2, 2, 1), (3, 4, 2), (2, 3, 2)):
            for stream in (False, True):
                calls, rows = 1, writes
                if interrupt:
                    assert next(lines) == f'discarded=1 interrupted={writes}'
                    # A discarded batch, then every interrupted prefix.
                    calls += 1 + writes
                    rows += depth + sum(range(1, writes + 1))
                row = dict(field.split('=', 1) for field in next(lines).split())
                assert ('commits' in row) == stream
                expected = (100 * calls, 10 * rows, 0, 100 * calls + 10 * (rows + ordinary))
                assert decode_costs(row) == expected, (row, expected)
        assert not list(lines)


def retry_scores(depth, writes):
    rows = [bytes((i, 8, 0, 255)) for i in range(depth)]
    expected = b''.join(rows) * (2 * (writes + 2))
    check_retry_scores(io.BytesIO(expected), rows, writes)
    for i in range(0, len(expected), 4):
        changed = bytearray(expected)
        changed[i] ^= 1
        try:
            check_retry_scores(io.BytesIO(changed), rows, writes)
        except AssertionError as error:
            attempt, step = divmod(i // 4, depth)
            assert error.args[0][1:4] == (*divmod(attempt, writes + 2), step)
        else:
            raise AssertionError(('missed draft difference', i))
    for bad in (expected[:-1], expected + b'x'):
        try:
            check_retry_scores(io.BytesIO(bad), rows, writes)
        except AssertionError:
            continue
        raise AssertionError('accepted wrong draft length')


def capture_endings():
    # Exercise real pipes. In-memory strings alone cannot catch text=True
    # translating a lone CR or CRLF before the receiver sees it.
    echo = ('import sys; data = sys.stdin.buffer.read(); '
            'sys.stdout.buffer.write(data); sys.stderr.buffer.write(data)')
    panel = '34\r1073\r\n2731\n14852'
    result = capture_policy([sys.executable, '-B', '-c', echo], os.environ, panel)
    assert result.stdout == result.stderr == panel
    fail = "import sys; sys.stderr.buffer.write(b'\\xff'); sys.exit(7)"
    try:
        capture_policy([sys.executable, '-B', '-c', fail], os.environ)
    except subprocess.CalledProcessError as error:
        assert error.returncode == 7 and error.stderr == b'\xff'
    else:
        raise AssertionError('lost policy exit status')


def reset_pairs(exe):
    """Run the short Nano anchor panel without interruption injection."""
    env = os.environ.copy()
    env.pop('KESTREL_INTERRUPT_TRIALS', None)
    cases = rejected = 0
    for anchor, hits in ((0, 3), (3, 2), (4, 1), (5, 0)):
        modes = [(3, False), (3, True)]
        if anchor in (0, 4):
            modes.append((2, True))
        for depth, live in modes:
            keep = min(hits, depth)
            panel = [len(GREEDY), anchor, depth, int(live), *GREEDY, *WINDOWS[anchor][:depth]]
            result = capture_policy([exe, '--interrupted-pairs'], env, ' '.join(map(str, panel)) + '\n')

            def check(out, log):
                run = subprocess.CompletedProcess(result.args, 0, out, log)
                check_reset_pair(run, GREEDY, anchor, depth, keep, live)

            check(result.stdout, result.stderr)
            if live and anchor == 5:
                # complete_reference replays this anchor without interruption.
                pair = check_delivery('at=5', False, result.returncode,
                                      result.stdout.encode(), result.stderr.encode())
                assert [row['accepted'] for row in pair] == ['0', '0']
                # Leave proposed/accepted intact. An incorrect batch, path
                # or clock on either answer cannot supply the missing trace.
                for request in range(2):
                    for key, value in (('calls', '10'), ('depths', '0,3,'),
                                       ('decision_ns', '1'), ('decode_ns', '0'),
                                       ('batch_calls', '2'), ('batch_rows', '4')):
                        lines = result.stderr.splitlines(keepends=True)
                        field = f'{key}={pair[request][key]}'
                        lines[request] = lines[request].replace(field, f'{key}={value}')
                        try:
                            check_delivery('at=5', False, 0, result.stdout.encode(),
                                           ''.join(lines).encode())
                        except AssertionError as error:
                            assert error.args[0]['reports_read'] == request
                        else:
                            raise AssertionError(('accepted invalid anchor 23', request, key))
            cases += 1
            rows = result.stderr.splitlines(keepends=True)
            fields = f'proposed={depth} accepted={keep} '
            faults = [(result.stdout[:-1], result.stderr)]
            for i in range(2):
                # Keep both substrings in the log, but put them on the same answer.
                moved = rows.copy()
                moved[i] = rows[i].replace(fields, fields * 2)
                moved[1-i] = rows[1-i].replace(fields, '')
                faults.append((result.stdout, ''.join(moved)))
                for key in ('policy=at=', 'calls=', 'depths=', 'decision_ns='):
                    bad = rows.copy()
                    bad[i] = rows[i].replace(key, key + '9', 1)
                    faults.append((result.stdout, ''.join(bad)))
            for out, log in faults:
                try:
                    check(out, log)
                except AssertionError:
                    rejected += 1
                else:
                    raise AssertionError(('accepted invalid reset pair', anchor, depth, live, log))
    assert (cases, rejected) == (10, 110)
    print('PASS anchor reset pairs', cases, 'rejected', rejected)


def interrupted_pairs(exe):
    # Synthetic ordinary prefix and EVD-087 terminal IDs. The rejected
    # recursive branch can itself stop early at a proposed EOS.
    ids = [34] * 369 + [4360, 1063, 2]
    cases = [(ids, 368, [4360, 1063, 1073], False, 2, 5, 0),
             (ids, 368, [4360, 1063], False, 2, 2, 0),
             (ids, 369, [1063, 2], True, 2, 3, 0)]
    for draft in ([2], [1732, 2], [1732, 8, 6]):
        cases.append((ids, 368, draft, True, 0, len(draft) + 1, 1))
    # EVD-107 anchors 18/21/22/23, both recorded and immediate sources.
    for anchor, keep, writes, trailing in ((0, 3, 4, 6), (3, 2, 6, 4),
                                          (4, 1, 5, 4), (5, 0, 4, 4)):
        for live in (False, True):
            cases.append((GREEDY, anchor, WINDOWS[anchor], live, keep, writes, trailing))
    panel = ''.join(' '.join(map(str, [len(seq), anchor, len(draft), int(live), *seq, *draft]))
                    + '\n' for seq, anchor, draft, live, *_ in cases)
    result = capture_policy([exe, '--interrupted-pairs'],
                            dict(os.environ, KESTREL_INTERRUPT_TRIALS='indexed'), panel)
    assert result.stdout == ''.join((' '.join(map(str, seq)) + '\n') * 2 for seq, *_ in cases)
    log = iter(result.stderr.splitlines(keepends=True))
    rejected = 0
    for _, anchor, draft, live, keep, writes, trailing in cases:
        if live:
            retry_scores(len(draft), writes)

        def validate(lines):
            check_interrupted(''.join(lines), anchor, len(draft), keep, writes, live, trailing)

        a, b, c, d = (next(log) for _ in range(4))
        validate([a, b, c, d])
        bad = [[a, c, b, d], [a, d, c, b], [c, b, a, d], [a, b, a, b],
               [a, b, c, d[:-1]], [a, b, c, d, a],
               [a, b, 'draft_requests=0 limits=2,2,\n', c, d],
               [a, b, c, d, 'draft_requests=1 limits=2,2,\n']]
        for i in (1, 3):
            lines = [a, b, c, d]
            row = lines[i]
            changes = [row[:-1] + '\r', row[:-1] + '\r\n',
                       row.replace('calls=', 'calls=9', 1),
                       row.replace('decode_ns=', 'decode_ns=9223372036854775808', 1),
                       row.replace('accepted=', 'accepted=99 accepted='),
                       row.replace('decision_ns=0', 'decision_ns=1')]
            if live:
                metrics = dict(field.split('=', 1) for field in row.split())
                limit = int(metrics['draft_ns']) + int(metrics['verify_ns'])
                changes.extend([row.replace('batch_rows=', 'batch_rows=9'),
                                row.replace('batch_calls=', 'batch_calls=9'),
                                row.replace('decode_ns=' + metrics['decode_ns'], f'decode_ns={limit-1}')])
            else:
                changes.append(row.replace('calls=', 'batch_rows=0 calls='))
            for changed in changes:
                assert changed != row
                bad.append(lines[:i] + [changed] + lines[i+1:])
        for broken in bad:
            try:
                validate(broken)
            except AssertionError:
                rejected += 1
            else:
                raise AssertionError(('accepted invalid interruption report', broken))
    assert not list(log)
    print('PASS indexed interruption pairs', len(cases), 'rejected', rejected)


def encode(ids):
    return [struct.pack('<I', token) for token in ids]


def switch_trial(exe, ids, a, b, old, new, *, exact=False, count=None):
    assert len(old) == len(new)
    panel = [len(ids), a, len(old), 1, *ids, *old]
    mode = '--switch-limit' if exact else '--switch-pairs'
    if count is not None:
        assert not exact
        mode = '--switch-budget'
        panel.append(count)
    panel.extend([b, *new])
    result = capture_policy([exe, mode], dict(os.environ, KESTREL_INTERRUPT_TRIALS='indexed'),
                            ' '.join(map(str, panel)) + '\n')
    assert result.stdout == ' '.join(map(str, ids)) + '\n'
    lines = result.stderr.splitlines()

    def trace(label):
        parts = [line.split()[1:] for line in lines if line.startswith(label+' ')]
        assert len(parts) == 2
        return b''.join(encode(int(token) for part in parts for token in part))

    return result, trace('writes'), trace('drafts')


def switched_pairs(exe):
    def reference(anchor, keep):
        start = anchor + 1
        rows = GREEDY[:-1].copy()
        if keep < 3:
            rows[start:start] = WINDOWS[anchor]
        return anchor, keep, start, encode(rows), encode(WINDOWS[anchor])

    cases = [reference(a, k) for a, k in [(0, 3), (3, 2), (4, 1), (5, 0)]]
    total = identical = faults = target_rows = draft_rows = 0
    for first, second in permutations(cases, 2):
        a, b = first[0], second[0]
        for seed in (b, a):  # A stale draft can be fully corrected by the target.
            result, rows, scores = switch_trial(exe, GREEDY, a, b, WINDOWS[a], WINDOWS[seed])
            lines = result.stderr.splitlines()
            report, = [line for line in lines if line.startswith('policy=')]

            def validate(target, draft):
                check_switched(normal, GREEDY, io.BytesIO(target), io.BytesIO(draft), first, second,
                               count=len(GREEDY))

            if seed == b:
                normal = result
                validate(rows, scores)
                good_rows, good_scores, good_report = rows, scores, report
                target_rows += len(rows) // 4
                draft_rows += len(scores) // 4
                total += 1
                bad = [(rows[:-1], scores), (rows+b'x', scores),
                       (rows, scores[:-1]), (rows, scores+b'x')]
                for trace_index, data in enumerate((rows, scores)):
                    for pos in range(0, len(data), 4):
                        changed = bytearray(data)
                        changed[pos] ^= 1
                        bad.append((rows, changed) if trace_index else (changed, scores))
            else:
                identical += report == good_report
                assert (report == good_report) == (b == 5)
                # Isolate each trace. A mismatch in the first stream must
                # not mask an unchecked second stream.
                bad = [(rows, good_scores), (good_rows, scores)]
            for target, draft in bad:
                try:
                    validate(target, draft)
                except AssertionError:
                    faults += 1
                else:
                    raise AssertionError(('accepted wrong switched trace', a, b, seed))
    assert (total, identical, target_rows, draft_rows, faults) == (12, 3, 615, 450, 1137)
    print('PASS switched retries', total, 'identical stale reports', identical,
          'target rows', target_rows, 'draft rows', draft_rows, 'faults', faults)


def eos_pairs(exe):
    """Synthetic prefix with the EVD-087 tail. EOS is an output, never a cache row."""
    ids = list(range(1000, 1369)) + [4360, 1063, 2]
    cases = faults = 0
    for rejected in ([1732], [1732, 2], [1732, 1001]):
        # The second proposal after the mismatch at 368 must be discarded
        # even if it ends the draft. At 369 the one-step bonus EOS
        # never enters the trial, unlike the two-step accepted EOS.
        depth = len(rejected)
        drafts = {368: rejected, 369: [1063, 2][:depth]}

        def reference(anchor):
            start = anchor + 1
            rows = ids[:-1].copy()
            if anchor == 368 or depth == 2:
                rows[start:start] = drafts[anchor]
            keep = depth if anchor == 369 else 0
            return anchor, keep, start, encode(rows), encode(drafts[anchor])

        for a, b in [(368, 369), (369, 368)]:
            result, target, draft = switch_trial(exe, ids, a, b, drafts[a], drafts[b])
            left, right = reference(a), reference(b)

            def check(t, d, *, count=373, run=result):
                check_switched(run, ids, io.BytesIO(t), io.BytesIO(d), left, right,
                               count=count, depth=depth)

            check(target, draft)
            cases += 1
            # The last physical write in either request must be nonterminal.
            if depth == 1:
                exact, t, d = switch_trial(exe, ids, a, b, drafts[a], drafts[b], exact=True)
                check(t, d, count=372, run=exact)
                # C++ checks the raw round separately. The final prediction,
                # physical writes, proposals and fixed-clock report coincide.
                assert (t, d, exact.stderr) == (target, draft, result.stderr)
                cases += 1
                boundary = (373 if a == 368 else 372) * 4
                assert len(target) == boundary + (373 if b == 369 else 376) * 4
                assert len(draft) == 6 * 4
            else:
                boundary = (377 if a == 368 else 378) * 4
                assert len(target) == boundary + 381 * 4 and len(draft) == 18 * 4
            for count in ([371] if depth == 1 else [371, 372]):
                try:
                    check(target, draft, count=count)
                except AssertionError:
                    faults += 1
                else:
                    raise AssertionError(('accepted impossible limit', a, b, depth, count))
            eos = struct.pack('<I', 2)
            # Reusing the cancelled draft still yields the right answer.
            # At 368 even acceptance and timing are identical on the host.
            stale, wrong_target, wrong_draft = switch_trial(exe, ids, a, b, drafts[a], drafts[a])
            if b == 368:
                def report(run):
                    return [s for s in run.stderr.splitlines() if s.startswith('policy=')]
                assert report(stale) == report(result)
            for t, d in [(target[:boundary-4] + eos + target[boundary:], draft),
                         (target[:-4] + eos, draft), (target + eos, draft),
                         (wrong_target, draft), (target, wrong_draft), (target, draft[:-4])]:
                try:
                    check(t, d)
                except AssertionError:
                    faults += 1
                else:
                    raise AssertionError(('accepted wrong EOS trace', a, b, rejected))
    assert (cases, faults) == (8, 46)
    print('PASS EOS reset pairs', cases, 'faults', faults)


def early_eos_pairs(exe):
    """Request three steps but stop each live proposal at its own EOS."""
    ids = list(range(1000, 1369)) + [4360, 1063, 2]
    cases = faults = 0
    crossed = shortened = misplaced = endings = 0
    # At 368 EOS may be rejected immediately, after one hit (correct
    # to 1063), or accepted after two hits. Never consume the final EOS.
    for tokens, keep in [([1732, 2], 0), ([1732, 1001, 2], 0), ([1732, 1001, 1002], 0),
                         ([2], 0), ([4360, 2], 1), ([4360, 1063, 1001], 2),
                         ([4360, 1063, 2], 3)]:
        windows = {368: tokens, 369: [1063, 2]}

        def reference(anchor):
            start = anchor + 1
            proposed = windows[anchor]
            rows = ids[:start] + proposed + ids[start:-1]
            return anchor, 2 if anchor == 369 else keep, start, encode(rows), encode(proposed)

        for a, b in [(368, 369), (369, 368)]:
            # Padding after EOS must never be proposed.
            left, right = windows[a], windows[b]
            result, target, draft = switch_trial(exe, ids, a, b, (left + [777, 778])[:3],
                                                 (right + [777, 778])[:3], count=374)

            def check(count=374, proposals=(left, right), rows=target, scores=draft, run=result,
                      depth=3):
                check_switched(run, ids, io.BytesIO(rows), io.BytesIO(scores),
                               reference(a), reference(b), count=count, proposals=proposals, depth=depth)

            check()
            cases += 1
            # Leave both depth records intact and in sequence. Of the ten
            # ways to interleave them with two stops and one completion,
            # only the original placement respects the reset boundary.
            lines = result.stderr.splitlines(keepends=True)
            slots = [i for i, line in enumerate(lines)
                     if line.startswith(('discarded=', 'draft_requests=', 'policy='))]
            events = [lines[i] for i in slots]
            for i in slots:
                for end in ('\r', '\r\n', ''):
                    broken = lines.copy()
                    broken[i] = lines[i][:-1] + end
                    run = subprocess.CompletedProcess(result.args, 0, result.stdout, ''.join(broken))
                    try:
                        check(run=run)
                    except AssertionError:
                        endings += 1
                    else:
                        raise AssertionError(('accepted invalid record ending', a, b, i, end))
            for positions in combinations(range(5), 2):
                if positions == (1, 4):
                    continue
                depths = iter((events[1], events[4]))
                reports = iter((events[0], events[2], events[3]))
                for j, i in enumerate(slots):
                    lines[i] = next(depths if j in positions else reports)
                try:
                    check(run=subprocess.CompletedProcess(result.args, 0, result.stdout, ''.join(lines)))
                except AssertionError as error:
                    assert error.args[0][0] == 'request order', error
                    misplaced += 1
                else:
                    raise AssertionError(('misplaced draft requests', a, b, positions))
            if len(tokens) == 2:
                # Both sources stop at step two. Only the received limits
                # can distinguish valid depth two from a clipped retry.
                shallow, t, d = switch_trial(exe, ids, a, b, left, right, count=374)
                assert (t, d, shallow.stdout) == (target, draft, result.stdout)
                check(run=shallow, depth=2)

                def reject(run, depth):
                    try:
                        check(run=run, depth=depth)
                    except AssertionError as error:
                        assert error.args[0][0] == 'draft requests', error
                    else:
                        raise AssertionError(('accepted wrong request depth', a, b, depth))

                reject(shallow, 3)
                reject(result, 2)
                crossed += 2
                for line in result.stderr.splitlines():
                    if not line.startswith('draft_requests='):
                        continue
                    prefix, limits = line.split(' limits=')
                    for i in range(0, len(limits), 2):
                        clipped = prefix + ' limits=' + limits[:i] + '2' + limits[i+1:]
                        log = result.stderr.replace(line, clipped, 1)
                        reject(subprocess.CompletedProcess(result.args, 0, result.stdout, log), 3)
                        shortened += 1
            # A shortened request still needs the original reservation.
            # Missing EOS in a short window or extra steps after it must
            # fail even on a rejected path with the same acceptance count.
            bad_end = tokens[:-1] + [1001] if len(tokens) < 3 else [tokens[0], 2, 1001]
            invalid = {**windows, 368: bad_end}
            wrong_keep = {**windows, 369: [1001, 2]}
            report = subprocess.CompletedProcess(result.args, 0, result.stdout,
                                                 result.stderr.replace('batch_rows=', 'batch_rows=1'))
            for bad in [dict(count=373), dict(proposals=None),
                        dict(proposals=(invalid[a], invalid[b])),
                        dict(proposals=(wrong_keep[a], wrong_keep[b])),
                        dict(rows=target[:-4]), dict(scores=draft + struct.pack('<I', 777)),
                        dict(run=report)]:
                try:
                    check(**bad)
                except AssertionError:
                    faults += 1
                else:
                    raise AssertionError(('accepted wrong early EOS trace', a, b, list(bad)))
    assert (cases, faults) == (14, 98)
    print('PASS early EOS reset pairs', cases, 'faults', faults)
    assert (crossed, shortened) == (8, 38)
    print('PASS requested depths', 'crossed', crossed, 'shortened', shortened)
    assert misplaced == 126
    print('PASS misplaced draft reports', misplaced)
    assert endings == 210
    print('PASS switched report endings', endings)


def length_pairs(exe):
    """Same proposals, but the last ordinary prediction becomes an input only at 372."""
    ids = list(range(1000, 1368)) + [1724, 4360, 1063]
    drafts = {367: [1724], 368: [1732]}

    def reference(anchor):
        start = anchor + 1
        rows = ids[:start] + drafts[anchor] + [4360]
        return anchor, int(anchor == 367), start, encode(rows), encode(drafts[anchor])

    faults = 0
    for a, b in [(367, 368), (368, 367)]:
        short, target, draft = switch_trial(exe, ids, a, b, drafts[a], drafts[b], exact=True)
        long, extra, same = switch_trial(exe, ids + [2], a, b, drafts[a], drafts[b], exact=True)
        assert extra == target + struct.pack('<I', 1063) and same == draft
        assert (len(target), len(draft)) == (747 * 4, 7 * 4)
        left, right = reference(a), reference(b)

        def check(run, rows, count):
            check_switched(run, ids, io.BytesIO(rows), io.BytesIO(draft), left, right,
                           count=count, depth=1)

        check(short, target, 371)
        for bad in [(long, target, 371), (short, extra, 371), (short, target, 372)]:
            try:
                check(*bad)
            except AssertionError:
                faults += 1
            else:
                raise AssertionError(('accepted wrong length boundary', a, b))
    assert faults == 6
    print('PASS length reset pairs 2 faults', faults)


def require_assertions():
    # mtp_live and mtp_recursive import the checker instead of running it.
    for flag in ('-O', '-OO'):
        proc = subprocess.run([sys.executable, '-B', flag, '-c', 'import recursive_paths'],
                              cwd=os.path.dirname(os.path.abspath(__file__)),
                              capture_output=True, text=True, check=False)
        assert proc.returncode != 0 and 'RuntimeError: assertions are required' in proc.stderr


def image_pairs(exe):
    """EVD-097 has identical winners for both images. Tag nonwinning bytes."""
    ids = GREEDY[:5]
    # Physical positions after the 19-row prompt, before the final retry.
    # At the limit, (0,3) and (1,2) must not append a bonus row.
    positions = {(0, 3): [19, 20, 21, 22, 20, 20, 21, 20, 21, 22],
                 (0, 2): [19, 20, 21, 20, 20, 21, 20, 21, 22],
                 (1, 2): [19, 20, 21, 22, 21, 21, 22]}
    faults = cases = targets = drafts = 0
    single = {'target': 0, 'draft': 0}
    for a, b, depth in IMAGE_RESETS:
        cancel = a != b
        panel = [len(ids), a, depth, 1, *ids, *WINDOWS[a][:depth]]
        if cancel:
            panel.extend([b, *WINDOWS[b][:depth]])
        mode = '--switch-pairs' if cancel else '--interrupted-pairs'
        result = capture_policy([exe, mode], dict(os.environ, KESTREL_INTERRUPT_TRIALS='indexed'),
                                ' '.join(map(str, panel)) + '\n')
        log = result.stderr.splitlines()

        def fixture(tag, offset, retry):
            rows = [struct.pack('<II', i, tag if i >= 14 else 0) for i in range(23)]
            scores = [struct.pack('<II', token, tag) for token in WINDOWS[offset][:depth]]
            indices = list(range(19)) + positions[offset, depth]
            if retry:
                indices.extend(range(20 + offset, 23))
            attempts = (3 if offset else 4) + retry
            if cancel:
                # The cross-seed host fixture also records the physical IDs.
                for label, expected in [('writes', [ids[i-19] for i in indices[19:]]),
                                        ('drafts', list(WINDOWS[offset][:depth]) * attempts)]:
                    lines = [line.split()[1:] for line in log if line.startswith(label+' ')]
                    assert len(lines) == 2 and list(map(int, lines[int(retry)])) == expected
            ref = offset, depth, 20 + offset, rows, scores
            return ref, b''.join(rows[i] for i in indices), b''.join(scores) * attempts

        for old, new in [(1, 2), (2, 1)]:
            left, t0, d0 = fixture(old, a, not cancel)
            right, t1, d1 = fixture(new, b, True)
            _, stale_t, stale_d = fixture(old, b, True)

            def check(t, d):
                check_switched(result, ids, io.BytesIO(t0+t), io.BytesIO(d0+d), left, right,
                               count=len(ids), depth=depth, cancel=cancel)

            check(t1, d1)
            cases += 1
            targets += (len(t0) + len(t1)) // 8
            drafts += (len(d0) + len(d1)) // 8
            for t, d, first in [(stale_t, d1, ('target', 1, 0, 14)),
                                (t1, stale_d, ('draft', 1, 0, 0))]:
                try:
                    check(t, d)
                except AssertionError as error:
                    unit = 'word' if first[0] == 'target' else 'token'
                    assert error.args == ((*first, 8, unit, 1, struct.pack('<I', old).hex(),
                                           struct.pack('<I', new).hex()),), error
                    faults += 1
                else:
                    raise AssertionError(('accepted old image', a, b, depth, first))
            # A single late stale row must not be hidden by earlier correct
            # rows or an identical winner. Keep the row index and ID intact.
            for kind, clean, stale in [('target', t1, stale_t), ('draft', d1, stale_d)]:
                for pos in range(0, len(clean), 8):
                    if clean[pos:pos+8] == stale[pos:pos+8]:
                        continue
                    bad = clean[:pos] + stale[pos:pos+8] + clean[pos+8:]
                    try:
                        if kind == 'target':
                            check(bad, d1)
                        else:
                            check(t1, bad)
                    except AssertionError as error:
                        detail, = error.args
                        assert detail[:2] == (kind, 1), error
                        if kind == 'draft':
                            assert detail[2:4] == divmod(pos // 8, depth), error
                        unit = 'word' if kind == 'target' else 'token'
                        assert detail[4:] == (8, unit, 1, stale[pos+4:pos+8].hex(),
                                              clean[pos+4:pos+8].hex()), error
                        single[kind] += 1
                    else:
                        raise AssertionError(('accepted old row', a, b, depth, kind, pos // 8))
    assert (cases, targets, drafts, faults) == (10, 590, 196, 20)
    assert single == {'target': 160, 'draft': 102}
    print('PASS image reset pairs', cases, 'target rows', targets, 'draft rows', drafts,
          'stale traces located', faults, 'single stale rows', single)


def offline(exe):
    inputs = [GREEDY, *WINDOWS, [100] * 4, [94] * 4]
    panel = ''.join(' '.join(map(str, row)) + '\n' for row in inputs)
    result = subprocess.run([exe, '--recursive-cpu'], input=panel.encode(), check=True,
                            capture_output=True, env=dict(os.environ, KESTREL_CPU_TRACE='1'))
    output, log = result.stdout, result.stderr
    rows = check_delivery('cpu', True, result.returncode, output, log)
    assert len(rows) == 2 and all('cpu_rounds' in row for row in rows)
    saved = json.loads(json.dumps(pair_timings('cpu', rows)))
    fields = ('draft_ns', 'verify_ns', 'decision_ns', 'decode_ns')
    for i, row in enumerate(rows):
        assert tuple(saved[key][i] for key in fields) == decode_costs(row)
    assert check_delivery('answer', False, 0, output, b'') == []

    def reject(data=output, reports=log, rc=0):
        try:
            check_delivery('cpu', True, rc, data, reports)
        except AssertionError as error:
            details, = error.args
            assert details['rc'] == rc and details['stderr'] == reports
            return details
        raise AssertionError(('accepted invalid delivery', data, reports, rc))

    # Count delimiters independently of the receiver, including the split
    # between the last digit and newline on each side of the reset.
    lines = ids = 0
    for offset, byte in enumerate(output):
        details = reject(output[:offset])
        assert details['matched_bytes'] == offset
        assert (details['complete_lines'], details['pending_ids']) == (lines, ids)
        if byte == ord(' '):
            ids += 1
        elif byte == ord('\n'):
            lines += 1
            ids = 0
    assert lines == 2
    reject(output + b'0')
    reject(output.replace(b'1073', b'1074', 1))
    reject(rc=1)
    reject(rc=-13, reports=b'')
    reject(rc=1, reports=b'\xff')
    reject(reports=log + b'\xff')

    first, second = [line for line in log.splitlines(keepends=True) if line.startswith(b'policy=')]
    # The numeric values still agree with both answers after int(). Check
    # every native scalar and each position of the compound fields.
    for request, line in enumerate((first, second)):
        for field in line.split():
            key, raw = field.split(b'=', 1)
            if key == b'policy':
                continue
            parts = raw.split(b',')[0].split(b':')
            for i, value in enumerate(parts):
                offset = sum(len(part) + 1 for part in parts[:i])
                for changed in (b'+' + value, b'0_' + value, '０'.encode() + value):
                    bad = line.replace(field, key + b'=' + raw[:offset] + changed + raw[offset+len(value):])
                    reports = first + bad if request else bad + second
                    assert reject(reports=reports)['reports_read'] == request
    for marker in (b'discarded=1 interrupted=2 request=0\n', b'draft_requests=0 limits=2,\n'):
        assert reject(reports=first + marker + second)['reports_read'] == 1
    for extra in (b'request=0', b'interrupted=1', b'draft_requests=0', b'rollback_ns=1'):
        assert reject(reports=first + second[:-1] + b' ' + extra + b'\n')['reports_read'] == 1
    plain = [b' '.join(f for f in line.split() if not f.startswith(b'cpu_rounds=')) + b'\n'
             for line in (first, second)]
    assert len(check_delivery('cpu', True, 0, output, b''.join(plain))) == 2
    for mixed in (plain[0] + second, first + plain[1]):
        assert reject(reports=mixed)['reports_read'] == 1
    for end in (b'\r', b'\r\n'):
        assert reject(reports=first[:-1] + end + second)['reports_read'] == 0
        assert reject(reports=first + second[:-1] + end)['reports_read'] == 1
    for offset in range(len(second)):
        assert reject(reports=first + second[:offset])['reports_read'] == 1
    for bad in (first.replace(b' calls=', b' calls=999 calls='),
                first.replace(b' depths=0,', b' depths=0,,'),
                first.removesuffix(b',\n') + b'\n'):
        assert reject(reports=bad + second)['reports_read'] == 0
    print('PASS delivery cuts', len(output), 'report cuts', len(second))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions are required')
    require_assertions()
    single_samples()
    timing()
    trial_traces()
    paired_panel()
    group_delivery()
    capture_endings()
    reset_pairs(sys.argv[1])
    eos_costs(sys.argv[1])
    interrupted_pairs(sys.argv[1])
    switched_pairs(sys.argv[1])
    eos_pairs(sys.argv[1])
    early_eos_pairs(sys.argv[1])
    length_pairs(sys.argv[1])
    image_pairs(sys.argv[1])
    offline(sys.argv[1])
