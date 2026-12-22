"""Replay CPU depth decisions on short and recorded panels without weights."""
import hashlib
import os
import subprocess
import sys


def read_rounds(row):
    assert row['policy'] == 'cpu' and 'cpu_rounds' in row

    def entries(field):
        return row[field].removesuffix(',').split(',') if row[field] else []

    rounds = [tuple(map(int, item.split(':'))) for item in entries('cpu_rounds')]
    depths = list(map(int, entries('depths')))
    assert len(rounds) == len(depths) == int(row['calls'])
    assert all(len(r) == 6 for r in rounds)
    assert sum(depths) == int(row['proposed'])
    assert sum(r[3] for r in rounds) == int(row['accepted'])
    assert sum(r[5] for r in rounds) <= int(row['decode_ns'])
    # A reset must start cold, even when the previous answer ended in cooldown.
    depth, cooldown = 1, 0
    plain = draft = hit = 0.
    for i, (limit, requested, proposed, accepted, committed, ns) in enumerate(rounds):
        expected = min(depth, limit) if plain and not cooldown else 0
        assert requested == expected, (i, requested, expected, plain, draft, hit, cooldown)
        assert depths[i] == proposed and 0 <= accepted <= proposed <= requested
        assert committed > 0 and ns > 0
        cost = ns / committed
        if not proposed:
            plain = (3 * plain + cost) / 4 if plain else cost
            cooldown = max(0, cooldown - 1)
            continue
        rate = accepted / proposed
        hit = (hit + rate) / 2 if draft else rate
        draft = (draft + cost) / 2 if draft else cost
        if not accepted or hit < .5 or draft >= plain:
            depth, draft, cooldown = 1, 0., 4
        elif accepted < proposed or hit < .8:
            depth = max(1, proposed - 1)
        else:
            depth = proposed + int(draft < .95 * plain)
    return rounds


def replay(row):
    rounds = read_rounds(row)
    remaining = 11
    ends = []
    for i, (limit, _, _, accepted, committed, _) in enumerate(rounds):
        assert remaining > 0 and limit == (min(3, remaining) if i else 0)
        assert committed == min(accepted + 1, remaining)
        remaining -= committed
        ends.append(11 - remaining)
    assert remaining == 0
    if 'commits' in row:
        ends[-1] += 1
        assert ends == [int(pair.split(':')[0]) for pair in row['commits'].removesuffix(',').split(',')]
    return rounds


def check_recorded(row, draft, ids, budget, trial_ns, stream, *, cap=None, reject_first=False):
    """Reconstruct every trial, discarded suffix, rewind and continuation."""
    assert int(row['budget']) == budget and int(row['trial_ns']) == trial_ns
    assert ('commits' in row) == stream and int(row['decision_ns']) == 0
    if cap is None:
        rounds = read_rounds(row)
    else:
        assert row['policy'] == ('fixed' if cap else 'off') and 'cpu_rounds' not in row
        rounds = []
    phases = dict(plain=0, snapshot=0, stage=0, rollback=0, replay=0, correction=0, bonus=0)
    pos = restores = elapsed = 0
    ends = []
    physical = iter(row['physical'].split(','))

    def expect(offset, action):
        actual = next(physical, None)
        assert actual == f'{offset}:{action}', (budget, trial_ns, stream, offset, action, actual)

    index = 0
    while pos < min(budget, len(ids)) - 1:
        remaining = budget - 1 - pos
        available = min(remaining, len(ids) - pos) if pos else 0
        requested = min(3 if cap is None else cap, available)
        if cap is None:
            limit, chosen, actual, accepted, committed, ns = rounds[index]
            assert limit == requested
            requested = chosen
        # A draft EOS ends this proposal, even when the target rejects
        # it. A later round may request a new window on the same answer.
        proposed = requested
        for offset in range(requested):
            if draft[pos - 1 + offset] == 2:
                proposed = offset + 1
                break
        if cap is None:
            assert actual == proposed
        keep = 0
        while keep < proposed and draft[pos - 1 + keep] == ids[pos + keep]:
            keep += 1
        end = min(pos + keep + 1, budget - 1, len(ids))
        # The terminal ID can be returned in this round, but cannot be
        # left in cache. An accepted EOS forces the entire trial to rewind.
        written = min(end, len(ids) - 1) - pos
        staged = 0 if reject_first and keep == 0 else proposed
        rewind = keep < staged or pos + keep == len(ids)
        restores += rewind
        if proposed:
            phases['snapshot'] += 1
            phases['stage'] += staged
            phases['rollback'] += rewind
            phases['replay'] += min(keep, written) if rewind else 0
            if written > keep:
                phases['correction' if keep < proposed else 'bonus'] += 1
            expect(pos, 'save')
            for i in range(staged):
                expect(pos + i, draft[pos - 1 + i])
            if rewind:
                expect(pos, 'restore')
        else:
            phases['plain'] += 1
        # A retained trial already wrote its accepted prefix. A discarded
        # trial must start again at the snapshot, even for an accepted EOS.
        for i in range(pos if rewind else pos + staged, pos + written):
            expect(i, ids[i])
        writes = written + (staged if rewind else 0)
        cost = (trial_ns if proposed else 100) * writes
        if cap is None:
            assert (accepted, committed, ns) == (keep, end - pos, cost)
        else:
            rounds.append((requested, requested, proposed, keep, end - pos, cost))
        index += 1
        elapsed += cost
        pos = end
        if stream:
            elapsed += 1_000_000
            ends.append((pos, elapsed))
    size = min(budget, len(ids))
    assert index == len(rounds) == int(row['calls'])
    if 'reject_first' in row:
        assert row['reject_first'] == str(int(reject_first))
        assert row['depths'] == ''.join(f'{r[2]},' for r in rounds)
        assert row['keeps'] == ''.join(f'{r[3]},' for r in rounds)
        assert sum(r[2] for r in rounds) == int(row['proposed'])
        assert sum(r[3] for r in rounds) == int(row['accepted'])
        for name, count in phases.items():
            assert row[name + '_count'] == str(count), (name, row[name + '_count'], count)
    assert pos == size - 1 or pos == size == len(ids) < budget
    expect(size - 1, ids[size - 1])  # Separate ordinary step after generation.
    assert list(physical) == ['']
    assert restores == int(row['restores'])
    assert int(row['decode_ns']) == elapsed - (1_000_000 if stream and rounds else 0)
    if stream:
        # With budget one there is no controller call, just the final flush.
        if rounds:
            ends[-1] = (size, elapsed)
        else:
            ends.append((size, 1_000_000))
        assert row['commits'] == ''.join(f'{n}:{stamp},' for n, stamp in ends)
    return rounds


def recorded(rows, draft, ids):
    assert ids[-1] == draft[-1] == 2 and 2 not in ids[:-1] + draft[:-1]
    rows = iter(rows)
    count = calls = restores = faults = order_faults = 0
    for budget in [*range(1, len(ids) + 2), 1024]:
        for trial in (50, 94, 95, 100):
            line, stream = next(rows), next(rows)
            expected = check_recorded(line, draft, ids, budget, trial, False)
            assert check_recorded(stream, draft, ids, budget, trial, True) == expected
            if budget > len(ids) and expected[-1][2:5] == (2, 2, 2):
                # Charging just the two staged rows omits the replay of the
                # penultimate ID. Depths, totals and output can still agree.
                assert expected[-1][-1] == 3 * trial
                prefix = line['cpu_rounds'].removesuffix(',').rsplit(':', 1)[0]
                cheap = dict(line, cpu_rounds=f'{prefix}:{2 * trial},',
                             decode_ns=str(int(line['decode_ns']) - trial))
                assert read_rounds(cheap)[-1][-1] == 2 * trial
                for bad in (cheap, dict(line, restores=str(int(line['restores']) - 1))):
                    try:
                        check_recorded(bad, draft, ids, budget, trial, False)
                    except AssertionError:
                        faults += 1
                    else:
                        raise AssertionError(('missed terminal rewind', budget, trial))
                # Preserve the IDs, write count and clock but resume before
                # restoring the snapshot. The last event is the continuation.
                events = line['physical'].removesuffix(',').split(',')
                assert events[-3].endswith(':restore')
                events[-3], events[-2] = events[-2], events[-3]
                bad = dict(line, physical=','.join(events) + ',')
                try:
                    check_recorded(bad, draft, ids, budget, trial, False)
                except AssertionError:
                    order_faults += 1
                else:
                    raise AssertionError(('missed out-of-order restore', budget, trial))
            count += 2
            calls += 2 * len(expected)
            restores += 2 * int(line['restores'])
    assert next(rows, None) is None
    assert faults >= 4 and order_faults >= 2
    print('PASS recorded CPU cases', count, 'rounds', calls, 'restores', restores,
          'terminal faults', faults, 'order faults', order_faults)


def paired(rows, draft, ids, controls, tail, premature=False):
    """Pair by budget and price, never by elapsed time or output IDs alone."""
    assert len(draft) + 1 == len(ids) and ids[-1] == 2
    if premature:
        assert tail and draft[-2:] == [2, 3] and 2 not in draft[:-2] + ids[:-1]
    else:
        assert 2 not in draft[:-1] + ids[:-1]
    rows = iter(rows)
    boundary = {}
    for adaptive in (False, True):
        pairs = changed = saved = rewinds = writes = 0
        accepted_eos = corrected_eos = 0
        for budget in [*range(len(ids) if tail else 1, len(ids) + 2), 1024]:
            for depth, trial in enumerate((50, 94, 95, 100)):
                paths = []
                for early in (False, True):
                    for stream in (False, True):
                        row = dict(f.split('=', 1) for f in next(rows).split())
                        assert row['reject_first'] == str(int(early))
                        cap = None if adaptive else depth
                        path = check_recorded(row, draft, ids, budget, trial, stream,
                                              cap=cap, reject_first=early)
                        if budget >= len(ids):
                            boundary[budget, trial, stream, cap, early] = row, path
                        if stream:
                            assert path == paths[-1]
                        paths.append(path)
                original, _, shortcut, _ = paths
                assert [r[:5] for r in original] == [r[:5] for r in shortcut]
                skipped = [r[2] for r in original if r[2] and not r[3]]
                # Only a round that explicitly returned EOS has committed
                # the full answer. An EOS returned by the final flush alone
                # is neither an accepted candidate nor a correction.
                if sum(r[4] for r in original) == len(ids):
                    _, _, proposed, keep, committed, _ = original[-1]
                    accepted_eos += 2 * (keep == committed)
                    corrected_eos += 2 * (keep < proposed)
                before, after = [sum(r[5] // (trial if r[2] else 100) for r in path)
                                 for path in (original, shortcut)]
                assert before - after == sum(skipped)
                pairs += 2
                changed += 2 * bool(skipped)
                saved += 2 * sum(skipped)
                rewinds += 2 * len(skipped)
                writes += 2 * before
        if controls is None:
            assert changed and saved and rewinds
        else:
            misses, terminal = controls[adaptive]
            assert rewinds == misses
            assert (accepted_eos, corrected_eos) == ((terminal, 0) if draft[-1] == 2
                                                     else (0, terminal))
        print('PASS paired', 'CPU' if adaptive else 'off/fixed', 'pairs', pairs,
              'changed', changed, 'writes', writes, '->', writes - saved,
              'skipped', saved, 'avoided rewinds', rewinds,
              'accepted EOS', accepted_eos, 'corrected EOS', corrected_eos)
    assert next(rows, None) is None
    return boundary


def run_paired(exe, draft, ids, controls=None, *, tail=False, premature=False):
    # Stream one trace at a time. The full panel includes discarded writes
    # and phase counts for both paths, with and without synchronous flushes.
    mode = '--replay-tail' if tail else '--replay-paired'
    with subprocess.Popen([exe, mode], stdin=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True,
                          env=dict(os.environ, KESTREL_CPU_TRACE='1')) as proc:
        print(len(ids), *draft, *ids, file=proc.stdin)
        proc.stdin.close()
        boundary = paired(proc.stderr, draft, ids, controls, tail, premature)
        assert proc.wait() == 0
    return boundary


def check_tail(exe, draft, ids, baseline):
    """Replace only the final proposal. Never change the target or its continuation."""
    altered = draft[:-1] + [3]
    corrected = run_paired(exe, altered, ids, tail=True)
    assert baseline.keys() == corrected.keys() and len(corrected) == 96
    changes = repeated = discarded = rejected = 0
    for key, (row, path) in corrected.items():
        budget, trial, stream, cap, early = key
        old, original = baseline[key]
        assert original[:-1] == path[:-1]
        assert old.get('commits') == row.get('commits')
        for field in ('depths', 'decode_ns', 'restores', 'calls', 'proposed'):
            assert old[field] == row[field]
        assert all(old[k] == row[k] for k in old if k.endswith('_count'))
        before, after = (r['physical'].rstrip(',').split(',') for r in (old, row))
        assert len(before) == len(after) and before[-1] == after[-1] == '371:2'
        diff = [(a, b) for a, b in zip(before, after) if a != b]
        if not diff:
            assert original == path
            continue
        assert budget > len(ids)
        # Fixed depth three can visit the same row in a discarded suffix
        # and again in the last trial. The continuation is unchanged.
        twice = cap == 3 and not early
        assert diff == [('371:2', '371:3')] * (2 if twice else 1)
        repeated += twice
        faults = [old]
        if original == path:
            assert cap is None and trial == 50 and not early
            discarded += 1
        else:
            changes += 1
            assert original[-1][2:5] == (2, 2, 2) and path[-1][2:5] == (2, 1, 2)
            assert original[-1][-1] == path[-1][-1] == 3 * trial
            assert after[-3] == '370:restore'
            after[-3], after[-2] = after[-2], after[-3]
            faults.extend([dict(row, physical=','.join(after) + ','),
                           dict(row, physical=old['physical']),
                           dict(row, physical=row['physical'] + '371:2,'),
                           dict(row, correction_count=str(int(row['correction_count']) + 1)),
                           dict(row, accepted=old['accepted'], keeps=old['keeps'])])
        for bad in faults:
            try:
                check_recorded(bad, altered, ids, budget, trial, stream, cap=cap, reject_first=early)
            except AssertionError:
                rejected += 1
            else:
                raise AssertionError(('missed EOS trace mismatch', key))
    assert (changes, repeated, discarded, rejected) == (24, 4, 4, 148)
    print('PASS tail pairs', len(corrected), 'corrected', changes, 'repeated', repeated,
          'discarded only', discarded, 'faults', rejected)


def check_premature(exe, draft, ids, baseline):
    """The same target can correct a premature EOS or accept the normal tail."""
    assert ids[-2:] == [1063, 2] and draft[-2:] == ids[-2:]
    early = draft[:-2] + [2, 3]
    clipped = run_paired(exe, early, ids, tail=True, premature=True)
    # An ordinary wrong ID has the same mismatch position, but allows
    # the verifier to evaluate the suffix. Relabel just its trial writes
    # to construct an internally consistent, untrimmed EOS report.
    full = run_paired(exe, draft[:-2] + [4, 3], ids, tail=True)
    assert clipped.keys() == full.keys() == baseline.keys() and len(clipped) == 96

    def ends(trace):
        return [v.split(':')[0] for v in trace['commits'].rstrip(',').split(',')]

    untrimmed = stale = 0
    for key, (row, path) in clipped.items():
        budget, trial, stream, cap, skip = key
        old, original = baseline[key]
        other, _ = full[key]
        if stream:
            assert ends(row) == ends(old)
        assert row['physical'].endswith('371:2,') and '371:3,' not in row['physical']
        faults = []
        if any(r[1] > r[2] for r in path):
            faults.append(dict(other, physical=other['physical'].replace('370:4,', '370:2,')))
            untrimmed += 1
        if path != original or row['physical'] != old['physical']:
            faults.append(old)
            stale += 1
        for bad in faults:
            try:
                check_recorded(bad, early, ids, budget, trial, stream, cap=cap, reject_first=skip)
            except AssertionError:
                continue
            raise AssertionError(('missed premature EOS report', key))
    assert (untrimmed, stale) == (32, 58)
    print('PASS premature EOS traces', len(clipped), 'untrimmed', untrimmed, 'stale', stale)

    # Force a partial hit at the same snapshot instead of a first miss.
    # Even fast rejection must now replay 4360 before correcting to 1063.
    split = early[:-3] + [ids[-3], 2, 3]
    partial = run_paired(exe, split, ids, tail=True, premature=True)
    assert partial.keys() == clipped.keys()
    rejects = 0
    for key, (row, path) in partial.items():
        budget, trial, stream, cap, skip = key
        if cap != 3 and not (cap is None and trial == 50):
            continue
        assert path[-1][2:] == (2, 1, 2, 4 * trial)
        suffix = '369:save,369:4360,370:2,369:restore,369:4360,370:1063,371:2,'
        assert row['physical'].endswith(suffix)
        # Reordering restore and replay keeps every phase count intact.
        wrong = suffix.replace('369:restore,369:4360,', '369:4360,369:restore,')
        bad = dict(row, physical=row['physical'].removesuffix(suffix) + wrong)
        try:
            check_recorded(bad, split, ids, budget, trial, stream, cap=cap, reject_first=skip)
        except AssertionError:
            rejects += 1
        else:
            raise AssertionError(('missed partial EOS replay before rewind', key))
    assert rejects == 24
    print('PASS partial EOS traces', len(partial), 'reordered', rejects)


def offline(exe):
    # Use the same C++ replay loop with a deterministic clock. No sleep or
    # host latency enters the expected observations.
    def run(trace):
        env = os.environ.copy()
        env.pop('KESTREL_CPU_TRACE', None)
        if trace:
            env['KESTREL_CPU_TRACE'] = '1'
        result = subprocess.run([exe], env=env, capture_output=True, text=True, check=True)
        assert ('cpu_rounds=' in result.stderr) == trace
        return result

    normal, traced = run(False), run(True)
    assert normal.stdout == traced.stdout
    rows = [dict(f.split('=', 1) for f in line.split()) for line in traced.stderr.splitlines()
            if line.startswith('policy=cpu ')]
    assert len(rows) == 8
    paths = [replay(r) for r in rows]
    assert paths[:4] == paths[4:] and paths[0] == paths[3]
    assert [path[2][1] for path in paths[:4]] == [0, 1, 2, 0]
    assert [r['proposed'] for r in rows[:4]] == ['2', '4', '6', '2']
    assert all(('commits' in r) == (i >= 4) for i, r in enumerate(rows))
    for i, row in enumerate(rows):
        # A different seed cost alone invalidates the next depth after
        # the first accepted proposal. The output IDs have not changed.
        fields = row['cpu_rounds'].split(',')
        fields[0] = '0:0:0:0:1:' + ('101' if paths[i][0][-1] == 100 else '100')
        for bad in (dict(row, cpu_rounds=','.join(fields)), dict(row, calls='0'),
                    dict(row, cpu_rounds=row['cpu_rounds'].split(',', 1)[1]),
                    dict(row, accepted='0'), dict(row, decode_ns='1'),
                    dict(row, commits='12:1,')):
            try:
                replay(bad)
            except AssertionError:
                continue
            raise AssertionError(('undetected CPU trace change', i, bad))
    print('PASS CPU replay line+stream=8 cost/shape/count/commit faults=48')
    rows = [dict(f.split('=', 1) for f in line.split()) for line in traced.stderr.splitlines()
            if line.startswith('budget=')]
    recorded(rows, [1073, 1001, 35, 2], [34, 1073, 1000, 35, 2])
    # The five-ID panel never misses at the first proposal. Force a miss
    # before four ordinary cooldown steps and a fresh probe on the longer one.
    for last in (2, 1002):
        run_paired(exe, [1073, 1001, 35, last], [34, 1073, 1000, 35, 2],
                   ((0, 8), (0, 8)))
        run_paired(exe, [1074, 1001, 35, 42, 43, 44, 45, 46, last],
                   [34, 1073, 1000, 35, 42, 43, 44, 45, 46, 2], ((114, 4), (80, 8)))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions are required')
    if sys.argv[2:] == ['--recorded']:
        panel = sys.stdin.buffer.read()
        assert hashlib.sha256(panel).hexdigest() == (
            'f5e64124617cecc610667e8a6e3d03421892aecba7a4642cce2ca71e364520fc')
        values = list(map(int, panel.split()))
        run = subprocess.run([sys.argv[1], '--replay-cpu'], input=panel, stderr=subprocess.PIPE,
                             env=dict(os.environ, KESTREL_CPU_TRACE='1'))
        if run.returncode:
            sys.stderr.buffer.write(run.stderr[-1024:])
            run.check_returncode()
        recorded((dict(f.split('=', 1) for f in line.split())
                  for line in run.stderr.decode().splitlines()), values[:371], values[371:])
        boundary = run_paired(sys.argv[1], values[:371], values[371:])
        check_tail(sys.argv[1], values[:371], values[371:], boundary)
        check_premature(sys.argv[1], values[:371], values[371:], boundary)
    else:
        assert len(sys.argv) == 2
        offline(sys.argv[1])
