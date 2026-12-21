"""Replay CPU depth decisions for the 12-ID panel without a GPU or weights."""
import os
import subprocess
import sys


def replay(row):
    # The final prediction is printed but not consumed. Each request starts
    # cold, even if the other side of reset ended in cooldown.
    assert row['policy'] == 'cpu' and 'cpu_rounds' in row
    rounds = [tuple(map(int, item.split(':'))) for item in row['cpu_rounds'].removesuffix(',').split(',')]
    depths = list(map(int, row['depths'].removesuffix(',').split(',')))
    assert len(rounds) == len(depths) == int(row['calls'])
    remaining, depth, cooldown = 11, 1, 0
    plain = draft = hit = 0.
    ends = []
    for i, (limit, requested, proposed, accepted, committed, ns) in enumerate(rounds):
        assert remaining > 0 and limit == (min(3, remaining) if i else 0)
        expected = min(depth, limit) if plain and not cooldown else 0
        assert requested == expected, (i, requested, expected, plain, draft, hit, cooldown)
        assert depths[i] == proposed and 0 <= accepted <= proposed <= requested
        assert committed == min(accepted + 1, remaining) and ns > 0
        remaining -= committed
        ends.append(11 - remaining)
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
    assert remaining == 0 and sum(depths) == int(row['proposed'])
    assert sum(r[3] for r in rounds) == int(row['accepted'])
    assert sum(r[5] for r in rounds) <= int(row['decode_ns'])
    if 'commits' in row:
        ends[-1] += 1
        assert ends == [int(pair.split(':')[0]) for pair in row['commits'].removesuffix(',').split(',')]
    return rounds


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


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions are required')
    offline(sys.argv[1])
