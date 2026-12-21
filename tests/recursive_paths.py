"""Check Nano's 12-ID stream against the ten recorded recursive windows."""
import os
import subprocess
import sys


# EVD-087 target. EVD-109 (3748faf2) recursive top-1, in seed order 18..27.
# Each window starts from the committed target, never a previous draft suffix.
GREEDY = [34, 1073, 2731, 14852, 1376, 3236, 6040, 3515, 1418, 1097, 1419, 4784]
WINDOWS = [
    (1073, 2731, 14852), (2731, 14852, 1376), (14852, 1376, 3236),
    (1376, 3236, 1046), (3236, 1046, 32909), (1418, 1097, 1419),
    (1063, 7464, 9513), (1418, 1419, 4784), (1097, 1419, 4784),
    (1419, 4784, 32909),
]
LIMIT = len(GREEDY) - 1


def step(pos, depth):
    assert 0 <= pos < LIMIT and 0 <= depth <= (min(3, LIMIT - pos) if pos else 0)
    keep = 0
    while keep < depth and WINDOWS[pos - 1][keep] == GREEDY[pos + keep]:
        keep += 1
    return keep, min(LIMIT, pos + keep + 1)


def check_path(row, depths, rounds=None):
    """Validate the observed path even when it differs from the timing panel."""
    assert len(depths) == int(row['calls'])
    if rounds is not None:
        assert len(rounds) == len(depths)
    pos = hits = discarded = restores = 0
    ends = []
    for i, depth in enumerate(depths):
        keep, end = step(pos, depth)
        if rounds is not None:
            # No EOS or empty live proposal occurs in these windows.
            assert rounds[i][1:5] == (depth, depth, keep, end - pos), (i, pos, rounds[i], keep)
        if keep < depth:
            discarded += depth
            restores += 1
        hits += keep
        pos = end
        ends.append(pos)
    assert pos == LIMIT and hits == int(row['accepted']) and sum(depths) == int(row['proposed'])
    if row['policy'] != 'off':
        batches = [d for d in depths if d > 1]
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


def offline(exe):
    scripts = [[0, *tail] for tail in paths()]
    assert len(scripts) == 3760
    inputs = [' '.join(map(str, row)) for row in [GREEDY, *WINDOWS]]
    inputs.extend(''.join(map(str, script)) for script in scripts)
    result = subprocess.run([exe, '--recursive-paths'], input='\n'.join(inputs) + '\n',
                            capture_output=True, text=True, check=True,
                            env=dict(os.environ, KESTREL_CPU_TRACE='1'))
    assert result.stdout == (' '.join(map(str, GREEDY)) + '\n') * len(scripts)
    lines = result.stderr.splitlines()
    assert len(lines) == len(scripts) * 2
    writes = restores = faults = 0
    for i, depths in enumerate(scripts):
        row = dict(f.split('=', 1) for f in lines[2*i].split())
        assert row['policy'] == 'cpu' and 'commits' in row
        assert list(map(int, row['depths'].removesuffix(',').split(','))) == depths
        rounds = [tuple(map(int, r.split(':'))) for r in row['cpu_rounds'].removesuffix(',').split(',')]
        n, r = check_path(row, depths, rounds)
        assert lines[2*i+1] == f'writes={n} restores={r}'
        writes += n
        restores += r
        for field in ('batch_calls', 'batch_rows'):
            try:
                check_path(dict(row, **{field: str(int(row[field]) + 1)}), depths, rounds)
            except AssertionError:
                faults += 1
            else:
                raise AssertionError((i, field))
    print('PASS recursive paths', len(scripts), 'rounds', sum(map(len, scripts)),
          'writes', writes, 'restores', restores, 'batch faults', faults)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions are required')
    offline(sys.argv[1])
