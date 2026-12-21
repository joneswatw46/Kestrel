"""Check the SM120 receiver against two real host replay reports, without a GPU."""
import json
import os
import subprocess
import sys

from commit_stream import check_delivery, check_intervals, pair_timings
from recursive_paths import GREEDY, WINDOWS, decode_costs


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
                dict(off, decision_ns='101'), dict(off, policy='fixed'),
                dict(cpu, draft_ns='-1'), dict(cpu, verify_ns='41')):
        try:
            decode_costs(row)
        except (AssertionError, KeyError):
            continue
        raise AssertionError(('missed cost', row))


def offline(exe):
    inputs = [GREEDY, *WINDOWS, [100] * 4, [94] * 4]
    panel = ''.join(' '.join(map(str, row)) + '\n' for row in inputs)
    result = subprocess.run([exe, '--recursive-cpu'], input=panel.encode(), check=True,
                            capture_output=True, env=dict(os.environ, KESTREL_CPU_TRACE='1'))
    output, log = result.stdout, result.stderr
    rows = check_delivery('cpu', True, result.returncode, output, log)
    assert len(rows) == 2 and all('cpu_rounds' in row for row in rows)
    saved = json.loads(json.dumps(pair_timings('cpu', rows)))
    for i, row in enumerate(rows):
        fields = ('draft_ns', 'verify_ns', 'decision_ns', 'decode_ns')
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
    timing()
    offline(sys.argv[1])
