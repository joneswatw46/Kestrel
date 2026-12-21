"""Check the SM120 receiver against two real host replay reports, without a GPU."""
import os
import subprocess
import sys

from commit_stream import check_delivery
from recursive_paths import GREEDY, WINDOWS


def offline(exe):
    inputs = [GREEDY, *WINDOWS, [100] * 4, [94] * 4]
    panel = ''.join(' '.join(map(str, row)) + '\n' for row in inputs)
    result = subprocess.run([exe, '--recursive-cpu'], input=panel.encode(), check=True,
                            capture_output=True, env=dict(os.environ, KESTREL_CPU_TRACE='1'))
    output, log = result.stdout, result.stderr
    rows = check_delivery('cpu', True, result.returncode, output, log)
    assert len(rows) == 2 and all('cpu_rounds' in row for row in rows)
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
    offline(sys.argv[1])
