"""Cancel a single SM120 request at a token boundary without exiting the process."""
import argparse
import os
from pathlib import Path
import select
import subprocess
import tempfile
import time

from text_logits import arguments, check_sequences
from text_recovery import drain, fixture


def exchange(child, requests, count):
    def receive(expected):
        assert select.select([child.stdout], [], [], 30)[0], 'missing response'
        got = child.stdout.readline(32)
        assert got == f'{expected}\n'.encode(), (expected, got)

    for ids, stop in requests:
        assert len(ids) == count and 0 < stop <= count
        for index in range(1, stop + 1):
            receive(ids[index - 1])
            if index == count:
                break
            command = b'cancel\n' if index == stop else b'next\n'
            start = time.perf_counter()
            child.stdin.write(command)
        if stop < count:
            receive('cancelled')
            print(f'CANCEL after={stop} ack_ms={1000*(time.perf_counter()-start):.3f}', flush=True)
        else:
            receive('done')
    child.stdin.close()
    assert child.wait(timeout=15) == 0 and not child.stdout.read()


def replay(exe, root, prompts, requests, count, trace=None):
    env = os.environ.copy()
    env.pop('KESTREL_STEP_TRACE', None)
    if trace is not None:
        env['KESTREL_STEP_TRACE'] = str(trace)
    drain()
    cmd = [exe, '--step', str(count), root, *arguments(prompts)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=env, bufsize=0) as child:
        try:
            exchange(child, requests, count)
        finally:
            if child.poll() is None:
                child.terminate()
    drain()


def audit(exe, root):
    a, _ = fixture(root)
    b = [1, 17, 42]
    count = 4
    # Independent processes start with empty caches. Neither receives a reset.
    def fresh(prompt):
        out = subprocess.check_output([exe, '--greedy', str(count), root, *map(str, prompt)])
        ids = list(map(int, out.split()))
        assert len(ids) == count and all(0 <= x < 262144 for x in ids)
        return ids

    first, other = fresh(a), fresh(b)
    assert first == [13125, 1046, 3339, 1460] and first[0] != other[0]
    prompts = [a, b, a, b, a]
    requests = [(first, 1), (other, 4), (first, 3), (other, 4), (first, 4)]
    replay(exe, root, prompts, requests, count)
    print('PASS untraced cancellation and recovery', first, other, flush=True)
    with tempfile.TemporaryDirectory() as temp:
        trace = Path(temp) / 'step.bin'
        replay(exe, root, prompts, requests, count, trace)
        stride = (248 * 3072 + 262144) * 4
        with trace.open('rb') as stream:
            for prompt, (ids, stop) in zip(prompts, requests):
                history = prompt + ids[:stop-1]
                clean = subprocess.check_output([exe, '--logits', root, *map(str, history)])
                assert len(clean) == stride * len(history)
                assert stream.read(len(clean)) == clean, (prompt, stop)
            assert not stream.read(1), 'extra model position after cancellation'
    positions = sum(len(p)+stop-1 for p, (_, stop) in zip(prompts, requests))
    print(f'PASS trace vs fresh positions={positions} bitwise', flush=True)
    # Neither a short control frame nor EOF authorizes more output.
    for action in (b'', b'next', b'unknown\n'):
        result = subprocess.run([exe, '--step', '2', root, *map(str, b), 'reset', '1'],
                                input=action, capture_output=True, timeout=30)
        assert result.returncode == 1 and result.stdout == f'{other[0]}\n'.encode()
        assert b'expected next or cancel' in result.stderr
    single = subprocess.run([exe, '--step', '1', root, *map(str, a)], input=b'',
                            capture_output=True, check=True, timeout=30)
    assert single.stdout == f'{first[0]}\ndone\n'.encode()
    print('PASS malformed controls=3 single_token=done', flush=True)
    check_sequences(exe, root, [], [a, b], [first, other])
    drain()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.exe, args.checkpoint)
