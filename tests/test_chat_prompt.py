#!/usr/bin/env python3
"""Exercise both launcher entry points with local codec and worker stand-ins."""
import os
from pathlib import Path
import socket
import subprocess
import sys


def codec(http):
    if not http and sys.stdin.buffer.readline() != b'{}\n':
        raise ValueError('missing request')
    sys.stdout.buffer.write(os.environ['PROMPT'].encode())
    sys.stdout.buffer.flush()
    if sys.stdin.buffer.read() == b'42\ndone\n':
        if http:
            os.write(int(sys.argv[3]), b'ok')
        else:
            sys.stdout.buffer.write(b'response\nok')


def worker():
    print('worker started', file=sys.stderr, flush=True)
    fields = os.environ['PROMPT'].split()
    if sys.argv[2:] != [fields[0], 'fixture', *fields[1:]]:
        raise ValueError('prompt arguments changed')
    sys.stdout.buffer.write(b'42\ndone\n')


def launch(http, prompt):
    script = Path(__file__).resolve()
    launcher = script.parents[1]/'bench'/'chat_resident.py'
    command = [sys.executable, '-B', launcher, script, script, 'fixture']
    client, server = socket.socketpair()
    with client, server:
        if http:
            command.extend(['--http-fd', str(server.fileno())])
        result = subprocess.run(command, input=b'{}', capture_output=True, timeout=5,
                                pass_fds=(server.fileno(),) if http else (),
                                env=dict(os.environ, PROMPT=prompt))
        server.close()
        client.settimeout(2)
        data = client.recv(16)
    return result, data


def check_prompt(http, prompt, accepted):
    result, data = launch(http, prompt)
    if accepted:
        if (result.returncode or result.stderr != b'worker started\n' or
                (result.stdout, data) != ((b'', b'ok') if http else (b'ok', b''))):
            raise AssertionError((http, result, data))
    else:
        error = b'invalid resident HTTP prompt' if http else b'missing resident prompt'
        if (not result.returncode or result.stdout or data or b'worker started' in result.stderr
                or error not in result.stderr):
            raise AssertionError((http, result, data))


def replay():
    for http in (False, True):
        check_prompt(http, '1 0 262143\n', True)
        for prompt in ('1 -1\n', '1 262144\n', '1 0 262144 2\n'):
            check_prompt(http, prompt, False)
    print('PASS Nano prompt IDs CLI/HTTP accepted=2 rejected=6')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        replay()
    elif sys.argv[1] == '--resident-step' and len(sys.argv) > 3:
        worker()
    else:
        codec(sys.argv[1] == '--resident-http')
