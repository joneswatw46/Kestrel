#!/usr/bin/env python3
"""Exercise the resident image launcher with local codec and worker stand-ins."""
import os
from pathlib import Path
import socket
import subprocess
import sys


# Requested IDs, image bytes, cancel after this many IDs (zero means finish).
# Follow each cancellation with a different, complete request.
CASES = ((1, 1, 0), (3, 257, 1), (2, 4097, 0),
         (2047, 262145, 2), (2047, 1 << 20, 0))
CHECKPOINT = 'image fixture'
REPLY = '{"content":"收到"}'.encode()


def payload(length):
    # The launcher treats this frame as opaque. The two ends differ and
    # its length counts bytes, including the embedded LF, not characters.
    if length == 1:
        return b'0'
    head = '{"text":"圖🙂",\n"data":"'.encode()
    tail = b'"}'
    size = length - len(head) - len(tail)
    # Distinguish swapped or repeated pipe chunks of equal size.
    body = b''.join(b'%08d' % offset for offset in range(0, size, 8))
    return head + body[:size] + tail


def codec(http, count, length, cancel):
    if http:
        if sys.argv[2] != CHECKPOINT:
            raise ValueError('wrong HTTP checkpoint')
    elif sys.argv[2:] != [CHECKPOINT] or sys.stdin.buffer.readline() != b'{}\n':
        raise ValueError('missing CLI request')
    # Split a UTF-8 character across writes, with the start of the payload
    # in the same write as the header. Pipe read sizes are not prescribed.
    data = payload(length)
    out = sys.stdout.buffer
    out.write(f'image {count} {length}\n'.encode() + data[:10])
    out.flush()
    out.write(data[10:])
    out.flush()
    for i in range(cancel or count):
        if sys.stdin.buffer.readline() != f'{42 + i}\n'.encode():
            raise ValueError(f'wrong token at step {i}')
        if i + 1 < count:
            print('cancel' if i + 1 == cancel else 'next', flush=True)
    ack = b'cancelled\n' if cancel else b'done\n'
    if sys.stdin.buffer.read() != ack:
        raise ValueError('missing or repeated worker reset')
    if http:
        with socket.socket(fileno=int(sys.argv[3])) as client:
            client.sendall(REPLY)
    else:
        out.write(b'response\n' + REPLY)


def worker(count, length, cancel):
    if sys.argv[1:] != ['--resident-step', str(count), CHECKPOINT, '--stdin-image', str(length)]:
        raise ValueError('wrong image arguments')
    if sys.stdin.buffer.read(length) != payload(length):
        raise ValueError('image payload changed')
    for i in range(cancel or count):
        print(42 + i, flush=True)
        if i + 1 < count:
            action = b'cancel\n' if i + 1 == cancel else b'next\n'
            if sys.stdin.buffer.readline() != action:
                raise ValueError(f'wrong command after token {i}')
    # A separator after the frame would be an extra command, even when
    # only one ID was requested. Wait for EOF before confirming the reset.
    if sys.stdin.buffer.read():
        raise ValueError('unexpected bytes before reset')
    print('cancelled' if cancel else 'done')


def launch(launcher, http, index):
    script = Path(__file__).resolve()
    command = [sys.executable, '-B', launcher, script, script, CHECKPOINT]
    client, server = socket.socketpair()
    with client, server:
        if http:
            command.extend(['--http-fd', str(server.fileno())])
        result = subprocess.run(command, input=b'' if http else b'{}', capture_output=True,
                                pass_fds=(server.fileno(),) if http else (), timeout=10,
                                env=dict(os.environ, IMAGE_CASE=str(index)))
        server.close()
        client.settimeout(2)
        with client.makefile('rb') as response:
            delivered = response.read()
    if (result.returncode or result.stderr or
            (result.stdout, delivered) != ((b'', REPLY) if http else (REPLY, b''))):
        raise AssertionError((http, CASES[index], result, delivered))


if __name__ == '__main__':
    if sys.argv[1:2] in (['--resident-step'], ['--resident-http']):
        case = CASES[int(os.environ['IMAGE_CASE'])]
        if sys.argv[1] == '--resident-step' and len(sys.argv) > 3:
            worker(*case)
        else:
            codec(sys.argv[1] == '--resident-http', *case)
    else:
        default = Path(__file__).resolve().parents[1] / 'bench' / 'chat_resident.py'
        launcher = Path(sys.argv[1]) if len(sys.argv) > 1 else default
        for http in (False, True):
            for index in range(len(CASES)):
                launch(launcher, http, index)
            print('PASS resident image', 'HTTP' if http else 'CLI', len(CASES))
