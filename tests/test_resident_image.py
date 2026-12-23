#!/usr/bin/env python3
"""Exercise the resident image launcher with local codec and worker stand-ins."""
import json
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
    def write_all(data):
        view = memoryview(data)
        offset = 0
        while offset < len(view):
            written = out.write(view[offset:])
            if written is None or written <= 0:
                raise ValueError('no write progress')
            offset += written

    if http:
        if sys.argv[2] != CHECKPOINT:
            raise ValueError('wrong HTTP checkpoint')
    elif sys.argv[2:] != [CHECKPOINT] or sys.stdin.buffer.readline() != b'{}\n':
        raise ValueError('missing CLI request')
    # Split a UTF-8 character across writes, with the start of the payload
    # in the same write as the header. Pipe read sizes are not prescribed.
    data = payload(length)
    out = sys.stdout.buffer
    write_all(f'image {count} {length}\n'.encode() + data[:10])
    out.flush()
    write_all(data[10:])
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
        write_all(b'response\n' + REPLY)


def worker(count, length, cancel):
    if sys.argv[1:] != ['--resident-step', str(count), CHECKPOINT, '--stdin-image', str(length)]:
        raise ValueError('wrong image arguments')
    image = bytearray()
    while len(image) < length:
        chunk = sys.stdin.buffer.read(length - len(image))
        if not chunk:
            raise ValueError('image payload changed')
        image.extend(chunk)
    if image != payload(length):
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


def check_short_pipes():
    import sys
    from io import BytesIO
    from unittest import mock

    class Cap(BytesIO):
        def read(self, n=-1):
            return super().read(n if n < 0 else min(n, 7))
        def write(self, b):
            return super().write(b[:7])

    class Txt:
        def __init__(self, buffer): self.buffer = buffer
        def write(self, text): return self.buffer.write(text.encode())
        def flush(self): pass

    codec_in = Cap(b'{}\n42\ndone\n')
    codec_out = Cap()
    argv = ['cli', 'x', CHECKPOINT]
    with mock.patch.object(sys, 'argv', argv), \
         mock.patch.object(sys, 'stdin', Txt(codec_in)), \
         mock.patch.object(sys, 'stdout', Txt(codec_out)):
        codec(False, 1, 257, 0)

    frame = b'image 1 257\n' + payload(257)
    reply = b'response\n' + REPLY
    got = codec_out.getvalue()
    if got[:len(frame)] != frame:
        raise AssertionError('encoded frame mismatch')
    if got[len(frame):] != reply:
        raise AssertionError('codec reply mismatch')

    worker_in = Cap(payload(257))
    worker_out = Cap()
    argv = ['worker', '--resident-step', '1', CHECKPOINT,
            '--stdin-image', '257']
    with mock.patch.object(sys, 'argv', argv), \
         mock.patch.object(sys, 'stdin', Txt(worker_in)), \
         mock.patch.object(sys, 'stdout', Txt(worker_out)):
        worker(1, 257, 0)

    if worker_out.getvalue() != b'42\ndone\n':
        raise AssertionError('worker output mismatch')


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


def replay_pair(build, root):
    """Real codec and native input reader, two simulated output tokens."""
    from resident_frames import paired_image_request, broken_second_image
    launcher = Path(__file__).resolve().parents[1] / 'bench' / 'chat_resident.py'
    command = [sys.executable, '-B', launcher, build / 'kestrel-chat-encode-test',
               build / 'kestrel-resident-image-test', root]

    def check_reply(raw, kind, choice):
        # Use the pinned test endpoint's metadata. Python equality alone
        # would accept false for index 0 and true for created 1.
        expected = dict(id='id', model='Nano', created=1, object=kind, choices=[choice])
        if raw != json.dumps(expected, separators=(',', ':')).encode():
            raise AssertionError(raw)

    def run(http, body, reject, stream):
        if not http:
            result = subprocess.run(command, input=body, capture_output=True, timeout=20)
            if reject:
                if result.returncode != 1 or result.stdout or b'invalid or unsupported PNG' not in result.stderr:
                    raise AssertionError(result)
            else:
                result.check_returncode()
                if result.stderr:
                    raise AssertionError(result)
            return result.stdout
        client, server = socket.socketpair()
        with client, server:
            client.settimeout(5)
            client.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\n'
                           b'Content-Type: application/json\r\nContent-Length: %d\r\n\r\n' % len(body) + body)
            result = subprocess.run([*command, '--http-fd', str(server.fileno())],
                                    pass_fds=(server.fileno(),), stdin=subprocess.DEVNULL,
                                    capture_output=True, timeout=20, check=True)
            server.close()
            with client.makefile('rb') as response:
                head, sep, reply = response.read().partition(b'\r\n\r\n')
        if reject:
            expected = b'HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0'
        else:
            content_type = b'text/event-stream' if stream else b'application/json'
            expected = b'HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: ' + content_type
        if result.stdout or result.stderr or not sep or head != expected:
            raise AssertionError((result, head))
        return reply

    for http in (False, True):
        for stream in (False, True):
            if run(http, broken_second_image(stream), True, stream):
                raise AssertionError('invalid second image opened a response body')
            for reverse, expected in ((False, 'a'), (True, 'b')):
                body = paired_image_request(stream, reverse=reverse)
                reply = run(http, body, False, stream)
                if stream:
                    frames = reply.split(b'\n\n')
                    if len(frames) != 5 or frames[-2:] != [b'data: [DONE]', b'']:
                        raise AssertionError(reply)
                    for frame, delta, stop in zip(frames[:3], [{'role': 'assistant'}, {'content': expected}, {}],
                                                  [None, None, 'stop']):
                        if not frame.startswith(b'data: '):
                            raise AssertionError(frame)
                        check_reply(frame[6:], 'chat.completion.chunk',
                                    dict(index=0, delta=delta, finish_reason=stop))
                else:
                    check_reply(reply, 'chat.completion',
                                dict(index=0, message=dict(role='assistant', content=expected), finish_reason='stop'))
        print('PASS native paired PNG', 'HTTP' if http else 'CLI', 'order=4 bad CRC=2')

    body = paired_image_request(False)
    for action in (b'next', b'next\ncancel\n', b'next\nnext\n'):
        result = subprocess.run([build / 'kestrel-resident-image-test', '--resident-step', '2',
                                 root, '--stdin-image', str(len(body))],
                                input=body + action, capture_output=True, timeout=20)
        if result.returncode != 1 or b'done' in result.stdout:
            raise AssertionError(result)
    print('PASS rejected missing LF and trailing commands (3)')


if __name__ == '__main__':
    if sys.argv[1:2] in (['--resident-step'], ['--resident-http']):
        case = CASES[int(os.environ['IMAGE_CASE'])]
        if sys.argv[1] == '--resident-step' and len(sys.argv) > 3:
            worker(*case)
        else:
            codec(sys.argv[1] == '--resident-http', *case)
    elif sys.argv[1:2] == ['--pair']:
        replay_pair(Path(sys.argv[2]).resolve(), sys.argv[3])
    else:
        default = Path(__file__).resolve().parents[1] / 'bench' / 'chat_resident.py'
        check_short_pipes()
        launcher = Path(sys.argv[1]) if len(sys.argv) > 1 else default
        for http in (False, True):
            for index in range(len(CASES)):
                launch(launcher, http, index)
            print('PASS resident image', 'HTTP' if http else 'CLI', len(CASES))
