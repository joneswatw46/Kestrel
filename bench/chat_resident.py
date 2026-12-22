"""One offline Nano request. Feed a single JSON line on stdin.

python3 -B bench/chat_resident.py KESTREL_CHAT_ENCODE_TEST KESTREL_PREFIX CHECKPOINT
"""
import subprocess
import sys


def nano_id(field):
    return 1 <= len(field) <= 6 and field.isdigit() and int(field) < 262144


def serve_http(codec, prefix, checkpoint, fd):
    """Serve one connected socket. The caller owns the socket and deadlines."""
    with subprocess.Popen([codec, '--resident-http', checkpoint, str(fd)], pass_fds=(fd,),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as api:
        prompt = api.stdout.readline()
        if not prompt:
            # Rejected HTTP requests finish without launching a worker.
            if api.wait():
                raise RuntimeError('resident HTTP admission failed')
            return
        fields = prompt.split()
        if (not prompt.endswith(b'\n') or len(fields) < 2 or
                not fields[0].isdigit() or not all(map(nano_id, fields[1:])) or
                not 0 < int(fields[0]) <= 2048 - len(fields) + 1):
            raise ValueError('invalid resident HTTP prompt')
        count, *ids = fields
        args = [prefix, '--resident-step', count, checkpoint, *ids]
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
            ack = b'done\n'
            for step in range(int(count)):
                token = worker.stdout.readline(8)
                if not token.endswith(b'\n') or not token[:-1].isdigit():
                    raise ValueError('missing resident token')
                api.stdin.write(token)
                api.stdin.flush()
                if step + 1 == int(count):
                    break
                action = api.stdout.readline()
                if action not in (b'next\n', b'cancel\n'):
                    raise ValueError('incomplete resident HTTP exchange')
                worker.stdin.write(action)
                worker.stdin.flush()
                if action == b'cancel\n':
                    ack = b'cancelled\n'
                    break
            worker.stdin.close()
            # Streaming deltas may already be visible. Withhold the reset
            # until the worker has exited cleanly with exactly one ack.
            ack_match = worker.stdout.read(len(ack)) == ack
            # Drain unexpected output in bounded chunks before waiting.
            # A full pipe must not prevent the worker from reporting its exit.
            while worker.stdout.read(65536):
                ack_match = False
            worker_exit = worker.wait()
            if not ack_match or worker_exit:
                raise RuntimeError('unconfirmed resident HTTP reset '
                                   f'(ack_match={ack_match}, worker_exit={worker_exit})')
        api.stdin.write(ack)
        api.stdin.close()
        if api.stdout.read() or api.wait():
            raise RuntimeError('resident HTTP delivery failed')


def generate(codec, prefix, checkpoint, body):
    if not body or b'\n' in body or len(body) > 1 << 20:
        raise ValueError('expected one bounded JSON line')
    with subprocess.Popen([codec, '--resident-step', checkpoint],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as api:
        api.stdin.write(body + b'\n')
        api.stdin.flush()
        line = api.stdout.readline()
        fields = line.split()
        if (not line.endswith(b'\n') or len(fields) < 2 or
                not fields[0].isdigit() or not all(map(nano_id, fields[1:]))):
            raise ValueError('missing resident prompt')
        count, *ids = fields
        # The model writes IDs and reset acknowledgments directly to the
        # codec. Drop the duplicate write end so a failed model produces EOF.
        args = [prefix, '--resident-step', count, checkpoint, *ids]
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=api.stdin) as worker:
            api.stdin.close()
            while True:
                action = api.stdout.readline()
                if action == b'response\n':
                    break
                if action not in (b'next\n', b'cancel\n'):
                    raise ValueError('incomplete resident exchange')
                worker.stdin.write(action)
                worker.stdin.flush()
            worker.stdin.close()
            if worker.wait():
                raise RuntimeError('resident worker failed')
        response = api.stdout.read()
        if api.wait() or not response:
            raise RuntimeError('resident response failed')
        return response


if __name__ == '__main__':
    if len(sys.argv) == 6 and sys.argv[4] == '--http-fd':
        serve_http(*sys.argv[1:4], int(sys.argv[5]))
        sys.exit(0)
    codec, prefix, checkpoint = sys.argv[1:]
    sys.stdout.buffer.write(generate(codec, prefix, checkpoint,
                                     sys.stdin.buffer.read((1 << 20) + 2).removesuffix(b'\n')))
