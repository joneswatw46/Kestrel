"""One offline Nano request. Feed a single JSON line on stdin.

python3 -B bench/chat_resident.py KESTREL_CHAT_ENCODE_TEST KESTREL_PREFIX CHECKPOINT
"""
import subprocess
import sys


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
                not all(field.isdigit() for field in fields)):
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
    codec, prefix, checkpoint = sys.argv[1:]
    sys.stdout.buffer.write(generate(codec, prefix, checkpoint,
                                     sys.stdin.buffer.read((1 << 20) + 2).removesuffix(b'\n')))
