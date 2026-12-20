"""Linux SM120: fail an expert read, release descriptor pressure and resume."""
import argparse
import os
from pathlib import Path
import resource
import select
import subprocess
import tempfile

from text_logits import arguments
from text_recovery import drain, fixture


def trial(exe, root, prompts, action, trace=None, reject=False):
    env = os.environ.copy()
    env.pop('KESTREL_STEP_TRACE', None)
    if trace is not None:
        env['KESTREL_STEP_TRACE'] = str(trace)
    drain()
    cmd = [exe, '--step', '4', root, *arguments(prompts)]
    with subprocess.Popen(cmd, env=env, bufsize=0, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
        def expect(line):
            assert select.select([p.stdout], [], [], 30)[0], line
            actual = p.stdout.readline(32)
            if not actual:
                _, err = p.communicate(timeout=15)
                raise AssertionError((action, trace is not None, line, p.returncode, err[-1024:]))
            assert actual == line + b'\n', (line, actual)

        try:
            expect(b'13125')
            fd = resource.RLIMIT_NOFILE
            saved = resource.prlimit(p.pid, fd)
            assert saved[0] > 0
            resource.prlimit(p.pid, fd, (0, saved[1]))
            assert resource.prlimit(p.pid, fd) == (0, saved[1])
            p.stdin.write(action + b'\n')
            if action == b'cancel':
                expect(b'cancelled')
            if len(prompts) == 1:
                out, err = p.communicate(timeout=15)
                assert not out
                if action == b'cancel':
                    assert p.returncode == 0 and not err
                else:
                    assert p.returncode == 1 and b'descriptor limit:' in err
                return
            expect(b'error EMFILE')
            resource.prlimit(p.pid, fd, saved)
            assert resource.prlimit(p.pid, fd) == saved
            if reject:
                out, err = p.communicate(b'next\n', timeout=15)
                assert p.returncode == 1 and not out and b'expected resume' in err
                return
            out, err = p.communicate(b'resume\n' + b'next\n' * 6, timeout=30)
            assert p.returncode == 0 and not err
            assert out == b'1323\n1266\n1468\n1080\ndone\n13125\n1046\n3339\n1460\ndone\n'
        finally:
            if p.poll() is None:
                p.kill()


def audit(exe, root):
    a, _ = fixture(root)
    b = [1, 17, 42]
    trial(exe, root, [a], b'cancel')
    trial(exe, root, [a], b'next')
    trial(exe, root, [a, b], b'next', reject=True)
    print('PASS last cancel, last EMFILE and missing resume', flush=True)
    # Retain only completed positions. The failing position must neither
    # append a partial row nor contaminate either subsequent request.
    clean = b''.join(subprocess.check_output([exe, '--logits', root, *map(str, ids)])
                     for ids in [a, b + [1323, 1266, 1468], a + [13125, 1046, 3339]])
    assert len(clean) == 21 * (248 * 3072 + 262144) * 4
    for action, prompts in [(b'next', [a, b, a]), (b'cancel', [a, b, b, a])]:
        trial(exe, root, prompts, action)
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / 'trace.bin'
            trial(exe, root, prompts, action, trace)
            assert trace.read_bytes() == clean
        print('PASS EMFILE after', action.decode(), 'resume B A, 21 positions bitwise', flush=True)
    drain()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.exe, args.checkpoint)
