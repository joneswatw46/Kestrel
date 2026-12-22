import os, re, sys, math, subprocess, tempfile
from pathlib import Path

GREEDY=b'13125 1046 3339 1460\n'
STEP=b'13125\ncancelled\n13125\n1046\n3339\n1460\ndone\n'

def check(output, err, expected):
    if output != expected:
        raise ValueError("stdout mismatch")
    m = re.fullmatch(
        rb'resident_ready tensors=60861 bytes=(\d+) workspace=(\d+) reserve=268435456 '
        rb'free_after=(\d+) load_ms=([0-9eE+\-.]+)\n'
        rb'resident_first token=13125 elapsed_ms=([0-9eE+\-.]+)\n', err)
    if not m:
        raise ValueError("stderr format mismatch")
    b, w, fa = int(m.group(1)), int(m.group(2)), int(m.group(3))
    load, el = float(m.group(4)), float(m.group(5))
    if not (63283851710 <= b <= 63283851710 + 3 * 60861):
        raise ValueError("bytes out of budget")
    if w != 69_943_328:
        raise ValueError("workspace mismatch")
    if fa < 268435456:
        raise ValueError("free_after below reserve")
    if not math.isfinite(el) or el <= 0:
        raise ValueError("bad elapsed")
    if not (0 < load <= el):
        raise ValueError("bad load_ms")

def timed_greedy(cmd, env, timeout=600):
    import select, time
    first = b''
    with tempfile.TemporaryFile() as log:
        start = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, env=env, bufsize=0)
        try:
            deadline = start + timeout
            while len(first) < 6:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                r, _, _ = select.select([p.stdout], [], [], rem)
                if not r:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                chunk = os.read(p.stdout.fileno(), 6 - len(first))
                if not chunk:
                    raise ValueError('stdout EOF before first token')
                first += chunk
                if not b'13125 '.startswith(first):
                    raise ValueError('unexpected first ID')
            first_ms = (time.perf_counter() - start) * 1000.0
            rem = max(0.0, deadline - time.perf_counter())
            tail, _ = p.communicate(timeout=rem)
            if p.returncode != 0:
                raise ValueError(f'child returncode {p.returncode}')
            log.seek(0)
            check(first + tail, log.read(), GREEDY)
            return first_ms
        except BaseException:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=5)
            raise
        finally:
            if p.stdout is not None:
                p.stdout.close()


def test_timed_greedy(valid):
    def run(head=b'', tail=b'', delay=None, stderr=valid, rc=0):
        code = (
            f"import os,sys,time\n"
            f"os.write(1,{head!r})\n"
            f"{f'time.sleep({delay})' if delay else ''}\n"
            f"os.write(1,{tail!r})\n"
            f"os.write(2,{stderr!r})\n"
            f"sys.exit({rc})\n"
        )
        return [sys.executable, '-c', code]

    ms = timed_greedy(run(GREEDY[:2], GREEDY[2:], .02), os.environ, 5)
    if ms <= 0:
        raise RuntimeError("split success must have positive ms")

    cmds = (
        run(head=b'99999\n', tail=b'\n'),
        run(head=b'131', tail=b''),
        run(head=GREEDY[:6], tail=b'00000\n'),
        run(GREEDY, stderr=b'bad', rc=0),
        run(GREEDY, rc=1),
    )
    for cmd in cmds:
        try:
            timed_greedy(cmd, os.environ, 5)
        except ValueError:
            continue
        raise RuntimeError("unexpected success")

    for n in (1, 6):
        try:
            timed_greedy(run(GREEDY[:n], tail=GREEDY[n:], delay=3), os.environ, timeout=.25)
        except subprocess.TimeoutExpired:
            continue
        raise RuntimeError("unexpected timeout success")


def check_refusal(r):
    if r.returncode != 1:
        raise ValueError(f"unexpected returncode {r.returncode}")
    if r.stdout != b'':
        raise ValueError("stdout must be empty")
    if r.stderr != b'insufficient VRAM for resident layout\n':
        raise ValueError("stderr mismatch")


def test_refusal():
    err = b'insufficient VRAM for resident layout\n'
    check_refusal(subprocess.CompletedProcess([], 1, b'', err))
    for rc, out, log in ((0, b'', err), (-9, b'', err), (1, b'13125 ', err), (1, b'', b'wrong')):
        try:
            check_refusal(subprocess.CompletedProcess([], rc, out, log))
        except ValueError:
            continue
        raise RuntimeError("expected ValueError")


def self_test():
    valid = (b'resident_ready tensors=60861 bytes=63283851710 workspace=69943328 reserve=268435456 '
             b'free_after=268435456 load_ms=1.5\nresident_first token=13125 elapsed_ms=2.0\n')
    check(STEP, valid, STEP)
    check(GREEDY, valid, GREEDY)
    test_timed_greedy(valid)
    test_refusal()
    cases = [
        (STEP, valid.replace(b'token=13125', b'token=13126')),
        (STEP, valid.replace(b'bytes=63283851710', b'bytes=63283851710' + b'0')),
        (STEP, valid.replace(b'tensors=60861', b'tensors=60862')),
        (STEP, valid.replace(b'load_ms=1.5', b'load_ms=9.0')),
        (STEP, valid.replace(b'elapsed_ms=2.0', b'elapsed_ms=0')),
        (STEP, valid.replace(b'load_ms=1.5', b'load_ms=-1')),
        (STEP, valid.replace(b'\nresident_first', b'resident_first')),
        (STEP, valid.replace(b'\n', b'\n\n', 1)),
        (b'', valid),
        (STEP, valid.replace(b'bytes=63283851710', b'bytes=63283851709')),
        (STEP, valid.replace(b'free_after=268435456', b'free_after=268435455')),
        (STEP, valid.replace(b'workspace=69943328', b'workspace=69943327')),
    ]
    cases.append((STEP, valid[:-1]))
    for out, err in cases:
        try:
            check(out, err, STEP)
        except ValueError:
            continue
        raise RuntimeError("expected ValueError")


def gpu(exe, root):
    from text_recovery import fixture, drain
    from text_logits import arguments
    root = Path(root)
    p, _ = fixture(root)
    env = {k: v for k, v in os.environ.items() if not (k.startswith('KESTREL_') and k.endswith('TRACE'))}

    def run(cmd, data=None, env=env):
        drain()
        return subprocess.run(cmd, input=data, check=True, capture_output=True, timeout=600, env=env)

    drain()
    r = subprocess.run([exe, '--resident-greedy', '4', '--reserve-mib', '1048576', root, *arguments([p])],
                       capture_output=True, timeout=600, env=env)
    check_refusal(r)
    for label in ('restart', 'repeat'):
        drain()
        first_ms = timed_greedy([exe, '--resident-greedy', '4', root, *arguments([p])], env)
        print(label, first_ms, flush=True)

    r = run([exe, '--greedy', '4', root, *arguments([p])])
    if r.stdout != GREEDY:
        raise ValueError('greedy stdout mismatch')
    r = run([exe, '--resident-greedy', '4', root, *arguments([p, p])])
    check(r.stdout, r.stderr, GREEDY * 2)
    print(r.stderr.decode(errors='replace'))

    with tempfile.TemporaryDirectory() as td:
        trace_path = Path(td) / 'step_trace.bin'
        env2 = dict(env, KESTREL_STEP_TRACE=str(trace_path))
        r = run([exe, '--resident-step', '4', root, *arguments([p, p])],
                data=b'cancel\nnext\nnext\nnext\n', env=env2)
        check(r.stdout, r.stderr, STEP)
        want = trace_path.read_bytes()
        print(r.stderr.decode(errors='replace'))

    lp = p + [13125, 1046, 3339]
    r = run([exe, '--logits', root, *arguments([p, lp])])
    expected_len = (2 * len(p) + 3) * (248 * 3072 + 262144) * 4
    if len(r.stdout) != expected_len:
        raise ValueError(f'logits length {len(r.stdout)} != {expected_len}')
    if r.stdout != want:
        raise ValueError('logits bytes mismatch')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    else:
        gpu(sys.argv[1], sys.argv[2])
