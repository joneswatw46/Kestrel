import os, re, sys, math, subprocess, tempfile
from decimal import Decimal
from pathlib import Path

GREEDY=b'13125 1046 3339 1460\n'
STEP=b'13125\ncancelled\n13125\n1046\n3339\n1460\ndone\n'

def check_resident_header(err, workspace, token, *, verify_first=None):
    """Check both resident records and return the remaining audit bytes."""
    timing = rb'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
    # The ready record precedes the first prediction. Preserve its failure
    # even when the later token echo is stale or the capture cuts off.
    ready = re.match(
        rb'resident_ready tensors=60861 bytes=([1-9][0-9]{0,19}) ' +
        f'workspace={workspace} reserve=268435456 free_after='.encode() +
        rb'([1-9][0-9]{0,19}) load_ms=' + timing + b'\n', err)
    if not ready:
        raise ValueError("resident layout mismatch")
    weights, free, load = ready.groups()
    # full_index requires 29,696 U8 expert/scale pairs sized in multiples
    # of four. Checkpoint allows only BF16 or F32 for the rest. Each can
    # add at most two padding bytes before its successor. The final tensor
    # has no trailing padding, so the allocation need only be even.
    payload = 63_283_851_710
    max_weights = payload + 2 * (60_861 - 2 * 29_696)
    weights = int(weights)
    if weights % 2 or not payload <= weights <= max_weights:
        raise ValueError("bytes out of budget")
    # The reserve is included in the measured free memory.
    if weights + workspace + int(free) >= 2**64:
        raise ValueError("resident device byte count overflow")
    if int(free) < 268435456:
        raise ValueError("free_after below reserve")
    if not 0 < float(load) < math.inf:
        raise ValueError("invalid resident timing")
    if verify_first is not None:
        verify_first()
    echo = re.compile(f'resident_first token={token} elapsed_ms='.encode() +
                      timing + b'\n').match(err, ready.end())
    if not echo:
        raise ValueError("resident first token mismatch")
    first = echo.group(1)
    if not float(load) <= float(first) < math.inf:
        raise ValueError("invalid resident timing")
    # Distinct decimal timestamps may round to the same binary double.
    if Decimal(load.decode('ascii')) > Decimal(first.decode('ascii')):
        raise ValueError("first token precedes load")
    return err[echo.end():]


def check_short_output(output, err, expected, workspace, mismatch):
    # prefix.cu flushes the first ID and its separator (space or LF)
    # between resident_ready and resident_first, then writes the rest.
    def verify_first():
        if output[:6] != expected[:6]:
            raise ValueError(mismatch)

    tail = check_resident_header(err, workspace, 13125, verify_first=verify_first)
    if output != expected:
        raise ValueError(mismatch)
    return tail


def check(output, err, expected):
    if check_short_output(output, err, expected, 69_943_328, "stdout mismatch"):
        raise ValueError("unexpected resident diagnostics")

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


def resident_environment(source):
    """Only this probe selects FP8 dispatch and owns its capture files."""
    # prefix checks the indexer sidecars before inspecting FP8 flags.
    # Removing the reader trace alone leaves all three sidecars invalid.
    return {k: v for k, v in source.items()
            if k not in ('KESTREL_FP8_KV', 'KESTREL_FP8_INDEX_KEYS', 'KESTREL_FP8_INDEX_CHECK',
                         'KESTREL_FP8_INDEX_RANK', 'KESTREL_FP8_SELECTED',
                         'KESTREL_INDEXER12_KEYS', 'KESTREL_INDEXER12_QUERIES',
                         'KESTREL_INDEXER12_SCALES')
            and not (k.startswith('KESTREL_') and k.endswith('TRACE'))}


def self_test():
    keep = {'CUDA_VISIBLE_DEVICES': '0', 'OTHER_TRACE': 'log', 'KESTREL_MODEL': 'native'}
    stale = {'KESTREL_' + name: 'stale' for name in (
        'STEP_TRACE', 'FP8_PROJECTION_TRACE', 'INDEXER12_TRACE', 'INDEXER12_KEYS',
        'INDEXER12_QUERIES', 'INDEXER12_SCALES', 'FP8_KV', 'FP8_INDEX_KEYS',
        'FP8_INDEX_CHECK', 'FP8_INDEX_RANK', 'FP8_SELECTED')}
    parent = dict(keep, **stale)
    env = resident_environment(parent)
    if env != keep or parent != dict(keep, **stale):
        raise AssertionError('resident probe inherited diagnostics or changed parent settings')
    valid = (b'resident_ready tensors=60861 bytes=63283851710 workspace=69943328 reserve=268435456 '
             b'free_after=268435456 load_ms=1.5\nresident_first token=13125 elapsed_ms=2.0\n')
    check(STEP, valid, STEP)
    check(GREEDY, valid, GREEDY)
    check(STEP, valid.replace(b'63283851710', b'63283852200'), STEP)
    check(STEP, valid.replace(b'63283851710', b'63283854648'), STEP)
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
        (STEP, valid.replace(b'bytes=63283851710', b'bytes=63283851711')),
        (STEP, valid.replace(b'bytes=63283851710', b'bytes=63283852201')),
        (STEP, valid.replace(b'bytes=63283851710', b'bytes=63283854650')),
        (STEP, valid.replace(b'bytes=63283851710', b'bytes=63283856116')),
        (STEP, valid.replace(b'bytes=63283851710', b'bytes=63283856117')),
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
    env = resident_environment(os.environ)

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
