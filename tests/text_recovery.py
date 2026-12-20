"""Exclusive SM120 process cancellation, restart and a pinned Tekken completion."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from text_logits import check_sequences


def fixture(root):
    blob = (root / 'tekken.json').read_bytes()
    assert hashlib.sha256(blob).hexdigest() == '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c'
    spec = json.loads(blob)
    config = spec['config']
    offset = config['default_num_special_tokens']
    assert (config['version'], offset, config['default_vocab_size']) == ('v15', 1000, 262144)
    specials = {item['rank']: item['token_str'] for item in spec['special_tokens']}
    bos, = [i for i, text in specials.items() if text == '<s>']
    words = [b'The', b' capital', b' of', b' France', b' is']
    tokens = {}
    wanted = set(words)
    for rank, item in enumerate(spec['vocab'][:262144-offset]):
        assert item['rank'] == rank
        data = base64.b64decode(item['token_bytes'], validate=True)
        if data in wanted:
            assert data not in tokens
            tokens[data] = offset + rank
    prompt = [bos] + [tokens[w] for w in words]

    def decode(ids):
        return b''.join(specials[i].encode() if i < offset else
                        base64.b64decode(spec['vocab'][i-offset]['token_bytes'])
                        for i in ids).decode('utf-8')
    assert decode(prompt[1:]) == 'The capital of France is'
    return prompt, decode


def drain():
    # A CUDA context may outlive process exit briefly. Never evict another client.
    for _ in range(20):
        pids = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                        '--format=csv,noheader']).strip()
        if not pids:
            return
        time.sleep(.1)
    raise RuntimeError('GPU still occupied')


def trial(exe, root, prompt, count, cancel):
    return measure([exe, '--greedy', str(count), root, *map(str, prompt)], count, cancel)


def measure(command, count, cancel):
    drain()
    ids, times = [], []
    with tempfile.TemporaryFile() as log:
        monitor = subprocess.Popen(['nvidia-smi', '--query-gpu=memory.used',
                                    '--format=csv,noheader,nounits', '-lms', '100'], stdout=log)
        try:
            start = time.perf_counter()
            with subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=0) as child:
                try:
                    for _ in range(count):
                        digits = bytearray()
                        while True:
                            c = child.stdout.read(1)
                            if c in (b' ', b'\n'):
                                break
                            assert c.isdigit() and len(digits) < 6, 'incomplete or malformed ID'
                            digits.extend(c)
                        times.append(time.perf_counter())
                        ids.append(int(digits))
                        if len(ids) == 1:
                            status = Path(f'/proc/{child.pid}/status').read_text()
                            hwm = int(status.split('VmHWM:')[1].split()[0])
                        if cancel:
                            child.terminate()
                            break
                    rc = child.wait(timeout=15)
                    elapsed = time.perf_counter() - start
                    assert rc == (-signal.SIGTERM if cancel else 0) and not child.stdout.read()
                finally:
                    if child.poll() is None:
                        child.terminate()
        finally:
            monitor.terminate()
            monitor.wait(timeout=5)
        log.seek(0)
        samples = [int(x) for x in log.read().splitlines()]
    drain()
    assert samples and all(0 <= i < 262144 for i in ids)
    print('TRIAL', json.dumps(dict(ids=ids, cancel=cancel, exit=rc,
          first_ms=round(1000*(times[0]-start), 3), elapsed_ms=round(1000*elapsed, 3),
          gaps_ms=[round(1000*(b-a), 3) for a, b in zip(times, times[1:])],
          first_hwm_kib=hwm, device_peak_mib=max(samples), samples=len(samples))), flush=True)
    return ids


def audit(exe, root):
    prompt, decode = fixture(root)
    count = 4
    original = trial(exe, root, prompt, count, False)
    partial = trial(exe, root, prompt, count, True)
    resumed = trial(exe, root, prompt, count, False)
    assert partial == original[:1] and resumed == original
    print('RESTART', json.dumps(dict(prompt=prompt, completion=decode(original))), flush=True)
    check_sequences(exe, root, [], [prompt], [original])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.exe, args.checkpoint)
