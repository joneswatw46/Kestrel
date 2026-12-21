"""Exercise admission failure, cancellation and unload inside live SM120 text generation."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

from text_logits import arguments
from text_recovery import drain, fixture


def audit(prefix, interleaved, root):
    # The interleaved text harness is compiled without image chat support.
    for mode in ('--image-answer', '--image-rewind'):
        for args in (['2'], ['2', root], ['2', root, '4', 'png:unused']):
            bad = subprocess.run([interleaved, mode, *args], capture_output=True)
            assert bad.returncode == 1 and not bad.stdout
            assert b'image generation requires KESTREL_TEKKEN and KESTREL_PNG' in bad.stderr
    print('PASS rejected image generation in text-only build cases=6', flush=True)
    a, _ = fixture(root)
    b = [1, 17, 42]
    first, other = [13125, 1046, 3339, 1460], [1323, 1266, 1468, 1080]
    prompts = [a, b, a]
    outputs = [first, other, first]
    histories = [p + ids[:-1] for p, ids in zip(prompts, outputs)]
    assert sum(map(len, histories)) == 24
    drain()
    reference = subprocess.check_output([prefix, '--logits', root, *arguments(histories)])
    assert len(reference) == 24 * (248 * 3072 + 262144) * 4
    drain()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / 'trace.bin'
        result = subprocess.run([interleaved, '--step', '4', root, *arguments(prompts)],
                                env=dict(os.environ, KESTREL_STEP_TRACE=str(trace)),
                                input=b'next\n' * 9, capture_output=True, timeout=180)
        print(result.stderr.decode(), end='', flush=True)
        result.check_returncode()
        expected = ''.join(''.join(f'{i}\n' for i in row) + 'done\n' for row in outputs)
        assert result.stdout == expected.encode(), result.stdout
        events = result.stderr.splitlines()
        assert len(events) == 9
        for i, line in enumerate(events):
            match = re.fullmatch(rb'vision step=(\d) base=(\d+) floor=(\d+) debit=(\d+) restored=(\d+)', line)
            assert match, line
            step, base, floor, debit, restored = map(int, match.groups())
            assert step == i % 3 and base == restored
            assert floor == base - 3340763136 + (step == 0)
            assert debit == (3340763136 if step else 0)
        assert trace.read_bytes() == reference
    drain()
    print('PASS live text A/B/A positions=24 outputs=12 refused=3 cancelled=3 reloaded=3',
          hashlib.sha256(reference).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix')
    parser.add_argument('interleaved')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.prefix, args.interleaved, args.checkpoint)
