"""Full-prefix SM120 checks for the official default template and ambiguous BPE."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from text_logits import arguments, check_sequences
from text_recovery import drain, fixture


def audit(exe, root):
    _, decode = fixture(root)
    # Independent fixtures captured by tests/tekken.py from mistral-common 1.13.1.
    header = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3]
    assert decode(header[2:-2]) == '{"reasoning_effort": "high"}'
    texts = ['aab', '你好']
    chats = [header + [1097, 1419, 4], header + [93159, 4]]
    assert [decode(p[14:-1]) for p in chats] == texts
    plain = [[1, 1097, 1419], [1, 13401, 1098]]
    assert [decode(p[1:]) for p in plain] == ['aab', 'aab']
    prompts = chats + plain
    ids = [[34, 1073], [34, 1073], [1010, 1284], [1010, 1284]]
    drain()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / 'chat.bin'
        env = dict(os.environ, KESTREL_STEP_TRACE=str(path))
        out = subprocess.check_output([exe, '--chat', '2', root, *texts, texts[0]], env=env)
        assert [list(map(int, line.split())) for line in out.splitlines()] == ids[:2] + ids[:1]
        # Identical generated IDs can mask different histories. Compare all rows.
        with path.open('rb') as stream:
            for i in (0, 1, 0):
                history = chats[i] + ids[i][:-1]
                fresh = subprocess.check_output([exe, '--logits', root, *map(str, history)])
                assert len(fresh) == len(history) * (248 * 3072 + 262144) * 4
                assert stream.read(len(fresh)) == fresh, i
            assert not stream.read(1)
    print('PASS chat vs fresh positions=53 bitwise', flush=True)

    out = subprocess.check_output([exe, '--greedy', '2', root, *arguments(prompts)])
    assert [list(map(int, line.split())) for line in out.splitlines()] == ids
    raw = subprocess.check_output([exe, '--logits', root, *arguments(plain)])
    scores = np.frombuffer(raw, '<f4').reshape(2, 3, -1)[:, -1, -262144:]
    assert np.isfinite(scores).all() and np.all(scores[0] != scores[1])
    assert np.all(scores.argmax(axis=1) == 1010)
    print('PASS aab different=262144 max_abs=', np.max(np.abs(scores[0].astype(float) - scores[1])))
    check_sequences(exe, root, [], prompts, ids)
    drain()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.exe, args.checkpoint)
