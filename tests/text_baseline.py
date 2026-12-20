"""Linux, exclusive SM120. Inspect payload seeks separately from untraced timings."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from sm120_compare import resident
from text_cancel import replay
from text_recovery import drain, measure

VISION = {'vision_encoder', 'pre_mm_projector_norm', 'patch_merger', 'vision_language_adapter'}


def addresses(shards):
    offsets = {}
    for shard in shards:
        with shard.open('rb') as f:
            size = int.from_bytes(f.read(8), 'little')
            header = json.loads(f.read(size))
        for name, tensor in header.items():
            if name != '__metadata__':
                offset = size + 8 + tensor['data_offsets'][0]
                assert (shard, offset) not in offsets
                offsets[shard, offset] = name
    assert len(offsets) == 60861
    return offsets


def track(command, shards, offsets, log):
    # Checkpoint::read opens a fresh shard, seeks to the exact tensor offset, then reads.
    # Never trace buffers or collect model bytes.
    args = ['strace', '-qq', '-f', '-y', '-e', 'trace=lseek', '-o', str(log)]
    for shard in shards:
        args.extend(['-P', str(shard)])
    output = subprocess.check_output([*args, *command], timeout=180)
    sought = []
    for line in log.read_text().splitlines():
        if 'lseek(' not in line:
            continue
        match = re.search(r'lseek\(\d+<([^>]+)>, (\d+), SEEK_SET\)\s+= (\d+)$', line)
        assert match, line
        path, start, result = match.groups()
        assert start == result
        sought.append(offsets[Path(path), int(start)])
    return output, sought


def cancellation(exe, root):
    # The two different requests produce the same IDs. Compare complete histories.
    encoded = subprocess.check_output([exe, '--encode-chat', root, 'aab', '你好'])
    a, b = [list(map(int, line.split())) for line in encoded.splitlines()]
    assert a[:-3] == b[:-2] and a[-3:] == [1097, 1419, 4] and b[-2:] == [93159, 4]
    assert (len(a), len(b)) == (17, 16)
    with tempfile.TemporaryDirectory() as folder:
        trace = Path(folder) / 'cancel.bin'
        ids = [34, 1073]
        replay(exe, root, [a, b, a], [(ids, 1), (ids, 2), (ids, 2)], 2, trace)
        with trace.open('rb') as stream:
            for history in (a, b + [34], a + [34]):
                fresh = subprocess.check_output([exe, '--logits', root, *map(str, history)])
                assert len(fresh) == len(history) * (248 * 3072 + 262144) * 4
                assert stream.read(len(fresh)) == fresh
            assert not stream.read(1)
    drain()
    print('PASS encoded chat cancel A then B A positions=52 bitwise')


def audit(exe, root):
    assert 'KESTREL_STEP_TRACE' not in os.environ
    shards = sorted(root.glob('consolidated-*.safetensors'))
    assert len(shards) == 4
    offsets = addresses(shards)
    vision = {name for name in offsets.values() if name.split('.')[0] in VISION}
    assert len(vision) == 276
    command = [exe, '--chat', '2', root, 'aab']
    drain()
    with tempfile.TemporaryDirectory() as folder:
        sentinel = min(vision)
        (shard, start), = [k for k, v in offsets.items() if v == sentinel]
        control = [sys.executable, '-B', '-c',
                   'import sys, os; os.lseek(os.open(sys.argv[1], os.O_RDONLY), int(sys.argv[2]), os.SEEK_SET)',
                   shard, str(start)]
        _, found = track(control, shards, offsets, Path(folder) / 'control')
        assert found == [sentinel]
        out, found = track(command, shards, offsets, Path(folder) / 'text')
        assert out == b'34 1073\n'
        assert {'tok_embeddings.weight', 'output.weight', 'norm.weight'} <= set(found)
        assert not vision.intersection(found)
        print('PASS seeks', len(found), 'unique', len(set(found)), 'vision=0/276 control=1')
    drain()
    files = [*shards, root / 'consolidated.safetensors.index.json', root / 'params.json',
             root / 'tekken.json']
    for warm in (False, True):
        present, pages = map(sum, zip(*(resident(p, warm) for p in files)))
        print('PAGES', 'warm' if warm else 'cold', present, pages, flush=True)
        assert present == (pages if warm else 0)
        assert measure(command, 2, False) == [34, 1073]
    cancellation(exe, root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    audit(args.exe, args.root.resolve())
