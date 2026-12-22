"""Offline audit of one Nano FP8 selected --resident-greedy 2 capture.

Use the number of written rows (prompt length plus one feedback token).
This checks the diagnostic transcript, not model quality or retrieval.
"""
import argparse
from decimal import Decimal
import hashlib
import math
from pathlib import Path
import re

from eviction_report import check_audit_tail, greedy_pair, validate_prompt
from resident_fp8 import LAYOUT, WORKSPACE


WEIGHTS = int(LAYOUT.partition(b'bytes=')[2])


def check_prompt(rows, path, expected):
    if not re.fullmatch('[0-9a-f]{64}', expected):
        raise ValueError('expected a lowercase SHA-256 digest')
    with path.open('rb') as stream:
        # Six digits and one delimiter per ID, with one byte to detect overflow.
        raw = stream.read(7 * 262142 + 1)
    validate_prompt(raw, rows)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('prompt digest mismatch')


def check_capture(rows, status, stdout, stderr):
    if type(status) is not int or status != 0:
        raise ValueError(f'resident exit {status}')
    if type(rows) is not int or not 2049 <= rows <= 262143:
        raise ValueError('invalid eviction row count')
    ids = greedy_pair(stdout)
    pages = (rows + 15) // 16
    storage = pages * 83456 + ((4 * pages + 255) // 256) * 256
    # Replace the short probe's single page and table. Add selected scratch
    # and a separate FP32 score for every visible position beyond short mode.
    workspace = WORKSPACE - 83712 + storage + 16448 + 2048 * 4 + 4 + rows * 4
    layout = (f'resident_kv format=e4m3 scale=fp32 path=selected capacity={rows} '
              f'pages={pages} bytes={storage}\n').encode() + LAYOUT
    timing = rb'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'
    prefix = layout + f'workspace={workspace} reserve=268435456 free_after='.encode()
    pattern = (prefix + rb'([1-9][0-9]{0,19}) load_ms=' + timing +
               f'\nresident_first token={ids[0]} elapsed_ms='.encode() + timing + b'\n')
    match = re.match(pattern, stderr)
    if not match:
        raise ValueError('resident layout or first token mismatch')
    free, load, first = match.groups()
    if WEIGHTS + workspace + int(free) >= 2**64:
        raise ValueError('resident device byte count overflow')
    if int(free) < 268435456 or not 0 < float(load) <= float(first) < math.inf:
        raise ValueError('invalid resident reserve or first token timing')
    # Distinct decimal timestamps may round to the same binary double.
    if Decimal(load.decode('ascii')) > Decimal(first.decode('ascii')):
        raise ValueError('first token precedes load')
    check_audit_tail(stderr[match.end():], rows)
    return ids


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rows', type=int)
    parser.add_argument('exit_code', type=int)
    parser.add_argument('stdout', type=Path)
    parser.add_argument('stderr', type=Path)
    parser.add_argument('--prompt', type=Path, help='original --stdin-ids bytes')
    parser.add_argument('--prompt-sha256', help='independently pinned input digest')
    args = parser.parse_args()
    if (args.prompt is None) != (args.prompt_sha256 is None):
        parser.error('supply --prompt and --prompt-sha256 together')
    try:
        if args.prompt is not None:
            check_prompt(args.rows, args.prompt, args.prompt_sha256)
        pair = check_capture(args.rows, args.exit_code, args.stdout.read_bytes(), args.stderr.read_bytes())
    except (ValueError, OSError) as exc:
        parser.error(str(exc) or 'invalid greedy ID pair')
    print(f'PASS selected capture rows={args.rows} ids={pair[0]},{pair[1]}')
    if args.prompt is not None:
        print(f'PASS prompt ids={args.rows - 1} sha256={args.prompt_sha256}')
