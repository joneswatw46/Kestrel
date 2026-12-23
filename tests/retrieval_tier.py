"""Freeze or audit one complete six-case Nano retrieval tier, offline.

Keep build, checkpoint and environment provenance with the original captures.
Only the raw inputs, answers and per-run resource counters are checked here.
"""
import argparse
import os
from pathlib import Path

from resident_eviction import STDOUT_LIMIT, check_capture_readers, check_prompt
from retrieval_fixture import retrieval_manifest


def check_tier(count, captures):
    remaining = {(s, v): (digest, answer)
                 for s, v, digest, answer in retrieval_manifest(count)}
    sources = {}
    for slot, variant, status, prompt, output, log in captures:
        case = (slot, variant)
        # Match retrieval_prompt before lookup: False and 0.0 alias the key 0.
        if type(slot) is not int or type(variant) is not int or case not in remaining:
            raise ValueError(f'unexpected or repeated record {case}')
        digest, answer = remaining.pop(case)
        try:
            check_prompt(count + 1, prompt, digest)
            # Rotations share correct answers. Equal bytes are legitimate,
            # but the same physical capture cannot prove two executions.
            # Check the same open files we consume, even if a path rotates.
            def read_capture(path, limit=-1):
                with path.open('rb') as stream:
                    stat = os.fstat(stream.fileno())
                    source = stat.st_dev, stat.st_ino
                    if source in sources:
                        raise ValueError(f'capture file reused from {sources[source]}')
                    sources[source] = case
                    return stream.read(limit)

            def verify_first(first):
                if first != answer:
                    raise ValueError(f'expected={answer} got={first}')

            check_capture_readers(count + 1, status, lambda: read_capture(output, STDOUT_LIMIT),
                                  lambda: read_capture(log), verify_first=verify_first)
        except (ValueError, OSError) as exc:
            raise ValueError(f'record {case}: {exc or "invalid capture"}') from exc
    if remaining:
        raise ValueError(f'missing records {sorted(remaining)}')


def _cli_int(value, *, quote=False):
    try:
        return int(value)
    except ValueError:
        # Leave rejection to check_tier and check_run in capture order.
        # The record tuple already quotes invalid coordinates, unlike EXIT.
        return repr(value[:24]) if quote else value[:24]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('count', type=int, choices=(8190, 32766, 131070, 262142))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manifest', action='store_true', help='print expected inputs only')
    mode.add_argument('--capture', action='append', nargs=6,
                      metavar=('SLOT', 'VARIANT', 'EXIT', 'PROMPT', 'STDOUT', 'STDERR'))
    args = parser.parse_args()
    if args.manifest:
        for entry in retrieval_manifest(args.count):
            print(*entry)
    else:
        try:
            check_tier(args.count, ((_cli_int(s), _cli_int(v), _cli_int(code, quote=True),
                                     Path(p), Path(out), Path(err))
                                    for s, v, code, p, out, err in args.capture))
        except ValueError as exc:
            parser.error(str(exc))
        print(f'PASS retrieval inputs and answers count={args.count} cases=6')
