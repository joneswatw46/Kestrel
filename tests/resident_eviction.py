"""Offline audit of one Nano FP8 selected --resident-greedy 2 capture.

Use the number of written rows (prompt length plus one feedback token).
Optionally compare a same-build --resident-step 2 --stdin-replay capture
using the same LF-terminated prompt followed by cancel and next actions.
For two independent --stdin-prompt captures use --single-step, done first.
Supply --reset and --single-step in capture order to report the first failure.
Check build, weights, arguments and flags against the external run receipt.
Only --retrieval checks the expected first completion token for a fixed record.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re

from eviction_report import check_audit_tail, greedy_pair, validate_prompt
from resident import check_resident_header
from resident_fp8 import LAYOUT, WORKSPACE


# The longest stdout is cancel + retry (three six-digit IDs with LF,
# "cancelled\n" and "done\n"). Keep enough extra bytes to diagnose the
# first bad field, even if a failed run redirected a huge trace to stdout.
STDOUT_LIMIT = 3 * 7 + len(b'cancelled\ndone\n') + 24


def check_prompt(rows, path, expected):
    if not re.fullmatch('[0-9a-f]{64}', expected):
        raise ValueError('expected a lowercase SHA-256 digest')
    with path.open('rb') as stream:
        # Six digits and one delimiter per ID, with one byte to detect overflow.
        raw = stream.read(7 * 262142 + 1)
    validate_prompt(raw, rows)
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('prompt digest mismatch')


def check_run(rows, status):
    if type(status) is not int or status != 0:
        raise ValueError(f'resident exit {status}')
    if type(rows) is not int or not 2049 <= rows <= 262143:
        raise ValueError('invalid eviction row count')


def retrieval_verifier(rows, slot, variant, digest):
    """Bind the input to its record before consuming any output."""
    from retrieval_fixture import retrieval_prompt

    prompt, answer = retrieval_prompt(rows - 1, slot, variant)
    if hashlib.sha256(prompt).hexdigest() != digest:
        raise ValueError('retrieval prompt does not match the requested record and variant')

    def verify_first(first):
        if first != answer:
            raise ValueError(f'retrieval slot={slot} variant={variant} expected={answer} got={first}')

    return verify_first


def check_retrieval(rows, slot, variant, digest, first):
    retrieval_verifier(rows, slot, variant, digest)(first)


def check_header(rows, stderr, first):
    pages = (rows + 15) // 16
    storage = pages * 83456 + ((4 * pages + 255) // 256) * 256
    # Replace the short probe's single page and table. Add selected scratch
    # and a separate FP32 score for every visible position beyond short mode.
    workspace = WORKSPACE - 83712 + storage + 16448 + 2048 * 4 + 4 + rows * 4
    layout = (f'resident_kv format=e4m3 scale=fp32 path=selected capacity={rows} '
              f'pages={pages} bytes={storage}\n').encode()
    if not stderr.startswith(layout + LAYOUT):
        raise ValueError('resident layout mismatch')
    return check_resident_header(stderr[len(layout):], workspace, first)


def check_capture(rows, status, stdout, stderr, *, verify_first=None):
    return check_capture_readers(rows, status, lambda: stdout, lambda: stderr,
                                 verify_first=verify_first)


def check_capture_readers(rows, status, read_stdout, read_stderr, *, verify_first=None):
    """Open each capture only when needed, after checking earlier evidence."""
    check_run(rows, status)
    tail = None

    def check_first(first):
        nonlocal tail
        # prefix.cu flushes the first ID, logs resident_first, then decodes
        # the second ID. A damaged second ID must not mask a stale echo.
        if verify_first is not None:
            verify_first(first)
        tail = check_header(rows, read_stderr(), first)

    ids = greedy_pair(read_stdout(), verify_first=check_first)
    check_audit_tail(tail, rows)
    return ids


def check_reset(rows, status, stdout, stderr, ids):
    """Use the validated greedy pair as the oracle across cancel and retry."""
    return check_reset_readers(rows, status, lambda: stdout, lambda: stderr, ids)


def check_reset_readers(rows, status, read_stdout, read_stderr, ids):
    check_step_readers(rows, status, read_stdout, read_stderr, ids, 'reset')


def check_step_readers(rows, status, read_stdout, read_stderr, ids, mode):
    check_run(rows, status)
    if not isinstance(ids, (tuple, list)) or len(ids) != 2:
        raise ValueError(f'invalid {mode} greedy ID pair')
    for index, token in enumerate(ids):
        if type(token) is not int or not 0 <= token < 262144:
            raise ValueError(f'invalid {mode} greedy ID index={index}')
    first, second = (str(token).encode() for token in ids)
    # All runs reserve the same capacity. Only a completed request writes
    # the first prediction back. The cancelled prefix starts a new history
    # on retry, so its triangular score count must be summed separately.
    done, cancel = (first, second, b'done'), (first, b'cancelled')
    if mode == 'reset':
        expected, lengths = cancel + done, (rows - 1, rows)
    elif mode == 'done':
        expected, lengths = done, (rows,)
    elif mode == 'cancel':
        expected, lengths = cancel, (rows - 1,)
    else:
        raise ValueError('unknown step mode')
    fields = read_stdout().split(b'\n', len(expected))
    expected += (b'',)
    for i, value in enumerate(expected):
        if i >= len(fields) or fields[i] != value:
            got = repr(fields[i][:24]) if i < len(fields) else 'missing'
            raise ValueError(f'{mode} output line={i + 1} expected={value!r} got={got}')
        if i + 1 == len(fields) < len(expected):
            raise ValueError(f'{mode} output line={i + 1} missing LF')
        if i == 0:
            # prefix.cu flushes the ID before logging resident_first. If both
            # repeat the same wrong ID, retain the actual prediction above.
            tail = check_header(rows, read_stderr(), ids[0])
    total = sum(lengths)
    scores = sum(8 * (n * (n + 1) // 2) for n in lengths)
    for record in (f'resident_selected rows {total} calls {8 * total}',
                   f'resident_index_ranked rows {total} scores {scores}',
                   f'resident_index_verified rows {total}'):
        line, lf, tail = tail.partition(b'\n')
        if line != record.encode():
            wanted = record.split(' ')
            fields = line.split(b' ', len(wanted))
            for pos, value in enumerate(wanted):
                if pos < len(fields) and fields[pos] == value.encode():
                    continue
                if value.isdigit():
                    got = repr(fields[pos][:24]) if pos < len(fields) else 'missing'
                    raise ValueError(f'{mode} {wanted[0]} {wanted[pos - 1]} expected={value} got={got}')
                break
            raise ValueError(f'malformed {mode} {wanted[0]}')
        if not lf:
            raise ValueError(f'missing LF after {mode} {record.split()[0]}')
    # Check the eight counters before any missing LF or trailing diagnostics.
    line, lf, tail = tail.partition(b'\n')
    if not line.startswith(b'resident_index_keys rows '):
        raise ValueError(f'malformed {mode} resident_index_keys')
    keys = line[len(b'resident_index_keys rows '):].split(b' ', 8)
    for slot in range(8):
        if slot >= len(keys) or keys[slot] != str(total).encode():
            got = repr(keys[slot][:24]) if slot < len(keys) else 'missing'
            raise ValueError(f'{mode} resident_index_keys slot={slot} expected={total} got={got}')
    if len(keys) != 8:
        raise ValueError(f'extra {mode} resident_index_keys')
    if not lf:
        raise ValueError(f'missing LF after {mode} resident_index_keys')
    if tail:
        raise ValueError(f'extra bytes after {mode} resident_index_keys')


class StoreOnce(argparse.Action):
    """A later option must never replace evidence from the first capture."""
    def __call__(self, parser, namespace, values, option_string=None):
        if self.dest in ('reset', 'single_step'):
            # Audit only the captures preceding the first repeated group.
            # Keep the duplicate diagnostic alongside any earlier failure.
            if namespace.duplicate_step:
                return
            if self.dest in namespace.step_order:
                namespace.duplicate_step = f'argument {option_string}: duplicate evidence for a single capture'
                return
            namespace.step_order += (self.dest,)
        elif getattr(namespace, self.dest) is not None:
            raise argparse.ArgumentError(self, 'duplicate evidence for a single capture')
        setattr(namespace, self.dest, values)


def parse_decimal(value):
    # int("0_1") silently treats a case label as slot 1. Exit codes share
    # this decimal syntax and may be negative for subprocess signals.
    if not re.fullmatch(r'[+-]?[0-9]+', value.strip()):
        raise ValueError
    return int(value)


def parse_exit(value):
    # Validate the pinned input before reporting a missing process status.
    try:
        return parse_decimal(value)
    except ValueError:
        raise ValueError(f'resident exit {value[:24]!r}') from None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(step_order=(), duplicate_step=None)
    parser.add_argument('rows', type=int)
    parser.add_argument('exit_code')
    parser.add_argument('stdout', type=Path)
    parser.add_argument('stderr', type=Path)
    parser.add_argument('--prompt', action=StoreOnce, type=Path, help='original --stdin-ids bytes')
    parser.add_argument('--prompt-sha256', action=StoreOnce, help='independently pinned input digest')
    parser.add_argument('--retrieval', action=StoreOnce, nargs=2, type=parse_decimal, metavar=('SLOT', 'VARIANT'),
                        help='verify the fixed prompt and answer for record 0..2 and rotation 0..1')
    parser.add_argument('--reset', action=StoreOnce, nargs=3, metavar=('EXIT_CODE', 'STDOUT', 'STDERR'),
                        help='compare the stepped cancel and retry with the greedy capture')
    parser.add_argument('--single-step', action=StoreOnce, nargs=6,
                        metavar=('DONE_EXIT', 'DONE_STDOUT', 'DONE_STDERR',
                                 'CANCEL_EXIT', 'CANCEL_STDOUT', 'CANCEL_STDERR'),
                        help='compare separate --stdin-prompt completion and cancellation with greedy')
    args = parser.parse_args()
    if (args.prompt is None) != (args.prompt_sha256 is None):
        parser.error('supply --prompt and --prompt-sha256 together')
    if args.retrieval and args.prompt is None:
        parser.error('--retrieval requires --prompt and --prompt-sha256')
    try:
        if args.prompt is not None:
            check_prompt(args.rows, args.prompt, args.prompt_sha256)
        verify_first = None
        if args.retrieval:
            verify_first = retrieval_verifier(args.rows, *args.retrieval, args.prompt_sha256)

        # Equal bytes are legal in separate captures. A rotating writer
        # can also leave different bytes in the same file between reads.
        sources = {}

        def read_capture(path, mode, channel):
            with Path(path).open('rb') as stream:
                stat = os.fstat(stream.fileno())
                source = stat.st_dev, stat.st_ino
                if source in sources:
                    raise ValueError(f'{mode} reused {sources[source]}')
                sources[source] = f'{mode} {channel}'
                return stream.read(STDOUT_LIMIT if channel == 'stdout' else -1)

        def readers(mode, output, log):
            return (lambda: read_capture(output, mode, 'stdout'),
                    lambda: read_capture(log, mode, 'stderr'))

        pair = check_capture_readers(args.rows, parse_exit(args.exit_code),
                                     *readers('greedy', args.stdout, args.stderr), verify_first=verify_first)
        for group in args.step_order:
            if group == 'reset':
                code, output, log = args.reset
                check_reset_readers(args.rows, parse_exit(code), *readers('reset', output, log), pair)
                continue
            for mode, capture in (('done', args.single_step[:3]), ('cancel', args.single_step[3:])):
                code, output, log = capture
                check_step_readers(args.rows, parse_exit(code), *readers(mode, output, log), pair, mode)
    except (ValueError, OSError) as exc:
        message = str(exc) or 'invalid greedy ID pair'
        if args.duplicate_step:
            message += f' ({args.duplicate_step})'
        parser.error(message)
    if args.duplicate_step:
        parser.error(args.duplicate_step)
    print(f'PASS selected capture rows={args.rows} ids={pair[0]},{pair[1]}')
    if args.prompt is not None:
        print(f'PASS prompt ids={args.rows - 1} sha256={args.prompt_sha256}')
    if args.retrieval:
        print(f'PASS retrieval slot={args.retrieval[0]} variant={args.retrieval[1]} first={pair[0]}')
    if args.reset:
        print(f'PASS selected reset rows={args.rows - 1}+{args.rows} scores={8 * args.rows**2}')
    if args.single_step:
        print(f'PASS selected single-step done={args.rows} cancelled={args.rows - 1}')
