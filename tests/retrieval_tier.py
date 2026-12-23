"""Freeze or audit one Nano retrieval tier offline, six cases by default.

Keep build, checkpoint and environment provenance with the original captures.
Only the raw inputs, answers and per-run resource counters are checked here.
Optionally audit a cancel and retry, or separate completion and cancellation
captures, against their original greedy pairs. Supply groups in capture order.
"""
import argparse
import os
from pathlib import Path

from resident_eviction import (STDOUT_LIMIT, check_capture_readers, check_prompt,
                               check_run, check_step_readers, parse_decimal)
from retrieval_fixture import retrieval_manifest


# Match the DSA profile reader. The fixed resident records fit in 1 KiB.
STDERR_LIMIT = 65536


def tier_manifest(count, minimal):
    # Only an explicit opt-in may omit the rotated versions. Never infer
    # the scope from which captures happen to be available.
    if type(minimal) is not bool:
        raise ValueError('expected a boolean minimal flag')
    return tuple(row for row in retrieval_manifest(count) if not minimal or row[1] == 0)


def check_tier(count, captures, *, reset=None, step=None, step_first=False, minimal=False):
    remaining = {(s, v): (digest, answer)
                 for s, v, digest, answer in tier_manifest(count, minimal)}
    verified = {}
    sources = {}
    oversized_log = False

    # Rotations share correct answers. Equal bytes are legitimate,
    # but the same physical capture cannot prove two executions.
    # Check the same open files we consume, even if a path rotates.
    def read_capture(case, path, limit=STDERR_LIMIT + 1):
        nonlocal oversized_log
        with path.open('rb') as stream:
            stat = os.fstat(stream.fileno())
            source = stat.st_dev, stat.st_ino
            if source in sources:
                raise ValueError(f'capture file reused from {sources[source]}')
            sources[source] = case
            data = stream.read(limit)
            # Parse the bounded prefix first so a large diagnostic tail
            # cannot hide an earlier bad ID, header or counter. Never pass
            # a truncated log even if that prefix ends on a valid record.
            if len(data) > STDERR_LIMIT:
                oversized_log = True
            return data

    for slot, variant, status, prompt, output, log in captures:
        case = (slot, variant)
        # Match retrieval_prompt before lookup: False and 0.0 alias the key 0.
        if type(slot) is not int or type(variant) is not int or case not in remaining:
            raise ValueError(f'unexpected or repeated record {case}')
        digest, answer = remaining.pop(case)
        try:
            check_prompt(count + 1, prompt, digest)

            def verify_first(first):
                if first != answer:
                    raise ValueError(f'expected={answer} got={first}')

            ids = check_capture_readers(count + 1, status, lambda: read_capture(case, output, STDOUT_LIMIT),
                                        lambda: read_capture(case, log), verify_first=verify_first)
            if oversized_log:
                raise ValueError('oversized resident log')
            verified[case] = digest, ids
        except (ValueError, OSError) as exc:
            raise ValueError(f'record {case}: {exc or "invalid capture"}') from exc
    if remaining:
        raise ValueError(f'missing records {sorted(remaining)}')

    def check_step(mode, slot, variant, status, prompt, output, log):
        case = (slot, variant)
        if type(slot) is not int or type(variant) is not int or case not in verified:
            raise ValueError(f'unexpected {mode} record {case}')
        # Do not reopen greedy outputs. Bind both IDs to the exact prompt
        # verified above, even if another case predicted the same color.
        digest, ids = verified[case]
        try:
            # A failed standalone step may leave no prompt capture. Keep
            # the original input-first order for greedy and --reset.
            if mode in ('done', 'cancel'):
                check_run(count + 1, status)
            check_prompt(count + 1, prompt, digest)
            check_step_readers(count + 1, status, lambda: read_capture(case, output, STDOUT_LIMIT),
                               lambda: read_capture(case, log), ids, mode)
            if oversized_log:
                raise ValueError('oversized resident log')
        except (ValueError, OSError) as exc:
            raise ValueError(f'{mode} record {case}: {exc}') from exc

    if reset is not None and not step_first:
        check_step('reset', *reset)
    if step is not None:
        slot, variant, done, cancel = step
        check_step('done', slot, variant, *done)
        check_step('cancel', slot, variant, *cancel)
    if reset is not None and step_first:
        check_step('reset', *reset)


def _cli_int(value, *, exit_code=False):
    try:
        return parse_decimal(value)
    except ValueError:
        # Leave rejection to check_tier and check_run in capture order.
        # The record tuple already quotes invalid coordinates, unlike EXIT.
        return repr(value[:24]) if exit_code else value[:24]


def _cli_run(fields):
    code, prompt, out, err = fields
    return (_cli_int(code, exit_code=True), Path(prompt), Path(out), Path(err))


def _cli_record(fields):
    return (_cli_int(fields[0]), _cli_int(fields[1]), *_cli_run(fields[2:]))


class _StepGroup(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        # Preserve the prefix before the first duplicate. An earlier failed
        # capture must be diagnosed before a repeated reset or step group.
        if namespace.duplicate_group:
            return
        if getattr(namespace, self.dest) is not None:
            namespace.duplicate_group = self.dest
            return
        if self.dest == 'step':
            namespace.step_first = namespace.reset is None
        setattr(namespace, self.dest, values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('count', type=int, choices=(8190, 32766, 131070, 262142))
    parser.add_argument('--minimal', action='store_true',
                        help='only the three first, middle and last queries with variant 0')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manifest', action='store_true', help='print expected inputs only')
    fields = ('SLOT', 'VARIANT', 'EXIT', 'PROMPT', 'STDOUT', 'STDERR')
    mode.add_argument('--capture', action='append', nargs=6, metavar=fields)
    parser.set_defaults(step_first=False, duplicate_group=None)
    parser.add_argument('--reset', action=_StepGroup, nargs=6, metavar=fields,
                        help='audit one --stdin-replay cancel and retry after all requested captures')
    step_fields = fields[:2] + tuple(f'{run}_{field}' for run in ('DONE', 'CANCEL') for field in fields[2:])
    parser.add_argument('--step', action=_StepGroup, nargs=10, metavar=step_fields,
                        help='audit separate --stdin-prompt completion and cancellation for one case')
    args = parser.parse_args()
    if args.manifest:
        if args.reset or args.step:
            parser.error(f'supply --{"reset" if args.reset else "step"} once with --capture only')
        for entry in tier_manifest(args.count, args.minimal):
            print(*entry)
    else:
        try:
            reset = _cli_record(args.reset) if args.reset else None
            step = None
            if args.step:
                slot, variant = map(_cli_int, args.step[:2])
                step = (slot, variant, _cli_run(args.step[2:6]), _cli_run(args.step[6:]))
            check_tier(args.count, map(_cli_record, args.capture), reset=reset,
                       step=step, step_first=args.step_first, minimal=args.minimal)
        except ValueError as exc:
            message = str(exc)
            if args.duplicate_group:
                message += f' (duplicate evidence for --{args.duplicate_group})'
            parser.error(message)
        if args.duplicate_group:
            parser.error(f'supply --{args.duplicate_group} once with --capture only')
        scope = 'cases=3 scope=minimal slots=0,1,2 variant=0' if args.minimal else 'cases=6'
        print(f'PASS retrieval inputs and answers count={args.count} {scope}')
        if reset:
            print(f'PASS retrieval reset slot={reset[0]} variant={reset[1]}')
        if step:
            print(f'PASS retrieval step slot={step[0]} variant={step[1]}')
