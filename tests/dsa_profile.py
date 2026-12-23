"""Compare explicit DSA modes offline. This report does not grant acceptance.

python3 -B tests/dsa_profile.py RUNS.json [RUNS.json ...]

Each input holds an array of {sha, mode, phase, prompt, exit, stdout, stderr}
runs. Paths are relative to that file. The administrator supplies the build SHA, cold/warm
classification and optional measured gpu_util_pct and bandwidth_gb_s (GB/s).
For daily checks use one mode. For a comparison, each fixed prompt and
phase needs equal sample counts for the modes present across all inputs.
Keep the original launch, device, telemetry and weight receipts separately.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from decimal import Decimal, InvalidOperation, localcontext
from statistics import median

from eviction_report import audit_tail, greedy_pair
from resident_eviction import STDOUT_LIMIT, check_header, check_run


# Pin retrieval_prompt(count, slot, 0), including the final LF. Never derive the
# expected input from the files submitted with the performance measurements.
FIXED = {
    8190: ('3eed09252dacb18d6c4076324ef4cb8e3227c43739757cc3f874b5c9c5d69387',
           '000c76b0f1ff294824b52a299596684323dbccc86c77fc8aeef91587b29b4f16',
           '000ff5a22aeeb7877385ab84f27c2a751ec250a386163ee88b3b21839be766f3'),
    32766: ('45950b51d9df891bebf08f65b101a0020a23d714636dabc61079ff19cca956ee',
            '9320b2d227c07fc4e3ebd716aa1eb61c7afe2a69b0b4578411f63566f5c25fe6',
            '43cc06617c0a4f3033d4ff01464da24b0ed239ad85d9a1144a40e346e77ccdd6'),
    131070: ('9f10828c07901c694db8b19a2a6aed36a6a66e51ffcc5d3c81e573792cc49ec8',
             'a32d3f4ee630efa4887a538e05d18cb9b0675ea23a6883630dd003592ebe01a7',
             'e5460ea375ad01798ebe1345cd72be414b795af3971bf440a03a609b7c38da22'),
    262142: ('35886a00765ae69bbb2dd9cf174ba77b2a20c253334afff0f8386a6d79742856',
             '6434c296c11dde8b8c7db4a46d69a354376ead264a33c4b494c55f4ec1715105',
             'a5527869fdda54519d59f6e75c44bedf4d835b36f202f6c9742e71838686dc0b'),
}
PROMPTS = {digest: count for count, digests in FIXED.items() for digest in digests}
SLOTS = {digest: slot for digests in FIXED.values() for slot, digest in enumerate(digests)}
ANSWERS = (6309, 16080, 18677)
MODES = ('full', 'quick', 'native')
REQUIRED = {'sha', 'mode', 'phase', 'prompt', 'exit', 'stdout', 'stderr'}
TELEMETRY = ('gpu_util_pct', 'bandwidth_gb_s')
CLOCKS = ('load_ms', 'prefill_ms', 'decode_ms', 'reference_ms', 'verify_ms')
NUMBER = rb'([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)'


def counts(mode, rows):
    if mode == 'native':
        return 0, 0
    if mode == 'full':
        return 8 * rows, 8 * rows * (rows + 1) // 2
    # Zero-based key positions, with one score per visible prefix element.
    positions = {0, 1, 15, 16, 17, 44, 907, 908, 1023, 1024, 2047, 2048, 2049,
                 rows // 2, rows - 2, rows - 1, *range(0, rows, 4096)}
    return 8 * len(positions), 8 * sum(p + 1 for p in positions)


def timings(mode, rows, err, first):
    return _profile_timings(mode, rows, err, check_header(rows, err, first))


def _profile_timings(mode, rows, err, tail):
    selected, ranked, verified, keys = audit_tail(rows).splitlines(keepends=True)
    audited, scores = counts(mode, rows)
    prefix = (selected + (ranked if mode == 'full' else b'') +
              (verified if mode != 'native' else b'') + keys +
              f'resident_profile mode={mode} rows={rows} calls={8 * rows} '
              f'audited={audited} scores={scores}'.encode())
    if not tail.startswith(prefix):
        raise ValueError('wrong audit trail, mode or profile counters')
    record = re.fullmatch(b''.join(b' ' + k.encode() + b'=' + NUMBER for k in CLOCKS)
                          + b'\n', tail[len(prefix):])
    if not record:
        raise ValueError('invalid profile timings')
    # A nonzero native clock can underflow to zero, and distinct timestamps
    # can round to the same float. Check the recorded values before reporting.
    try:
        clocks = [Decimal(raw.decode('ascii')) for raw in record.groups()]
    except InvalidOperation as exc:
        raise ValueError('invalid profile timings') from exc
    sample = dict(zip(CLOCKS, map(float, clocks)))
    load, prefill, decode, _, _ = sample.values()
    _, prefill_clock, decode_clock, reference, verify = clocks
    # Verification overlaps inference and includes the final page check.
    # Reference is a subset of both, not another additive time interval.
    if (not all(map(math.isfinite, sample.values())) or min(load, prefill, decode) <= 0
            or reference > verify
            or (verify != 0 if mode == 'native' else sample['reference_ms'] <= 0)):
        raise ValueError('inconsistent profile clocks')
    with localcontext() as ctx:
        # Keep every digit from the least significant place to a possible carry.
        high = max(prefill_clock.adjusted(), decode_clock.adjusted())
        low = min(prefill_clock.as_tuple().exponent, decode_clock.as_tuple().exponent)
        ctx.prec = high - low + 2
        if reference > prefill_clock + decode_clock:
            raise ValueError('inconsistent profile clocks')
    ttft = load + prefill
    sample.update(ttft_ms=ttft, prefill_tok_s=(rows - 1) * 1000 / prefill,
                  decode_tok_s=1000 / decode)
    if not all(map(math.isfinite, sample.values())):
        raise ValueError('nonfinite profile result')
    # The original ready and first records use six significant digits.
    for field, value in ((b'load_ms', load), (b'elapsed_ms', ttft)):
        header = re.search(field + b'=' + NUMBER + b'\n', err[:len(err) - len(tail)])
        if Decimal(header[1].decode('ascii')) != Decimal(format(value, '.6g')):
            raise ValueError(f'inconsistent {field.decode()} in resident header')
    return sample


def read_capture_prefix(path, used, limit):
    """Read one overflow byte. The caller checks it in diagnostic order."""
    with path.open('rb') as stream:
        stat = os.fstat(stream.fileno())
        key = stat.st_dev, stat.st_ino
        if key in used:
            raise ValueError(f'reused capture {path}')
        used.add(key)
        return stream.read(limit + 1)


def summarize(mode, rows, samples):
    audited, scores = counts(mode, rows)
    result = dict(calls=8 * rows, audited=audited, scores=scores, median={})
    for key in (*CLOCKS, 'ttft_ms', 'prefill_tok_s', 'decode_tok_s', *TELEMETRY):
        values = [s[key] for s in samples if key in s]
        if key in TELEMETRY:
            result[key + '_samples'] = len(values)
        value = median(values) if values else None
        if value is not None and not math.isfinite(value):
            raise ValueError(f'nonfinite median for {key}')
        # All readings are nonnegative. With exactly half zeros the
        # midpoint includes a positive value, even if halving it underflows.
        if value == 0 and values.count(0) * 2 == len(values):
            raise ValueError(f'underflowed median for {key}')
        result['median'][key] = value
    return result


def read_run(run, root, used=None, *, prior_answers=None):
    """Check one capture before collecting a complete comparison."""
    if used is None:
        used = set()
    if (not isinstance(run, dict) or REQUIRED.difference(run)
            or run.keys() - REQUIRED - set(TELEMETRY)):
        raise ValueError('invalid run fields')
    mode, phase = run['mode'], run['phase']
    if mode not in MODES or phase not in ('cold', 'warm'):
        raise ValueError('invalid mode or phase')
    if not isinstance(run['sha'], str) or not re.fullmatch('[0-9a-f]{40}', run['sha']):
        raise ValueError('expected a full Git SHA')
    if not all(isinstance(run[k], str) for k in ('prompt', 'stdout', 'stderr')):
        raise ValueError('invalid capture path')
    with (root / run['prompt']).open('rb') as prompt:
        digest = hashlib.sha256(prompt.read(7 * 262142 + 1)).hexdigest()
    if digest not in PROMPTS:
        raise ValueError('unexpected input, expected fixed retrieval variant 0')
    rows = PROMPTS[digest] + 1
    check_run(rows, run['exit'])
    expected = ANSWERS[SLOTS[digest]]
    err = tail = None

    log = root / run['stderr']

    def verify_first(first):
        nonlocal err, tail
        if first != expected:
            raise ValueError(f'greedy output mismatch expected={expected} got={first}')
        # The resident process logs the first ID before decoding the second.
        err = read_capture_prefix(log, used, 65536)
        tail = check_header(rows, err, first)

    output = root / run['stdout']
    raw = read_capture_prefix(output, used, STDOUT_LIMIT)

    def verify_pair(pair):
        # Compare a complete second ID before diagnosing any trailing bytes.
        if prior_answers is not None and digest in prior_answers and prior_answers[digest] != pair:
            raise ValueError(f'greedy output mismatch {pair} expected={prior_answers[digest]}')

        if len(raw) > STDOUT_LIMIT:
            raise ValueError(f'oversized capture {output}')

    ids = greedy_pair(raw, verify_first=verify_first, verify_pair=verify_pair)
    if len(err) > 65536:
        raise ValueError(f'oversized capture {log}')
    sample = _profile_timings(mode, rows, err, tail)
    for key in TELEMETRY:
        if key in run:
            value = run[key]
            # Check the recorded decimal before rounding to the report's
            # numeric format. A nonzero reading must not become measured zero.
            if (type(value) not in (float, int, Decimal) or not math.isfinite(value)
                    or value < 0 or (key == 'gpu_util_pct' and value > 100)
                    or (value != 0 and float(value) == 0)):
                raise ValueError(f'invalid {key}')
            sample[key] = float(value) if isinstance(value, Decimal) else value
    return digest, ids, sample


def compare(runs, root):
    return compare_batches([(runs, root)])


def compare_batches(batches):
    sha = None
    used = set()
    answers = {}
    groups = {}
    modes = set()
    for batch, (runs, root) in enumerate(batches):
        if not isinstance(runs, list) or not runs:
            raise ValueError(f'batch[{batch}]: expected a nonempty array of runs')
        for i, run in enumerate(runs):
            try:
                if sha is not None and isinstance(run, dict) and run.get('sha') != sha:
                    raise ValueError('build SHA mismatch')
                digest, ids, sample = read_run(run, root, used, prior_answers=answers)
                if sha is None:
                    sha = run['sha']
                answers[digest] = ids
                modes.add(run['mode'])
                group = groups.setdefault((digest, run['phase']), {})
                group.setdefault(run['mode'], []).append(sample)
            except (OSError, ValueError, OverflowError) as exc:
                raise ValueError(f'batch[{batch}] run[{i}]: {exc}') from exc
    if not groups:
        raise ValueError('missing runs')
    report = []
    for (digest, phase), group in groups.items():
        n = PROMPTS[digest]
        sizes = {len(samples) for samples in group.values()}
        if group.keys() != modes or len(sizes) != 1:
            raise ValueError(f'unpaired modes for {n} slot={SLOTS[digest]} {phase}')
        report.append(dict(prompt_tokens=n, prompt_sha256=digest, phase=phase,
                           slot=SLOTS[digest], variant=0, ids=answers[digest], samples_per_mode=sizes.pop(),
                           modes={m: summarize(m, n + 1, samples) for m, samples in group.items()}))
    return dict(scope='offline single-sequence comparison only', acceptance=False,
                sha=sha, groups=report)


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate run field')
    return obj


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    args = parser.parse_args()
    try:
        batches = ((json.loads(path.read_bytes(), object_pairs_hook=unique_fields,
                               parse_float=Decimal), path.parent)
                   for path in args.runs)
        print(json.dumps(compare_batches(batches), allow_nan=False, indent=2))
    except (OSError, ValueError, RecursionError, InvalidOperation) as error:
        parser.error(str(error))
