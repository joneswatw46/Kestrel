"""Check one complete kestrel-kv-gpu-test --benchmark stdout capture.

Events include dispatch gaps. Payload counts FP8 codes and FP32 scales only.
The complete page readback is outside the events. Neither size measures DRAM traffic.
Peak array sizes describe the source. Compiled sizes come from cudaFuncGetAttributes.
"""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import re
from statistics import median
import struct


REDUCTIONS = ('shared_tree', 'warp')
PEAK_COLUMNS = {'shared_tree': 256, 'warp': 8}
PLANES = {'full': 3, 'dense': 2}
PAYLOAD = {'full': 652, 'dense': 520}
PAIRS = 10
ROWS = 1024
PAGE_READBACK = 8 * 83456  # eight 16-token pages with all eight layers
PASS = 'PASS SM120 FP8 KV/DSA page bytes, rejection and retry'
NUMBER = r'([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)'


def sample(line, path, pair, order, reduction, size):
    prefix = (f'kv_write path={path} pair={pair} order={order} reduction={reduction} '
              f'warmup_pairs=2 rows={ROWS} payload_B_per_row={size} ')
    if not line.startswith(prefix):
        raise ValueError(f'expected {prefix!r}, got {line!r}')
    # Parse in emission order. A malformed or missing rate must not hide
    # an earlier event or latency discrepancy on the same launch.
    parts = line[len(prefix):].split(' ', 2)
    match = re.fullmatch(f'event_ms={NUMBER}', parts[0])
    if not match:
        raise ValueError(f'invalid event_ms: {line}')
    # Only the event enters the arithmetic. Both derived values must
    # exactly match the positive finite results below, in field order.
    event = float(match.group(1))
    if not 0 < event < math.inf:
        raise ValueError(f'invalid timing: {line}')

    # Nine significant digits round-trip the CUDA float. Reconstruct it
    # before evaluating the two double expressions in kv_gpu.cu.
    try:
        ms, = struct.unpack('f', struct.pack('f', event))
    except OverflowError as exc:
        raise ValueError(f'event outside float range: {line}') from exc
    if not 0 < ms < math.inf:
        raise ValueError(f'event outside float range: {line}')
    expected = (ms, ms * 1000 / ROWS, ROWS * size * 1000 / ms)
    # Compare the actual setprecision(9) fields. Parsing both sides as
    # binary64 would silently discard a corrupt decimal suffix.
    fields = ('event_ms', 'mean_us_per_row', 'payload_B_per_s')
    for i, (field, value) in enumerate(zip(fields, expected)):
        if i >= len(parts) or not parts[i].startswith(field + '='):
            raise ValueError(f'expected {field}: {line}')
        actual = parts[i][len(field) + 1:]
        if actual != f'{value:.9g}':
            raise ValueError(f'inconsistent event conversion: {field} expected {value:.9g}, '
                             f'got {actual} in {line}')
    return expected


def center_and_mad(values):
    center = median(values)
    return float(center), float(median(abs(value - center) for value in values))


def sqrt_ratio(ratio):
    """Retain extra precision in adjacent-pair roots through the MAD calculation."""
    n, d = math.isqrt(ratio.numerator), math.isqrt(ratio.denominator)
    if n * n == ratio.numerator and d * d == ratio.denominator:
        return Fraction(n, d)
    # A binary32 event ratio can be as small as 2**-277. Even there,
    # 512 fractional bits leave over 230 significant bits for subtracting
    # nearby roots. Avoid rounding the radicand to double before sqrt.
    unit = 1 << 512
    return Fraction(math.isqrt(ratio.numerator * unit * unit // ratio.denominator), unit)


def report_bytes(capture):
    # Preserve lone CRs and expose damaged bytes in their original record.
    # No field permits backslashes, so an escape can never validate. Strict
    # whole-file decoding would report a late encoding error before an
    # earlier resource or timing discrepancy.
    return report(capture.decode('utf-8', errors='backslashreplace'))


def report(stdout):
    # splitlines() also accepts vertical tabs and Unicode separators.
    # Only LF and CRLF delimit records in a benchmark stdout capture.
    text = stdout.replace('\r\n', '\n')
    samples = iter(text.removesuffix('\n').split('\n') if text else ())
    compiled = {}
    for reduction in REDUCTIONS:
        line = next(samples, '<end of capture>')
        parts = line.split(' ', 2)
        if parts[0] != f'reduction={reduction}':
            raise ValueError(f'missing {reduction} resource record: {line!r}')
        # cudaFuncAttributes::sharedSizeBytes is emitted as an unpadded
        # decimal size_t on the 64-bit benchmark host.
        compiled[reduction] = {}
        for i, path in enumerate(PAYLOAD, 1):
            prefix = f'{path}_static_shared_bytes='
            if i >= len(parts) or not parts[i].startswith(prefix):
                raise ValueError(f'expected {reduction} {path} resource bytes: {line!r}')
            value = parts[i][len(prefix):]
            if not re.fullmatch(r'0|[1-9][0-9]{0,19}', value) or int(value) >= 2**64:
                raise ValueError(f'invalid {reduction} {path} resource bytes: {value!r}')
            compiled[reduction][path] = int(value)
    # A missing launch displaces its successor (possibly the PASS line).
    # Check records in emission order before rejecting surplus samples.
    summary = {}
    for path, size in PAYLOAD.items():
        times = {name: [] for name in REDUCTIONS}
        first = {name: [] for name in REDUCTIONS}
        ratios = []
        for pair in range(PAIRS):
            for order in range(2):
                name = REDUCTIONS[(pair + order) % 2]
                times[name].append(sample(next(samples, '<end of capture>'), path, pair, order, name, size))
                if order == 0:
                    first[name].append(pair)
            # Preserve exact ratios of the reconstructed binary32 events
            # until both median and deviations have been evaluated.
            ratios.append(Fraction(times['shared_tree'][-1][0]) / Fraction(times['warp'][-1][0]))
        center, mad = center_and_mad(ratios)
        # A launch-order effect may be masked by the aggregate median.
        # Keep the numerator fixed even when warp runs first.
        by_order = {}
        for name, indices in first.items():
            group_center, group_mad = center_and_mad([ratios[i] for i in indices])
            by_order[name] = {'pair_indices': indices, 'median': group_center,
                              'median_absolute_deviation': group_mad}
        # Adjacent AB/BA pairs put each reduction first once. Their geometric
        # mean cancels a common multiplicative first-launch penalty within
        # that block. This diagnostic does not replace the raw paired median.
        # Combine the exact event ratios so equal products stay tied.
        balanced, order_ratios = [], []
        for i in range(0, PAIRS, 2):
            ab, ba = ratios[i:i+2]
            balanced.append(sqrt_ratio(ab * ba))
            # The first/second launch ratio reverses numerator on BA.
            order_ratios.append(sqrt_ratio(ab / ba))
        balanced_center, balanced_mad = center_and_mad(balanced)
        order_center, order_mad = center_and_mad(order_ratios)
        summary[path] = {
            'pairs': PAIRS, 'rows_per_sample': ROWS, 'payload_B_per_row': size,
            'payload_B_per_sample': size * ROWS,
            'untimed_page_readback_B_per_sample': PAGE_READBACK,
            'preserved_page_B_per_sample': PAGE_READBACK - size * ROWS,
            'compiled_static_shared_tree_minus_warp_B': compiled['shared_tree'][path] - compiled['warp'][path],
            'paired_speedup_shared_tree_ms_over_warp_ms': list(map(float, ratios)),
            # Count only matched launches. A single slow event can
            # overturn the aggregate even when nine pairs agree.
            'faster_reduction_pair_count': {
                'warp': sum(r > 1 for r in ratios),
                'shared_tree': sum(r < 1 for r in ratios),
                'tie': ratios.count(1.),
            },
            'median_paired_speedup_shared_tree_ms_over_warp_ms': center,
            'paired_speedup_median_absolute_deviation': mad,
            'paired_speedup_by_first_reduction': by_order,
            'adjacent_ab_ba_geometric_speedup': {
                'by_block': list(map(float, balanced)), 'median': balanced_center,
                'median_absolute_deviation': balanced_mad,
            },
            'adjacent_ab_ba_first_ms_over_second_ms': {
                'by_block': list(map(float, order_ratios)), 'median': order_center,
                'median_absolute_deviation': order_mad,
            },
        }
        # Every finite binary32 duration is an integer multiple of
        # 2**-149 ms. Keep sums in these units until the final division
        # so two rounded totals cannot hide a real throughput difference.
        units_per_ms = 2**149
        total_units = {}
        order_units = {}
        for name, values in times.items():
            # Equal work per event, different durations. Aggregate only
            # timed payload, excluding warmups and the page verification.
            event_units = [int(v[0] * units_per_ms) for v in values]
            total_units[name] = sum(event_units)
            order_units[name] = {
                leader: sum(event_units[i] for i in indices) for leader, indices in first.items()}
            total_bytes = len(values) * ROWS * size
            # Rounding the midpoint before subtracting it can bias the
            # latency MAD for widely separated event durations.
            latency, latency_mad = center_and_mad([
                Fraction(elapsed * 1000, ROWS * units_per_ms) for elapsed in event_units])
            throughput, throughput_mad = center_and_mad([
                Fraction(ROWS * size * 1000 * units_per_ms, elapsed) for elapsed in event_units])
            summary[path][name] = {
                'peak_array_B': PLANES[path] * PEAK_COLUMNS[name] * 4,
                'compiled_static_shared_B': compiled[name][path],
                'event_ms_by_pair': [v[0] for v in values],
                'payload_B_per_s_by_pair': [v[2] for v in values],
                'total_event_ms': total_units[name] / units_per_ms,
                'total_payload_B': total_bytes,
                'aggregate_payload_B_per_s': 1000 * total_bytes * units_per_ms / total_units[name],
                # Split both reductions on the same pair indices. A few
                # slow first launches may leave both speedup medians tied.
                'aggregate_payload_B_per_s_by_first_reduction': {
                    leader: 1000 * len(indices) * ROWS * size * units_per_ms /
                            order_units[name][leader]
                    for leader, indices in first.items()
                },
                'median_us_per_row': latency,
                'median_absolute_deviation_us_per_row': latency_mad,
                'median_payload_B_per_s': throughput,
                'median_absolute_deviation_payload_B_per_s': throughput_mad,
            }
        # Equal timed payload per reduction makes the ratio of total
        # elapsed times the aggregate warp / shared-tree throughput.
        summary[path]['aggregate_speedup_shared_tree_ms_over_warp_ms'] = (
            total_units['shared_tree'] / total_units['warp'])
        # Compare matching AB and BA subsets before any rounding of
        # payload rates. Opposite launch penalties can cancel overall.
        summary[path]['aggregate_speedup_by_first_reduction'] = {
            leader: order_units['shared_tree'][leader] / order_units['warp'][leader]
            for leader in first}
    end = next(samples, None)
    if end is None:
        raise ValueError('missing final PASS after dense launches')
    if end != PASS:
        raise ValueError(f'expected final PASS after dense launches, got {end!r}')
    extra = next(samples, None)
    if extra is not None:
        raise ValueError(f'unexpected record after final PASS: {extra!r}')
    return summary


def self_test():
    lines = ['reduction=shared_tree full_static_shared_bytes=3072 dense_static_shared_bytes=2048',
             'reduction=warp full_static_shared_bytes=96 dense_static_shared_bytes=64']
    biased = lines.copy()
    tied = lines.copy()
    asymmetric = lines.copy()
    early = lines.copy()
    reversing = lines.copy()
    exchanged = lines.copy()
    drifting = lines.copy()
    for path, size in [('full', 652), ('dense', 520)]:
        for pair in range(10):
            variants = [('shared_tree', pair + 1, 1), ('warp', 1 + pair % 2, 4)]
            if pair % 2:
                variants.reverse()
            for order, (name, full_ms, dense_ms) in enumerate(variants):
                ms, other = (full_ms, dense_ms) if path == 'full' else (dense_ms, full_ms)
                slow = (name == 'warp') == (path == 'full')
                usual, spike = (1, 100) if slow else (2, 1)
                block = pair // 2
                base = (2 + block if path == 'full' else 6 - block) if name == 'shared_tree' else 1
                first_ms = 4 if name == 'shared_tree' else 2**block
                for target, elapsed in [(lines, ms), (biased, 4 if order == 0 else 1), (tied, .125),
                                        (drifting, first_ms if order == 0 else 1),
                                        (exchanged, other),
                                        (asymmetric, spike if pair == 9 else usual),
                                        (early, spike if pair == 0 else usual),
                                        (reversing, base * (4 if order == block % 2 else 1))]:
                    target.append(f'kv_write path={path} pair={pair} order={order} reduction={name} '
                                  f'warmup_pairs=2 rows=1024 payload_B_per_row={size} event_ms={elapsed} '
                                  f'mean_us_per_row={elapsed / 1.024:.9g} '
                                  f'payload_B_per_s={size * 1024000 / elapsed:.9g}')
    lines.append(PASS)
    result = report('\n'.join(lines))
    for ending in ('\n', '\r\n'):
        capture = ending.join(lines)
        if report(capture) != result or report(capture + ending) != result:
            raise AssertionError('line endings changed benchmark results')
    full, dense = result['full'], result['dense']
    for path, name, elapsed, payload in [
            (full, 'shared_tree', list(range(1, 11)), 6676480),
            (full, 'warp', [1, 2] * 5, 6676480),
            (dense, 'shared_tree', [1] * 10, 5324800),
            (dense, 'warp', [4] * 10, 5324800)]:
        measured = path[name]
        if (measured['payload_B_per_s_by_pair'] != [payload * 100 / ms for ms in elapsed] or
                measured['total_event_ms'] != sum(elapsed) or
                measured['total_payload_B'] != payload or
                measured['aggregate_payload_B_per_s'] != payload * 1000 / sum(elapsed)):
            raise AssertionError(measured)
    # Preserve compiler differences, including a tie or an increase. A
    # resource record alone cannot qualify the alternate implementation.
    changed = [lines[0].replace('3072', '3200'), lines[1].replace('96', '3200').replace('64', '2080')]
    padded = report('\n'.join(changed + lines[2:]))
    for path, peaks, sizes, delta in [('full', [3072, 96], [3200, 3200], 0),
                                     ('dense', [2048, 64], [2048, 2080], -32)]:
        values = padded[path]
        if ([values[r]['peak_array_B'] for r in REDUCTIONS] != peaks or
                [values[r]['compiled_static_shared_B'] for r in REDUCTIONS] != sizes or
                values['compiled_static_shared_tree_minus_warp_B'] != delta):
            raise AssertionError(values)
    # Parser boundary only. Adjacent size_t values at the upper limit
    # round to a tie in binary64. Retain the signed one-byte differences.
    limit = 2**64 - 1
    adjacent_sizes = [
        f'reduction=shared_tree full_static_shared_bytes={limit - 1} dense_static_shared_bytes={limit}',
        f'reduction=warp full_static_shared_bytes={limit} dense_static_shared_bytes={limit - 1}']
    wide = report('\n'.join(adjacent_sizes + lines[2:]))
    for path, delta in [('full', -1), ('dense', 1)]:
        if wide[path]['compiled_static_shared_tree_minus_warp_B'] != delta:
            raise AssertionError(wide[path])
    if (full['payload_B_per_sample'] != 667648 or dense['payload_B_per_sample'] != 532480 or
            full['preserved_page_B_per_sample'] != 0 or dense['preserved_page_B_per_sample'] != 135168 or
            any(v['untimed_page_readback_B_per_sample'] != 667648 for v in (full, dense))):
        raise AssertionError(result)
    # Derive bytes independently from the FP8 K/V and DSA vectors plus
    # their FP32 scales. Dense leaves DSA intact but still reads it back.
    kv, dsa = 2 * (256 + 4), 128 + 4
    for path, written, preserved in [(full, kv + dsa, 0), (dense, kv, dsa)]:
        rows = path['rows_per_sample']
        readback = path['untimed_page_readback_B_per_sample']
        if (rows != 8 * 16 * 8 or path['payload_B_per_row'] != written or
                rows * written != path['payload_B_per_sample'] or
                rows * preserved != path['preserved_page_B_per_sample'] or
                rows * (written + preserved) != readback):
            raise AssertionError(path)
        for name in REDUCTIONS:
            samples = len(path[name]['event_ms_by_pair'])
            if (samples != path['pairs'] or
                    path[name]['total_payload_B'] + samples * rows * preserved != samples * readback):
                raise AssertionError(path[name])
    if (full['shared_tree']['event_ms_by_pair'] != list(range(1, 11)) or
            full['warp']['event_ms_by_pair'] != [1, 2] * 5 or
            full['paired_speedup_shared_tree_ms_over_warp_ms'] != [1, 1, 3, 2, 5, 3, 7, 4, 9, 5] or
            full['paired_speedup_median_absolute_deviation'] != 1.5 or
            dense['paired_speedup_median_absolute_deviation'] != 0):
        raise AssertionError(result)
    by_order = 'paired_speedup_by_first_reduction'
    rate_by_order = 'aggregate_payload_B_per_s_by_first_reduction'
    wins = 'faster_reduction_pair_count'
    if (full[wins] != {'shared_tree': 0, 'warp': 8, 'tie': 2} or
            dense[wins] != {'shared_tree': 10, 'warp': 0, 'tie': 0}):
        raise AssertionError(result)
    for name, indices, center, mad in [('shared_tree', [0, 2, 4, 6, 8], 5, 2),
                                       ('warp', [1, 3, 5, 7, 9], 3, 1)]:
        for path, value, deviation in [(full, center, mad), (dense, .25, 0)]:
            if path[by_order][name] != {'pair_indices': indices, 'median': value,
                                        'median_absolute_deviation': deviation}:
                raise AssertionError(path[by_order])
    key = 'median_paired_speedup_shared_tree_ms_over_warp_ms'
    aggregate_key = 'aggregate_speedup_shared_tree_ms_over_warp_ms'
    aggregate_by_order = 'aggregate_speedup_by_first_reduction'
    if (full[aggregate_by_order] != {'shared_tree': 5., 'warp': 3.} or
            dense[aggregate_by_order] != {'shared_tree': .25, 'warp': .25}):
        raise AssertionError(result)
    # Five 1/2 and five 1/3 speedups have exact center 5/12 and
    # absolute deviations 1/12. Rounding 1/3 first changes both.
    halves = tied.copy()
    for i in range(2, len(halves)):
        size = 652 if i < 22 else 520
        ms = 1 if 'reduction=shared_tree' in halves[i] else 2 + (i // 2) % 2
        halves[i] = halves[i].split('event_ms=')[0] + (
            f'event_ms={ms} mean_us_per_row={ms * 1000 / 1024:.9g} '
            f'payload_B_per_s={size * 1024000 / ms:.9g}')
    for stats in report('\n'.join(halves + [PASS])).values():
        if (stats[key] != 5 / 12 or stats['paired_speedup_median_absolute_deviation'] != 1 / 12 or
                stats['paired_speedup_shared_tree_ms_over_warp_ms'] != [1 / 3, .5] * 5):
            raise AssertionError((stats[key], stats['paired_speedup_median_absolute_deviation']))
        # Warp takes 2 or 3 ms for the same payload. Its rates have
        # the same 5/12 and 1/12 factors, each rounded only at output.
        payload = stats['payload_B_per_sample'] * 1000
        warp = stats['warp']
        if (warp['median_payload_B_per_s'] != payload * 5 / 12 or
                warp['median_absolute_deviation_payload_B_per_s'] != payload / 12):
            raise AssertionError((payload, warp['median_payload_B_per_s'],
                                  warp['median_absolute_deviation_payload_B_per_s']))
    # One long outlier reverses the winner by total throughput, but not by
    # median paired speedup. Reverse the reductions on dense as a sign check.
    skewed = report('\n'.join(asymmetric + [PASS]))
    # Move the spike from the final BA to the first AB. The affected
    # order group's median stays fixed even as its aggregate reverses.
    leading = report('\n'.join(early + [PASS]))
    both = early.copy()
    for end in (2 + 2 * PAIRS, len(both)):
        both[end-2:end] = asymmetric[end-2:end]
    double_spike = report('\n'.join(both + [PASS]))
    for path, usual, reversed_ratio in (('full', 2., 9 / 104), ('dense', .5, 104 / 9)):
        # In each affected group, four pairs of 2:1 and one of 1:100
        # still have median 2 but total times 9:104. Dense is reciprocal.
        for reports, affected in ((leading, ('shared_tree',)), (skewed, ('warp',)),
                                  (double_spike, REDUCTIONS)):
            stats = reports[path]
            for leader in REDUCTIONS:
                expected = reversed_ratio if leader in affected else usual
                group = stats[by_order][leader]
                if (group['median'] != usual or group['median_absolute_deviation'] != 0 or
                        stats[aggregate_by_order][leader] != expected):
                    raise AssertionError((path, leader, affected, group, stats[aggregate_by_order]))
        if double_spike[path][aggregate_key] != reversed_ratio or double_spike[path][key] != usual:
            raise AssertionError(double_spike[path])
    diagnostic = 'adjacent_ab_ba_geometric_speedup'
    # Only the event sequences move. The destination still writes its
    # own payload, so its throughput must reflect the new durations.
    swapped = report('\n'.join(exchanged + [PASS]))
    for path, source in (('full', dense), ('dense', full)):
        stats = swapped[path]
        for field in (key, aggregate_key, aggregate_by_order, by_order, diagnostic,
                      'paired_speedup_median_absolute_deviation'):
            if stats[field] != source[field]:
                raise AssertionError((path, field, stats[field]))
        for name in REDUCTIONS:
            got, original = stats[name], source[name]
            payload = result[path][name]['total_payload_B']
            if (got['event_ms_by_pair'] != original['event_ms_by_pair'] or
                    got['median_us_per_row'] != original['median_us_per_row'] or
                    got['aggregate_payload_B_per_s'] != payload * 1000 / original['total_event_ms']):
                raise AssertionError(got)
    for path, typical, outlier, aggregate in [('full', 2, .01, 19 / 109),
                                              ('dense', .5, 100, 109 / 19)]:
        for stats, index in ((skewed[path], -1), (leading[path], 0)):
            warp = 9 if path == 'full' else 1
            if stats[wins] != {'shared_tree': 10 - warp, 'warp': warp, 'tie': 0}:
                raise AssertionError(stats[wins])
            ratios, blocks = [typical] * 10, [typical] * 5
            ratios[index], blocks[index] = outlier, math.sqrt(typical * outlier)
            rate = 'aggregate_payload_B_per_s'
            if (stats['paired_speedup_shared_tree_ms_over_warp_ms'] != ratios or
                    stats[diagnostic]['by_block'] != blocks or stats[key] != typical or
                    stats[aggregate_key] != aggregate or
                    not math.isclose(stats['warp'][rate] / stats['shared_tree'][rate], aggregate,
                                     rel_tol=1e-15)):
                raise AssertionError(stats)
    # Identical elapsed times imply equal reduction rates within each
    # path, yet the two paths still have different useful byte counts.
    equal = report('\n'.join(tied + [PASS]))
    for name, rate in [('full', 5341184000), ('dense', 4259840000)]:
        stats = equal[name]
        if stats[wins] != {'shared_tree': 0, 'warp': 0, 'tie': 10}:
            raise AssertionError(stats[wins])
        if (stats[key] != 1 or stats['paired_speedup_median_absolute_deviation'] != 0 or
                stats['paired_speedup_shared_tree_ms_over_warp_ms'] != [1.] * 10 or
                stats[diagnostic] != {'by_block': [1.] * 5, 'median': 1., 'median_absolute_deviation': 0.}):
            raise AssertionError(stats)
        for reduction in REDUCTIONS:
            group = stats[by_order][reduction]
            if (group['median'] != 1 or group['median_absolute_deviation'] != 0 or
                    stats[reduction]['median_payload_B_per_s'] != rate or
                    stats[reduction]['aggregate_payload_B_per_s'] != rate):
                raise AssertionError(stats)
    # Compare full and dense with exactly equal useful rates.
    # Only writes scale with payload: both paths read the same page
    # outside the timer, so charging the readback breaks this equality.
    proportional = tied.copy()
    for i in range(2, len(proportional)):
        units = 163 if i < 22 else 130  # 652 / 4 and 520 / 4
        ms = units / 1024
        proportional[i] = proportional[i].split('event_ms=')[0] + (
            f'event_ms={ms:.9g} mean_us_per_row={ms * 1000 / 1024:.9g} payload_B_per_s=4.194304e+09')
    same_rate = report('\n'.join(proportional + [PASS]))
    for reduction in REDUCTIONS:
        for path, units in (('full', 163), ('dense', 130)):
            measured = same_rate[path][reduction]
            if (measured['aggregate_payload_B_per_s'] != 4194304000 or
                    measured['median_payload_B_per_s'] != 4194304000 or
                    measured['total_event_ms'] != 10 * units / 1024):
                raise AssertionError(measured)
    # Move a single delay across all 40 timed launches. It can leave
    # both order medians unchanged. Only one five-pair payload rate
    # should change; the other path must remain byte-for-byte identical.
    for i in range(2, len(tied)):
        delayed = tied.copy()
        delayed[i] = biased[i]
        measured = report('\n'.join(delayed + [PASS]))
        path, other = ('full', 'dense') if i < 22 else ('dense', 'full')
        pair, order = divmod((i - 2) % 20, 2)
        leader = REDUCTIONS[pair % 2]
        name = REDUCTIONS[(pair + order) % 2]
        ms = 4 if order == 0 else 1
        payload = 667648000 if path == 'full' else 532480000
        if measured[other] != equal[other] or measured[path][by_order] != equal[path][by_order]:
            raise AssertionError(('unexpected paired change', path, pair, order))
        speedups = {'shared_tree': 1., 'warp': 1.}
        ratio = (ms + 4 * .125) / (5 * .125)
        speedups[leader] = ratio if name == 'shared_tree' else 1 / ratio
        if measured[path][aggregate_by_order] != speedups:
            raise AssertionError((path, pair, order, speedups))
        for reduction in REDUCTIONS:
            rates = dict(equal[path][reduction][rate_by_order])
            if reduction == name:
                rates[leader] = 5 * payload / (ms + 4 * .125)
            if measured[path][reduction][rate_by_order] != rates:
                raise AssertionError((path, pair, order, reduction, rates))
    # Five events at each duration put the two middle samples 100x
    # apart. Median throughput is not throughput at the median time.
    separated = tied.copy()
    for i in range(2, len(separated)):
        path = 'full' if i < 2 + 2 * PAIRS else 'dense'
        if (i % 2 == 0) == (path == 'full'):
            rate = 53411840 if path == 'full' else 42598400
            separated[i] = separated[i].split('event_ms=')[0] + (
                f'event_ms=12.5 mean_us_per_row=12.2070312 payload_B_per_s={rate}')
    for path, stats in report('\n'.join(separated + [PASS])).items():
        payload = 667648000 if path == 'full' else 532480000
        speedups = {'shared_tree': 100., 'warp': .01} if path == 'full' else {
            'shared_tree': .01, 'warp': 100.}
        if stats[aggregate_by_order] != speedups:
            raise AssertionError((path, stats[aggregate_by_order]))
        for name in REDUCTIONS:
            values = stats[name]
            # Each reduction leads on exactly five pairs. Changing the
            # path swaps the order penalty without changing total time.
            first, second = (12.5, .125) if path == 'full' else (.125, 12.5)
            rates = {leader: payload / (first if leader == name else second)
                     for leader in REDUCTIONS}
            if values[rate_by_order] != rates:
                raise AssertionError((path, name, values[rate_by_order], rates))
            if (values['median_us_per_row'] != 6.3125 * 1000 / 1024 or
                    values['median_absolute_deviation_us_per_row'] != 6.1875 * 1000 / 1024 or
                    values['median_absolute_deviation_payload_B_per_s'] != (payload * 8 - payload / 12.5) / 2 or
                    values['median_payload_B_per_s'] != (payload * 8 + payload / 12.5) / 2 or
                    values['aggregate_payload_B_per_s'] != payload / 6.3125):
                raise AssertionError(values)
        if (stats[key] != (100 + .01) / 2 or stats[aggregate_key] != 1 or
                stats[diagnostic]['by_block'] != [1.] * 5):
            raise AssertionError(stats)
    # Delay just the first launch of one AB and one BA by the same
    # factor (4 / .125). They cancel only inside the same balanced block.
    for partner in (1, 9):
        opposite = tied.copy()
        for start in (2, 2 + 2 * PAIRS):
            for i in (start, start + 2 * partner):
                opposite[i] = biased[i]
        ratios, blocks = [1.] * PAIRS, [1.] * (PAIRS // 2)
        ratios[0], ratios[partner] = 32., 1 / 32
        if partner == 9:
            blocks[0], blocks[-1] = math.sqrt(32), math.sqrt(1 / 32)
        for path, stats in report('\n'.join(opposite + [PASS])).items():
            payload = 667648000 if path == 'full' else 532480000
            for name in REDUCTIONS:
                rates = {leader: payload * 5 / (4 + 4 * .125 if leader == name else 5 * .125)
                         for leader in REDUCTIONS}
                if stats[name][rate_by_order] != rates:
                    raise AssertionError((path, name, partner, stats[name][rate_by_order], rates))
            if (stats['paired_speedup_shared_tree_ms_over_warp_ms'] != ratios or
                    stats[diagnostic]['by_block'] != blocks or
                    stats[aggregate_key] != 1 or
                    stats[aggregate_by_order] != {'shared_tree': 36 / 5, 'warp': 5 / 36} or
                    stats[key] != 1 or stats['paired_speedup_median_absolute_deviation'] != 0 or
                    stats[by_order] != equal[path][by_order] or
                    any(stats[name]['total_event_ms'] != 4 + 9 * .125 for name in REDUCTIONS)):
                raise AssertionError(stats)
    # A tie on only one path must leave every statistic on the other
    # path intact, even when the outlier reverses total throughput.
    split = len(REDUCTIONS) + 2 * PAIRS
    for left, right, expected in (
            (tied, asymmetric, {'full': equal['full'], 'dense': skewed['dense']}),
            (asymmetric, tied, {'full': skewed['full'], 'dense': equal['dense']})):
        combined = report('\n'.join(left[:split] + right[split:] + [PASS]))
        if combined != expected:
            raise AssertionError(combined)
    # Exchange AB with BA inside every adjacent block, keeping the
    # durations attached to their original reduction. Totals and
    # balanced speedups must survive while launch-order groups swap.
    crossed = drifting.copy()
    for i in range(2, len(crossed)):
        other = 2 + ((i - 2) ^ 3)  # [tree, warp, warp, tree] in reverse
        crossed[i] = drifting[i].split('event_ms=')[0] + 'event_ms=' + drifting[other].split('event_ms=')[1]
    original = report('\n'.join(drifting + [PASS]))
    # Exchange just one AB/BA block on one path. Both paths initially
    # have identical speedups, so swapping all blocks on both would
    # miss a report that reused the other path's order-group totals.
    for path, other, start in (('full', 'dense', 2), ('dense', 'full', split)):
        for block in range(5):
            offset = start + 4 * block
            partial = drifting.copy()
            partial[offset:offset+4] = crossed[offset:offset+4]
            measured = report('\n'.join(partial + [PASS]))
            stats = measured[path]
            # AB replaces tree/warp 4:1 by 1:2**block. BA reverses it.
            expected = {'shared_tree': 17 / (4 + 2**block), 'warp': 8 / (32 - 2**block)}
            if (measured[other] != original[other] or stats[aggregate_by_order] != expected or
                    any(stats[field] != original[path][field]
                        for field in (aggregate_key, key, wins, diagnostic))):
                raise AssertionError((path, block, stats[aggregate_by_order], expected))
    for path, stats in report('\n'.join(crossed + [PASS])).items():
        baseline = original[path]
        for field in (aggregate_key, key, wins, diagnostic):
            if stats[field] != baseline[field]:
                raise AssertionError(('order affected reduction result', path, field))
        # In the original AB groups the tree takes 5 * 4 ms against
        # 5 * 1 ms. In BA the warp takes 1+2+4+8+16 against 5 * 1.
        if (baseline[aggregate_by_order] != {'shared_tree': 4., 'warp': 5 / 31} or
                stats[aggregate_by_order] != {'shared_tree': 5 / 31, 'warp': 4.}):
            raise AssertionError(('order speedups did not swap', path, stats[aggregate_by_order]))
        for name in REDUCTIONS:
            rates = baseline[name][rate_by_order]
            if (stats[name][rate_by_order] != {'shared_tree': rates['warp'], 'warp': rates['shared_tree']} or
                    stats[name]['aggregate_payload_B_per_s'] != baseline[name]['aggregate_payload_B_per_s']):
                raise AssertionError(('order affected total payload rate', path, name))
    if (full[diagnostic]['by_block'] != [math.sqrt(x) for x in (1, 6, 15, 28, 45)] or
            dense[diagnostic]['median'] != .25):
        raise AssertionError(result)
    # Equal kernels with a 4x first-launch penalty give 4 and 1/4. The
    # arithmetic median of those ten ratios would suggest a false speedup.
    order_key = 'adjacent_ab_ba_first_ms_over_second_ms'
    # Keep both kernels' duration distributions identical even within
    # each launch order. Swapping only two warp timings breaks two ties
    # without moving either throughput aggregate or the paired median.
    aligned = lines.copy()
    for pair in range(PAIRS):
        tree = 2 + 2 * pair + pair % 2
        warp = 2 + 2 * pair + 1 - pair % 2
        aligned[warp] = aligned[warp].split('event_ms=')[0] + 'event_ms=' + lines[tree].split('event_ms=')[1]
    for i, j in ((0, 8), (1, 9)):
        shifted = aligned.copy()
        for a, b in ((i, j), (j, i)):
            x, y = (2 + 2 * p + 1 - p % 2 for p in (a, b))
            shifted[x] = aligned[x].split('event_ms=')[0] + 'event_ms=' + aligned[y].split('event_ms=')[1]
        stats = report('\n'.join(shifted))['full']
        expected = [1.] * PAIRS
        expected[i], expected[j] = (i + 1) / (j + 1), (j + 1) / (i + 1)
        if (stats[aggregate_by_order] != dict.fromkeys(REDUCTIONS, 1.) or stats[key] != 1. or
                stats['paired_speedup_shared_tree_ms_over_warp_ms'] != expected or
                stats[wins] != {'shared_tree': 1, 'warp': 1, 'tie': 8}):
            raise AssertionError(('lost within-order pairing', i, j, stats))
    for path in report('\n'.join(biased + [PASS])).values():
        if path[order_key] != {'by_block': [4.] * 5, 'median': 4., 'median_absolute_deviation': 0.}:
            raise AssertionError(path)
        if (path[key] != 2.125 or path[diagnostic] != {
                'by_block': [1.] * 5, 'median': 1., 'median_absolute_deviation': 0.}):
            raise AssertionError(path)
    # With 11 and 3 ms, multiplying separately rounded reciprocal
    # ratios yields a false sub-unit speedup for two identical kernels.
    symmetric = tied.copy()
    for i in range(2, len(symmetric)):
        ms = 11 if i % 2 == 0 else 3
        size = 652 if i < 22 else 520
        symmetric[i] = symmetric[i].split('event_ms=')[0] + (
            f'event_ms={ms} mean_us_per_row={ms * 1000 / 1024:.9g} '
            f'payload_B_per_s={size * 1024000 / ms:.9g}')
    for stats in report('\n'.join(symmetric + [PASS])).values():
        if (stats[diagnostic]['by_block'] != [1.] * 5 or
                stats[order_key]['by_block'] != [11 / 3] * 5):
            raise AssertionError((stats[diagnostic], stats[order_key]))
    # sqrt(9/49) rounds one ulp high if 9/49 is rounded first.
    # On full, both reductions have a fixed 3:7 time ratio. Dense
    # instead has the same ratio between first and second launches.
    exact_root = tied.copy()
    for i in range(2, len(exact_root)):
        full_path = i < 22
        short = 'reduction=shared_tree' in exact_root[i] if full_path else i % 2 == 0
        size, ms = (652 if full_path else 520), (3 if short else 7)
        exact_root[i] = exact_root[i].split('event_ms=')[0] + (
            f'event_ms={ms} mean_us_per_row={ms * 1000 / 1024:.9g} '
            f'payload_B_per_s={size * 1024000 / ms:.9g}')
    exact = report('\n'.join(exact_root + [PASS]))
    for path, field in (('full', diagnostic), ('dense', order_key)):
        expected = {'by_block': [3 / 7] * 5, 'median': 3 / 7, 'median_absolute_deviation': 0.}
        if exact[path][field] != expected:
            raise AssertionError((path, field, exact[path][field]))
    # sqrt(1/7) rounds one ulp low if 1/7 is rounded first. Verify
    # the expected double independently against its two exact midpoints.
    root = 0.37796447300922725
    below = (Fraction(root) + Fraction(math.nextafter(root, 0))) / 2
    above = (Fraction(root) + Fraction(math.nextafter(root, 1))) / 2
    if not below**2 < Fraction(1, 7) < above**2 or float(sqrt_ratio(Fraction(1, 7))) != root:
        raise AssertionError('double rounding in adjacent-pair geometric mean')
    # The two nearest blocks to 3/7 are 1/2. Rounding before subtracting
    # would move the MAD from 1/14 to 0.07142857142857145.
    uneven_roots = tied.copy()
    for i in range(2, len(uneven_roots)):
        full_path = i < 22
        short = 'reduction=shared_tree' in uneven_roots[i] if full_path else i % 2 == 0
        block = ((i - 2) % 20) // 4
        ms = ([1, 1, 1, 1, 3] if short else [3, 2, 3, 2, 7])[block]
        size = 652 if full_path else 520
        uneven_roots[i] = uneven_roots[i].split('event_ms=')[0] + (
            f'event_ms={ms} mean_us_per_row={ms * 1000 / 1024:.9g} '
            f'payload_B_per_s={size * 1024000 / ms:.9g}')
    uneven_stats = report('\n'.join(uneven_roots + [PASS]))
    for path, field in (('full', diagnostic), ('dense', order_key)):
        if uneven_stats[path][field] != {'by_block': [1 / 3, .5, 1 / 3, .5, 3 / 7], 'median': 3 / 7,
                                         'median_absolute_deviation': 1 / 14}:
            raise AssertionError((path, field, uneven_stats[path][field]))
    # Only the warp-first penalty drifts: 1, 2, 4, 8, 16. Unequal
    # penalties must leave a residual in the adjacent AB/BA ratios.
    for stats in original.values():
        orders = stats[by_order]
        if stats[order_key]['by_block'] != [math.sqrt(x) for x in (4, 8, 16, 32, 64)]:
            raise AssertionError(stats)
        if (orders['shared_tree']['median_absolute_deviation'] != 0 or
                orders['warp']['median'] != .25 or orders['warp']['median_absolute_deviation'] != .1875 or
                stats[diagnostic]['by_block'] != [2., math.sqrt(2.), 1., math.sqrt(.5), .5]):
            raise AssertionError(stats)
    # Move the penalty from first to second launch on alternate blocks.
    # Local balancing must preserve the trend even as the bias reverses.
    trends = report('\n'.join(reversing + [PASS]))
    for path, blocks in [('full', [2, 3, 4, 5, 6]), ('dense', [6, 5, 4, 3, 2])]:
        stats = trends[path]
        if stats[order_key] != {'by_block': [4., .25, 4., .25, 4.], 'median': 4.,
                                'median_absolute_deviation': 0.}:
            raise AssertionError(stats)
        if (stats[diagnostic] != {'by_block': blocks, 'median': 4, 'median_absolute_deviation': 1} or
                stats[by_order]['shared_tree']['median'] != 8 or stats[by_order]['warp']['median'] != 1.5):
            raise AssertionError(stats)
    if (result['full'][key] != 3.5 or result['dense'][key] != .25 or
            result['dense']['warp']['median_payload_B_per_s'] != 133120000 or
            result['full']['shared_tree']['median_us_per_row'] != 5.37109375):
        raise AssertionError(result)

    # Printed 0.1f differs from the binary event enough to affect the
    # last digit of both recomputed values.
    fractional = lines[2].split('event_ms=')[0] + (
        'event_ms=0.100000001 mean_us_per_row=0.0976562515 payload_B_per_s=6.6764799e+09')
    report('\n'.join(lines[:2] + [fractional] + lines[3:]))
    # Pair adjacent FP32 events. Reusing the printed decimal as a double
    # after validation would change the ratio, timed totals and payload rate.
    adjacent = lines[3].split('event_ms=')[0] + (
        'event_ms=0.100000009 mean_us_per_row=0.0976562587 payload_B_per_s=6.6764794e+09')
    precise = report('\n'.join(lines[:2] + [fractional, adjacent] + lines[4:]))['full']
    a, b = 13421773 / 2**27, 13421774 / 2**27
    if precise['paired_speedup_shared_tree_ms_over_warp_ms'][0] != a / b:
        raise AssertionError(precise)
    # Put the same one-ulp delay on the second launch of AB and BA.
    # Both reductions then spend exactly the same total time, but two
    # pairs genuinely differ and the local order effect must survive.
    neighbor = tied.copy()
    for i, source in enumerate((fractional, adjacent, fractional, adjacent), 2):
        neighbor[i] = neighbor[i].split('event_ms=')[0] + 'event_ms=' + source.split('event_ms=')[1]
    observed = report('\n'.join(neighbor + [PASS]))
    close = observed['full']
    if (close[wins] != {'shared_tree': 1, 'warp': 1, 'tie': 8} or
            close[aggregate_key] != 1 or close[diagnostic]['by_block'] != [1.] * 5 or
            close[order_key]['by_block'] != [a / b, 1., 1., 1., 1.] or
            observed['dense'] != equal['dense']):
        raise AssertionError(observed)
    # Around 0.1 ms, the printed first launches sum to 0.200000017,
    # while the seconds sum to 0.200000018. The two FP32 sums are
    # identical. Reusing decimals would give AB and BA opposite winners.
    rounding = tied.copy()
    for start, payload in ((2, 667648000), (22, 532480000)):
        for offset, elapsed in enumerate((a, b, a, b, b + (b-a), b, b + (b-a), b)):
            i = start + offset
            rounding[i] = rounding[i].split('event_ms=')[0] + (
                f'event_ms={elapsed:.9g} mean_us_per_row={elapsed * 1000 / 1024:.9g} '
                f'payload_B_per_s={payload / elapsed:.9g}')
    for path, stats in report('\n'.join(rounding + [PASS])).items():
        payload = 667648000 if path == 'full' else 532480000
        rate = 5 * payload / (2 * b + 3 * .125)
        if stats[wins] != {'shared_tree': 2, 'warp': 2, 'tie': 6}:
            raise AssertionError(stats[wins])
        for name in REDUCTIONS:
            if (stats[name][rate_by_order] != {'shared_tree': rate, 'warp': rate} or
                    stats[name]['aggregate_payload_B_per_s'] != rate):
                raise AssertionError((path, name, stats[name][rate_by_order], rate))
    for name, elapsed, remaining in [('shared_tree', a, 54), ('warp', b, 14)]:
        sample_data = precise[name]
        if (sample_data['event_ms_by_pair'][0] != elapsed or
                sample_data['payload_B_per_s_by_pair'][0] != 667648000 / elapsed or
                sample_data['total_event_ms'] != remaining + elapsed or
                sample_data['aggregate_payload_B_per_s'] != 6676480000 / (remaining + elapsed)):
            raise AssertionError(sample_data)
    diagnosed = 0

    def expect_diagnostic(case, expected):
        nonlocal diagnosed
        try:
            if isinstance(case, bytes):
                report_bytes(case)
            else:
                report('\n'.join(case))
        except ValueError as error:
            if str(error) != expected:
                raise AssertionError(error) from error
            diagnosed += 1
        else:
            raise AssertionError(('accepted malformed capture', expected))

    for ending in ('\n', '\r\n'):
        raw = ending.join(lines).encode()
        if report_bytes(raw) != result:
            raise AssertionError('binary capture changed benchmark results')
        for damaged in (b'\xff', b'\xe2\x82'):
            case = raw + damaged
            expect_diagnostic(case.replace(b'=3072', b'=00', 1),
                              "invalid shared_tree full resource bytes: '00'")
            expect_diagnostic(case.replace(b'event_ms=1 ', b'event_ms=0 ', 1),
                              'invalid timing: ' + lines[2].replace('event_ms=1 ', 'event_ms=0 '))
            invalid_end = PASS + ''.join(f'\\x{byte:02x}' for byte in damaged)
            expect_diagnostic(case, f'expected final PASS after dense launches, got {invalid_end!r}')

    # Preserve the first timing discrepancy even if that very launch
    # ends with an incomplete byte sequence. Repair the latency alone
    # and require the damaged payload rate to become observable.
    for i, line in enumerate(lines[2:-1], 2):
        prefix, latency, rate = line.rsplit(' ', 2)
        for field in (latency, rate):
            name, value = field.split('=')
            text = line if field == rate else f'{prefix} {name}=0 {rate}'
            case = [row.encode() for row in lines]
            case[i] = text.encode() + b'\xe2'
            actual = value + r'\xe2' if field == rate else '0'
            expect_diagnostic(b'\n'.join(case),
                              f'inconsistent event conversion: {name} expected {value}, '
                              f'got {actual} in {text}\\xe2')

    # Eight significant digits recover these same two binary32 values
    # but are not the nine-digit strings emitted by the benchmark.
    for i, exact, shorter in ((2, '0.100000001', '0.1'), (3, '0.100000009', '0.10000001')):
        case = lines[:2] + [fractional, adjacent] + lines[4:]
        case[i] = case[i].replace('event_ms=' + exact, 'event_ms=' + shorter)
        expect_diagnostic(case, f'inconsistent event conversion: event_ms expected {exact}, '
                                f'got {shorter} in {case[i]}')
    for i, name in enumerate(REDUCTIONS):
        expect_diagnostic(lines[:i], f"missing {name} resource record: '<end of capture>'")
        # A missing or malformed dense size must not obscure an invalid
        # full size. Repair the first field and expose the second error.
        reduction, full_size, _ = lines[i].split()
        case = lines.copy()
        for bad in ('00', str(2**64), '-1'):
            for suffix in ('', ' dense_static_shared_bytes=nan'):
                case[i] = f'{reduction} full_static_shared_bytes={bad}{suffix}'
                expect_diagnostic(case, f'invalid {name} full resource bytes: {bad!r}')
        case[i] = f'{reduction} {full_size} dense_static_shared_bytes=nan'
        expect_diagnostic(case, f"invalid {name} dense resource bytes: 'nan'")
    expect_diagnostic(lines[:-1], 'missing final PASS after dense launches')
    expect_diagnostic(lines + [PASS], f'unexpected record after final PASS: {PASS!r}')
    expect_diagnostic(lines + lines, f'unexpected record after final PASS: {lines[0]!r}')
    expect_diagnostic(lines[:-1] + [lines[-2], PASS],
                      f'expected final PASS after dense launches, got {lines[-2]!r}')
    # Both paths have identical compiled resources in this fixture.
    # Move the complete timing triplet, leaving all headers intact.
    # Only the rate identifies the wrong source. Repair full first.
    common = [line.replace('3072', '2048').replace('=96', '=64') for line in lines[:2]]
    capture = common + separated[2:] + [PASS]
    report('\n'.join(capture))
    for i in range(2, 2 + 2 * PAIRS):
        case = capture.copy()
        j = i + 2 * PAIRS
        for dest, src in ((i, j), (j, i)):
            header = capture[dest].partition('event_ms=')[0]
            case[dest] = header + 'event_ms=' + capture[src].partition('event_ms=')[2]
        for index, size in ((i, 652), (j, 520)):
            # With only the derived fields crossed, latency fails
            # before rate, even when a later launch is also corrupt.
            mixed = case.copy()
            prefix, latency, _ = capture[index].rsplit(' ', 2)
            _, other, rate = case[index].rsplit(' ', 2)
            mixed[index] = ' '.join((prefix, other, rate))
            expect_diagnostic(mixed, 'inconsistent event conversion: mean_us_per_row '
                              f'expected {latency.split("=")[1]}, got {other.split("=")[1]} in {mixed[index]}')
            event, _, rate = case[index].rsplit(' ', 3)[1:]
            expected = size * 1024000 / float(event.split('=')[1])
            expect_diagnostic(case, f'inconsistent event conversion: payload_B_per_s expected {expected:.9g}, '
                                    f'got {rate.split("=")[1]} in {case[index]}')
            case[index] = capture[index]
    # A rate or latency attached to the wrong event can leave every
    # aggregate intact, even grouped by path, reduction and launch order.
    # Move only one derived column between a spike and a normal event
    # with the same AB/BA parity. Repair the earlier row in isolation.
    for source, pair in ((early, 0), (asymmetric, 9)):
        for base in (2, 2 + 2 * PAIRS):
            for order in (0, 1):
                i = base + 2 * (pair % 2) + order
                j = i + 2 * (PAIRS - 2)
                for field in ('mean_us_per_row', 'payload_B_per_s'):
                    case = source + [PASS]
                    a, b = (row.split(field + '=')[1].split()[0] for row in (case[i], case[j]))
                    swaps = ((i, a, b), (j, b, a))
                    for index, value, other in swaps:
                        case[index] = case[index].replace(field + '=' + value, field + '=' + other)
                    for index, value, other in swaps:
                        expect_diagnostic(case, f'inconsistent event conversion: {field} expected {value}, '
                                          f'got {other} in {case[index]}')
                        case[index] = source[index]
    # Repeated complete pairs can mask a lost last launch and PASS in
    # the line count. Keep the expected AB/BA parity of the duplicate.
    for start in (2, 2 + 2 * PAIRS):
        for pair in range(2, PAIRS):
            i = start + 2 * pair
            case = lines[:i] + lines[i-4:i-2] + lines[i:-2]
            expected = lines[i].split('event_ms=')[0]
            expect_diagnostic(case, f'expected {expected!r}, got {case[i]!r}')
    # Dropping one complete record must name its expected launch, even
    # at the dense tail where the next record is the final marker.
    for i in range(2, len(lines) - 1):
        expected = lines[i].split('event_ms=')[0]
        expect_diagnostic(lines[:i] + lines[i+1:], f'expected {expected!r}, got {lines[i+1]!r}')
        expect_diagnostic(lines[:i], f"expected {expected!r}, got '<end of capture>'")
    # Losing the single 100 ms launch on each path reverses both
    # aggregate winners. A same-parity duplicate hides the loss from
    # sample counts and AB/BA balance. Restore the full path first.
    boundary = 2 + 2 * PAIRS
    for full_samples, dense_samples in ((early, asymmetric), (asymmetric, early)):
        source = full_samples[:boundary] + dense_samples[boundary:] + [PASS]
        case = source.copy()
        spikes = [i for i, line in enumerate(source) if ' event_ms=100 ' in line]
        assert len(spikes) == 2
        for i in spikes:
            case[i] = source[i + 4 if ' pair=0 ' in source[i] else i - 4]
        for i in spikes:
            expected = source[i].split('event_ms=')[0]
            expect_diagnostic(case, f'expected {expected!r}, got {case[i]!r}')
            case[i] = source[i]
    # Exchange adjacent complete launches across every boundary, including
    # the full/dense transition. Diagnose the first displaced record.
    for i in range(2, len(lines) - 2):
        case = lines.copy()
        case[i], case[i + 1] = lines[i + 1], lines[i]
        expected = lines[i].split('event_ms=')[0]
        expect_diagnostic(case, f'expected {expected!r}, got {case[i]!r}')
    # Whole AB/BA blocks can arrive out of order without a single
    # missing pair or a changed reduction, launch order or median.
    # Diagnose the first displaced block before a sort can hide it.
    for start in (2, boundary):
        end = start + 2 * PAIRS
        for i in range(start, end, 4):
            for j in range(i + 4, end, 4):
                case = lines.copy()
                case[i:i+4], case[j:j+4] = lines[j:j+4], lines[i:i+4]
                expected = lines[i].split('event_ms=')[0]
                expect_diagnostic(case, f'expected {expected!r}, got {case[i]!r}')
    # Reverse AB/BA on one path while dropping either launch on the
    # other. The first displaced full launch takes precedence, whether
    # it was swapped or missing, even at the full/dense boundary.
    for pair in range(PAIRS):
        full = 2 + 2 * pair
        dense = full + 2 * PAIRS
        for swap, drop in ((full, dense), (dense, full)):
            for order in (0, 1):
                case = lines.copy()
                case[swap:swap+2] = lines[swap:swap+2][::-1]
                del case[drop + order]
                i = min(swap, drop + order)
                expected = lines[i].split('event_ms=')[0]
                expect_diagnostic(case, f'expected {expected!r}, got {case[i]!r}')
    # Keep both resource records, twenty complete pairs, and the proper
    # alternating order on each path. A 9/11 split still fails at the
    # boundary, even if the extra pair follows the correct local index.
    for short, long in ((0, 1), (1, 0)):
        paths = [lines[2:boundary], lines[boundary:-1]]
        del paths[short][-2:]
        paths[long].extend(line.replace('pair=0 ', 'pair=10 ') for line in paths[long][:2])
        case = lines[:2] + paths[0] + paths[1] + [PASS]
        i = boundary - 2 if short == 0 else boundary
        expected = lines[i].split('event_ms=')[0]
        expect_diagnostic(case, f'expected {expected!r}, got {case[i]!r}')
    for i in range(2, len(lines) - 1):
        # A single zero duration invalidates its own launch, even when
        # every other sample and the two derived fields remain positive.
        case = lines.copy()
        case[i] = re.sub(r'event_ms=\S+', 'event_ms=0', lines[i])
        expect_diagnostic(case, f'invalid timing: {case[i]}')
        # A zero rate cannot hide a prior conversion error. Restore
        # each field in turn until the rate itself is the first fault.
        prefix, event, micros, rate = lines[i].rsplit(' ', 3)
        timing = ['event_ms=0' + event.split('=')[1], 'mean_us_per_row=0', 'payload_B_per_s=0']
        for index, original in enumerate((event, micros, rate)):
            field, value = original.split('=')
            bad = timing[index].split('=')[1]
            case[i] = ' '.join([prefix, *timing])
            expect_diagnostic(case, f'inconsistent event conversion: {field} expected {value}, '
                                    f'got {bad} in {case[i]}')
            timing[index] = original
        # Damage a later field syntactically while keeping the first
        # affected value numerically equivalent but noncanonical.
        for head, original in ((prefix, event), (prefix + ' ' + event, micros)):
            field, value = original.split('=')
            for tail in ('', ' payload_B_per_s=nan'):
                case[i] = f'{head} {field}=0{value}{tail}'
                expect_diagnostic(case, f'inconsistent event conversion: {field} expected {value}, '
                                        f'got 0{value} in {case[i]}')
        # Keep each value numerically unchanged but corrupt its printed precision.
        # A later error on the same line or next event must not mask the first.
        for field in ('event_ms', 'mean_us_per_row', 'payload_B_per_s'):
            case = lines.copy()
            prefix, suffix = case[i].split(field + '=')
            case[i] = prefix + field + '=0' + suffix.replace('=', '=0')
            if i + 1 < len(lines) - 1:
                case[i + 1] = case[i + 1].replace('event_ms=', 'event_ms=0')
            try:
                report('\n'.join(case))
            except ValueError as error:
                if f'conversion: {field} expected ' not in str(error) or case[i] not in str(error):
                    raise AssertionError(error) from error
                diagnosed += 1
            else:
                raise AssertionError('missed timing mismatch')
    cases = [lines[:2] + lines[4:], lines[:4] + lines[2:4] + lines[6:],
             lines[:4] + [lines[5], lines[4]] + lines[6:], lines[1::-1] + lines[2:],
             [lines[0].replace('3072', '-1')] + lines[1:],
             [lines[0], lines[1].replace('64', '64.0')] + lines[2:],
             [lines[0], lines[1].replace('dense_static', 'full_static')] + lines[2:],
             lines[:2] + [lines[2].replace('rows=1024', 'rows=1024 rows=1024')] + lines[3:]]
    # Corrupt only one boundary. All values and the final PASS survive.
    for separator in ('\r', '\v', '\f', '\x1c', '\x1d', '\x1e', '\x85', '\u2028', '\u2029'):
        for i in (0, 1, 2, 1 + 2 * PAIRS, len(lines) - 2):
            cases.append(lines[:i] + [separator.join(lines[i:i + 2])] + lines[i + 2:])
    # Reject concatenated runs, including two sample sets that share a
    # header and final marker. A premature PASS must also fail in place
    # of any resource line or sample even if the line count is unchanged.
    cases.extend([lines[:-1] + lines, lines[:-1] + lines[2:], [PASS] + lines])
    for i in range(len(lines) - 1):
        cases.append(lines[:i] + [PASS] + lines[i + 1:])
    # The bytes can differ between compilations,
    # but both paths must be present exactly once and in the emitted order.
    for i in range(2):
        reduction, full_bytes, dense_bytes = lines[i].split()
        for fields in [(dense_bytes, full_bytes), (full_bytes, dense_bytes, full_bytes),
                       (dense_bytes,), (full_bytes,)]:
            cases.append(lines[:i] + [' '.join((reduction, *fields))] + lines[i + 1:])
        cases.append(lines[:i] + [lines[i].replace('full_static', 'dense_static')] + lines[i + 1:])
    for indices in [(0,), (1,), (0, 1)]:
        candidate = lines.copy()
        for i in indices:
            reduction, full_bytes, dense_bytes = lines[i].split()
            candidate[i] = ' '.join([reduction, full_bytes.replace('full', 'dense'),
                                     dense_bytes.replace('dense', 'full')])
        cases.append(candidate)
    # Compiled bytes are unsigned ASCII integers. Zero is valid and
    # must not be replaced by the theoretical peak array size.
    for i, reduction in enumerate(REDUCTIONS):
        for path in PAYLOAD:
            field = f'{path}_static_shared_bytes='
            prefix, suffix = lines[i].split(field)
            _, space, rest = suffix.partition(' ')
            for value in ('0', '+1', '1_0', '1e2', '０', '0x10', '1 B', '', ' 1',
                          '00', '096', '18446744073709551616', '9' * 21):
                candidate = lines.copy()
                candidate[i] = prefix + field + value + space + rest
                if value != '0':
                    cases.append(candidate)
                    continue
                stats = report('\n'.join(candidate))[path]
                # Zeroing the tree leaves a negative delta, zeroing the
                # warp leaves a positive one. Keep the opposite size intact.
                delta = {'full': (-96, 3072), 'dense': (-64, 2048)}[path][i]
                if (stats[reduction]['compiled_static_shared_B'] != 0 or
                        stats[REDUCTIONS[1 - i]]['compiled_static_shared_B'] != abs(delta) or
                        stats['compiled_static_shared_tree_minus_warp_B'] != delta):
                    raise AssertionError(candidate[i])
    # These changed decimal values all round back to the original binary64.
    # Cover the event, per-row latency and rate in fixed and exponent form.
    for original, old, new in [
            (lines[2], 'event_ms=1', 'event_ms=1.00000000000000001'),
            (lines[2], '0.9765625', '0.97656250000000001'),
            (lines[2], '667648000', '667648000.00000001'),
            (fractional, '6.6764799e+09', '6.67647990000000001e+09')]:
        cases.append(lines[:2] + [original.replace(old, new)] + lines[3:])
    # Recalculating either field from the rounded event text must fail.
    for invalid in [fractional.replace('0.0976562515', '0.097656251'),
                    fractional.replace('6.6764799e+09', '6.67647993e+09')]:
        cases.append(lines[:2] + [invalid, adjacent] + lines[4:])
    # Numeric round-trip limits only, not physical CUDA event durations.
    # Check subnormals, the transition to normal, neighbors of one and
    # maximum finite FP32. Conversion to latency and rate stays in double.
    for exact, ms, us, full_rate, dense_rate in [
            (2**-149, '1.40129846e-45', '1.36845553e-45', '4.76449534e+53', '3.79990426e+53'),
            (2**-126 - 2**-149, '1.17549421e-38', '1.14794357e-38', '5.67972172e+46', '4.52983941e+46'),
            (2**-126, '1.17549435e-38', '1.1479437e-38', '5.67972104e+46', '4.52983887e+46'),
            (1 - 2**-24, '0.99999994', '0.976562442', '667648040', '532480032'),
            (1 + 2**-23, '1.00000012', '0.976562616', '667647920', '532479937'),
            (2**128 - 2**104, '3.40282347e+38', '3.32306979e+38', '1.96204125e-30', '1.56481817e-30')]:
        for i, path, rate, payload in [(2, 'full', full_rate, 667648), (22, 'dense', dense_rate, 532480)]:
            candidate = lines.copy()
            candidate[i] = lines[i].split('event_ms=')[0] + (
                f'event_ms={ms} mean_us_per_row={us} payload_B_per_s={rate}')
            first = report('\n'.join(candidate))[path]['shared_tree']
            if first['event_ms_by_pair'][0] != exact or first['payload_B_per_s_by_pair'][0] != payload * 1000 / exact:
                raise AssertionError(first)
    low, high = 2**-149, 2**128 - 2**104
    # A positive binary64 duration can round to zero in CUDA float.
    # Reject before taking a reciprocal, which would overflow even
    # binary64 for these inputs. Keep the valid subnormal case distinct.
    tiny = lines.copy()
    for i in range(2, len(lines) - 1):
        prefix = lines[i].split('event_ms=')[0]
        payload = 667648 if i < 2 + 2 * PAIRS else 532480
        for invalid in ('5e-324', '1e-310'):
            case = lines.copy()
            case[i] = prefix + f'event_ms={invalid} mean_us_per_row=0 payload_B_per_s=1e999'
            expect_diagnostic(case, f'event outside float range: {case[i]}')
        tiny[i] = prefix + (f'event_ms={low:.9g} mean_us_per_row={low / 1.024:.9g} '
                            f'payload_B_per_s={payload * 1000 / low:.9g}')
    for path, stats in report('\n'.join(tiny)).items():
        rate = (667648000 if path == 'full' else 532480000) * 2**149
        for name in REDUCTIONS:
            values = stats[name]
            if (values['aggregate_payload_B_per_s'] != rate or
                    values['median_payload_B_per_s'] != rate):
                raise AssertionError(values)
    # The exact midpoint rounds to even (zero). Just above it, the
    # reconstructed float is positive but the event text is noncanonical.
    halfway = low / 2
    for i in (2, 22):
        for value in (math.nextafter(halfway, 0.), halfway, math.nextafter(halfway, math.inf)):
            case = tiny.copy()
            case[i] = tiny[i].replace(f'event_ms={low:.9g}', f'event_ms={value}')
            if value <= halfway:
                expect_diagnostic(case, f'event outside float range: {case[i]}')
            else:
                expect_diagnostic(case, f'inconsistent event conversion: event_ms expected {low:.9g}, '
                                        f'got {value} in {case[i]}')
    # Alternate extreme AB/BA launch biases. Both equal-direction
    # blocks and reciprocal blocks must remain finite in double, even
    # when the individual ratios exceed the representable FP32 range.
    large, small = high / low, low / high
    # Numerical bounds only. Give the two paths opposite launch bias
    # across the entire FP32 range. Overall payload speedups tie, but
    # neither order-specific ratio may underflow, overflow or flip.
    # Also straddle the subnormal/normal boundary by just one ULP.
    # Compute the median and MAD directly in integer units of 2**-149.
    for a_units, b_units in ((1, int(high / low)), (2**23 - 1, 2**23)):
        limits = tiny.copy()
        for start, payload, order in ((2, 667648000, 0), (22, 532480000, 1)):
            for i in range(start, start + 20):
                ms = low * (b_units if i % 2 == order else a_units)
                limits[i] = limits[i].split('event_ms=')[0] + (
                    f'event_ms={ms:.9g} mean_us_per_row={ms * 1000 / 1024:.9g} '
                    f'payload_B_per_s={payload / ms:.9g}')
        denominator = 2 * a_units * b_units
        center = (b_units**2 + a_units**2) / denominator
        deviation = (b_units**2 - a_units**2) / denominator
        for path, stats in report('\n'.join(limits)).items():
            ab, ba = b_units / a_units, a_units / b_units
            if path == 'dense':
                ab, ba = ba, ab
            if (stats[aggregate_by_order] != {'shared_tree': ab, 'warp': ba} or
                    stats[aggregate_key] != 1. or stats[diagnostic]['by_block'] != [1.] * 5 or
                    stats[order_key]['by_block'] != [ab] * 5 or stats[key] != center or
                    stats['paired_speedup_median_absolute_deviation'] != deviation):
                raise AssertionError((path, stats[aggregate_by_order], stats[order_key], stats[key]))
            json.dumps(stats, allow_nan=False)
    extremes = lines.copy()
    for start, size in [(2, 652), (22, 520)]:
        for offset in range(20):
            pair, order = divmod(offset, 2)
            first_slow = pair in (0, 3, 4, 5, 8)
            ms = high if first_slow == (order == 0) else low
            i = start + offset
            extremes[i] = lines[i].split('event_ms=')[0] + (
                f'event_ms={ms:.9g} mean_us_per_row={ms / 1.024:.9g} payload_B_per_s={size * 1024000 / ms:.9g}')
    for path in report('\n'.join(extremes)).values():
        expected = [large, large, small, small, large, small, small, large, large, large]
        # Four pairs favor the tree and six favor warp. First and
        # second launch durations are balanced overall but not locally.
        if (path[wins] != {'shared_tree': 4, 'warp': 6, 'tie': 0} or
                path[aggregate_key] != 1.5 or
                path[order_key] != {'by_block': [1., 1., large, small, 1.],
                                    'median': 1., 'median_absolute_deviation': 0.}):
            raise AssertionError(path)
        for reduction in REDUCTIONS:
            if (path[reduction]['median_absolute_deviation_us_per_row'] != 0 or
                    path[reduction]['median_absolute_deviation_payload_B_per_s'] != 0):
                raise AssertionError(path[reduction])
        json.dumps(path, allow_nan=False)
        if (path['paired_speedup_shared_tree_ms_over_warp_ms'] != expected or
                path[diagnostic] != {'by_block': [large, small, 1., 1., large],
                                     'median': 1., 'median_absolute_deviation': 1.}):
            raise AssertionError(path[diagnostic])
    # Parser precision boundary, not a physical launch duration. After
    # one shared 2**56 outlier, nine 1 ms and nine 2 ms events produce
    # identical rounded total times but a distinguishable speedup.
    uneven = tied.copy()
    outlier = 2**56
    for start, size in ((2, 652), (22, 520)):
        for offset in range(20):
            i = start + offset
            ms = outlier if offset < 2 else (1 if 'reduction=shared_tree' in uneven[i] else 2)
            uneven[i] = uneven[i].split('event_ms=')[0] + (
                f'event_ms={ms:.9g} mean_us_per_row={ms * 1000 / 1024:.9g} '
                f'payload_B_per_s={size * 1024000 / ms:.9g}')
    for path, stats in report('\n'.join(uneven + [PASS])).items():
        if stats[aggregate_key] != (outlier + 9) / (outlier + 18):
            raise AssertionError((path, stats[aggregate_key]))
        for name, extra in (('shared_tree', 9), ('warp', 18)):
            values = stats[name]
            if values['aggregate_payload_B_per_s'] != 1000 * values['total_payload_B'] / (outlier + extra):
                raise AssertionError((path, name, values['aggregate_payload_B_per_s']))
    # In the five-pair group the extra 4 and 8 ms both round away if
    # converted to binary64 before division. The two rates are adjacent
    # doubles. Move that group from AB to BA, preserving each reduction.
    moved = uneven.copy()
    for start in (2, 22):
        for offset in range(4):
            i, j = start + offset, start + 3 - offset
            moved[i] = uneven[i].split('event_ms=')[0] + 'event_ms=' + uneven[j].split('event_ms=')[1]
    for capture, leader, other in ((uneven, 'shared_tree', 'warp'), (moved, 'warp', 'shared_tree')):
        for path, stats in report('\n'.join(capture + [PASS])).items():
            payload = 667648000 if path == 'full' else 532480000
            fast = 5 * payload / outlier
            slow = math.nextafter(fast, 0.)
            for name, rate, ms in (('shared_tree', fast, 1), ('warp', slow, 2)):
                expected = {leader: rate, other: payload / ms}
                if stats[name][rate_by_order] != expected:
                    raise AssertionError((path, name, stats[name][rate_by_order], expected))
        # One common outlier plus four 1 and four 4 ms events gives a
        # ratio one double below unity. Dividing either rounded totals
        # or rounded payload rates instead loses at least another ulp.
        boundary = capture.copy()
        for start, payload in ((2, 667648000), (22, 532480000)):
            for i in range(start, start + 20):
                if 'reduction=warp' in boundary[i] and ' event_ms=2 ' in boundary[i]:
                    boundary[i] = boundary[i].split('event_ms=')[0] + (
                        f'event_ms=4 mean_us_per_row=3.90625 payload_B_per_s={payload // 4}')
        for path, stats in report('\n'.join(boundary + [PASS])).items():
            expected = {leader: math.nextafter(1., 0.), other: .25}
            if stats[aggregate_by_order] != expected:
                raise AssertionError((path, leader, stats[aggregate_by_order], expected))
    # Another parser boundary. The exact median and MAD of five short
    # and five long events are half their sum and difference respectively.
    spread = tied.copy()
    long_ms = 5 * 2**45
    for start, size in ((2, 652), (22, 520)):
        for i in range(start, start + 20):
            ms = 1 if i < start + 10 else long_ms
            spread[i] = spread[i].split('event_ms=')[0] + (
                f'event_ms={ms:.9g} mean_us_per_row={ms * 1000 / 1024:.9g} '
                f'payload_B_per_s={size * 1024000 / ms:.9g}')
    for path, stats in report('\n'.join(spread + [PASS])).items():
        for name in REDUCTIONS:
            values = stats[name]
            if (values['median_us_per_row'] != (long_ms + 1) * 1000 / 2048 or
                    values['median_absolute_deviation_us_per_row'] != (long_ms - 1) * 1000 / 2048):
                raise AssertionError((path, name, values['median_absolute_deviation_us_per_row']))
    # Adjacent float events straddling defaultfloat's exponent switches.
    # The first three columns are literal C++ setprecision(9) output.
    # Reformatting just the boundary field retains its numeric value.
    for ms, us, rate, original, alternate in [
            ('9.99999975e-05', '9.76562475e-05', '6.67648017e+12', '9.99999975e-05', '0.0000999999975'),
            ('0.000100000005', '9.76562546e-05', '6.67647968e+12', '0.000100000005', '1.00000005e-04'),
            ('0.000102399994', '9.99999941e-05', '6.52000039e+12', '9.99999941e-05', '0.0000999999941'),
            ('0.000102400001', '0.000100000001', '6.51999992e+12', '0.000100000001', '1.00000001e-04'),
            ('999999936', '976562438', '0.667648043', '999999936', '9.99999936e+08'),
            ('1e+09', '976562500', '0.667648', '1e+09', '1000000000'),
            ('1.02399994e+09', '999999938', '0.652000041', '999999938', '9.99999938e+08'),
            ('1.024e+09', '1e+09', '0.652', '1e+09', '1000000000'),
            ('0.667647958', '0.651999959', '1.00000006e+09', '1.00000006e+09', '1000000060'),
            ('0.667648017', '0.652000017', '999999974', '999999974', '9.99999974e+08')]:
        valid = lines[2].split('event_ms=')[0] + (
            f'event_ms={ms} mean_us_per_row={us} payload_B_per_s={rate}')
        report('\n'.join(lines[:2] + [valid] + lines[3:]))
        cases.append(lines[:2] + [valid.replace(original, alternate)] + lines[3:])
    for old, new in [('pair=0', 'pair=1'), ('shared_tree', 'warp'), ('rows=1024', 'rows=1025'),
                     ('row=652', 'row=520'), ('ms=1', 'ms=0'), ('ms=1', 'ms=nan'),
                     ('ms=1', 'ms=1e100'), ('ms=1', 'ms=1e-100'), ('ms=1', 'ms=2'),
                     ('row=0.9765625', 'row=inf'), ('row=0.9765625', 'row=0.98'),
                     ('s=667648000', 's=667648001'), ('s=667648000', 's=667_648_000')]:
        cases.append(lines[:2] + [lines[2].replace(old, new)] + lines[3:])
    for i in range(2, len(lines) - 1, 2):
        # Cover every AB and BA pair on both paths. Swap the reductions
        # while preserving order numbers and valid per-line timing fields.
        a, b = lines[i:i+2]
        cases.append(lines[:i] + [b.replace('order=1', 'order=0'),
                                  a.replace('order=0', 'order=1')] + lines[i+2:])
        cases.append(lines[:i] + [a.replace('order=0', 'order=1'), b] + lines[i+2:])
        cases.append(lines[:i] + [a, b.replace('order=1', 'order=0')] + lines[i+2:])
    # kv_gpu.cu chooses the reduction before subtracting the two warmup
    # pairs from the displayed index. Reject other warmup counts even
    # when every AB/BA record follows the corresponding launch parity.
    for warmup in (0, 1, 3, 4):
        for paths in [('full',), ('dense',), ('full', 'dense')]:
            candidate = lines.copy()
            for i in range(2, len(lines) - 1, 2):
                if lines[i].split()[1].removeprefix('path=') not in paths:
                    continue
                pair = lines[i:i + 2]
                if warmup % 2:
                    pair.reverse()
                for order, record in enumerate(pair):
                    candidate[i + order] = re.sub('order=[01]', f'order={order}', record).replace(
                        'warmup_pairs=2', f'warmup_pairs={warmup}')
            cases.append(candidate)
    # Exchange complete full/dense headers on one or both launches and
    # across both entire blocks. Also swap matching timing triplets, so
    # even perfectly self-consistent records must fail on the wrong path.
    width = 2 * PAIRS
    for start, count in [(0, width)] + [(i, n) for i in range(width)
                                        for n in range(1, 3) if n == 1 or i % 2 == 0]:
        headers, records = lines.copy(), lines.copy()
        for i in range(2 + start, 2 + start + count):
            j = i + width
            full_header, full_time = lines[i].split('event_ms=')
            dense_header, dense_time = lines[j].split('event_ms=')
            headers[i] = dense_header + 'event_ms=' + full_time
            headers[j] = full_header + 'event_ms=' + dense_time
            records[i], records[j] = lines[j], lines[i]
        cases.extend((headers, records))
    # Losing the same pair on both paths can leave their index sets equal.
    # Also pad the missing slots with samples from a pair of the same parity:
    # this preserves line counts, launch order, reductions and valid timings.
    missing_orders = ((0,), (1,), (0, 1))
    for pair in range(PAIRS):
        full_start = 2 + 2 * pair
        dense_start = full_start + 2 * PAIRS
        offset = 4 if pair + 2 < PAIRS else -4
        for full_orders in missing_orders:
            for dense_orders in missing_orders:
                missing = {full_start + order for order in full_orders}
                missing.update(dense_start + order for order in dense_orders)
                cases.append([line for i, line in enumerate(lines) if i not in missing])
                cases.append([lines[i + offset] if i in missing else line
                              for i, line in enumerate(lines)])
    for i, line in enumerate(lines[2:-1], 2):
        # Keep event duration and row latency intact. Inject the opposite
        # path's payload (including untouched DSA for dense), or drop the
        # FP32 scales. Both wrong rates and internally consistent but wrong
        # byte counts must be rejected at every sample, including the last.
        fields = dict(item.split('=') for item in line.split()[1:])
        elapsed = float(fields['event_ms'])
        wrong_sizes = (520, 640) if fields['path'] == 'full' else (652, 512)
        # The full kernel reads float K, V and DSA; the dense kernel
        # reads double K and V. Neither those reads nor the per-row
        # int acceptance flag count toward useful encoded payload.
        source_bytes = (256 + 256 + 128) * 4 if fields['path'] == 'full' else (256 + 256) * 8
        written = int(fields['payload_B_per_row'])
        for wrong in (*wrong_sizes, written + 4, written + source_bytes, written + source_bytes + 4):
            rate = wrong * 1024000 / elapsed
            corrupt = line.split('payload_B_per_s=')[0] + f'payload_B_per_s={rate:.9g}'
            cases.append(lines[:i] + [corrupt] + lines[i + 1:])
            wrong_count = corrupt.replace('payload_B_per_row=' + fields['payload_B_per_row'],
                                          f'payload_B_per_row={wrong}')
            cases.append(lines[:i] + [wrong_count] + lines[i + 1:])
    for case in cases:
        try:
            report('\n'.join(case))
        except ValueError:
            continue
        raise AssertionError('accepted a corrupt benchmark')
    print(f'PASS synthetic KV write report: 40 samples, {len(cases) + diagnosed} rejected captures, '
          f'{diagnosed} first mismatches located')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path, nargs='?')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test == bool(args.capture):
        parser.error('specify a benchmark stdout file or --self-test')
    if args.self_test:
        self_test()
    else:
        try:
            print(json.dumps(report_bytes(args.capture.read_bytes()), indent=2, allow_nan=False))
        except (OSError, ValueError) as error:
            parser.error(str(error))
