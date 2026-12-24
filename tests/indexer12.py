"""Layer 12 indexer diagnostic, never a full-model or CUDA acceptance test.

The DSA arithmetic under test follows Basalt 39810ffd9 tools/mistral5_reference.py
(sdsa). Use original Nano tensors, Kestrel's group-32 projection oracle and
independent row reductions. Only the query projection is in the range cache.

Capture with KESTREL_INDEXER12_TRACE=NEW_FILE kestrel-prefix --logits ROOT IDS...
and retain stdout separately. Supply NEW_FILE as --history and stdout as
--logits-trace. With --logits-baseline, also check capture-off stdout bitwise.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from experts import index, load
from fp8_activation import reference as dynamic
from fp8_weights import scaled, round_e4m3
from official import RANGES, SHARDS, require
from prefix import rms, sigmoid, unpack


def finite_fp32(values, label):
    """Guard the FP32 boundary even when the FP64 source is finite."""
    with np.errstate(over='ignore'):
        result = values.astype(np.float32, copy=False)
    require(np.isfinite(result).all(), f'nonfinite FP32 {label}')
    return result


def queries(x, weight, scales):
    """Cross-check scaled GEMV against unscaled 32-column partial sums."""
    require(weight.shape == (512, 3072) and scales.shape == (512, 96), 'query layout')
    require(x.ndim == 2 and x.shape[1] == 3072 and len(x) and np.isfinite(x).all(),
            'query input')
    x = finite_fp32(x, 'query input')
    matrix = scaled(weight, scales).astype(np.float64)
    sx, rows = dynamic(x.reshape(-1, 32))
    actual = rows.reshape(x.shape).astype(np.float64) @ matrix.T

    # Apply both scales after each block dot, not to individual terms.
    groups = weight.reshape(512, 96, 32).astype(np.float32)
    codes = round_e4m3(groups / scales[:, :, None]).astype(np.float64)
    sx = sx.reshape(len(x), 96)
    norm = np.zeros((len(x), 96, 32), dtype=np.float32)
    np.divide(x.reshape(norm.shape), sx[..., None],
              where=sx[..., None] != 0, out=norm)
    partial = np.einsum('rgi,tgi->trg', codes, round_e4m3(norm).astype(np.float64))
    grouped = (partial * scales[None, :, :] * sx[:, None, :]).sum(axis=2)
    require(np.isfinite(actual).all(), 'nonfinite projection')
    np.testing.assert_allclose(actual, grouped, rtol=1e-11, atol=1e-11)
    projected = finite_fp32(actual, 'query projection')
    print(f'query rows={len(x)} values={actual.size} scale_groups={scales.size} '
          f'max_abs={np.abs(actual - grouped).max():.9g}')
    return projected.reshape(-1, 4, 128)


def page_keys(k):
    """Mirror bench/kv_page.cuh's direct peak/448 key scale."""
    peak = np.max(np.abs(k), axis=1)
    scale = np.where(peak == 0, np.float32(1), peak / np.float32(448))
    require((scale > 0).all(), 'page scale underflow')
    normalized = k / scale[:, None]
    require((np.abs(normalized) <= 464).all(), 'page scale saturation')
    return scale, round_e4m3(normalized) * scale[:, None]


def scores(q, k, weights, *, key_format=dynamic, key_scales=None):
    """Last query vs its visible prefix, without constructing a T x T matrix."""
    require(q.shape == (4, 128) and weights.shape == (4,), 'query heads')
    require(k.ndim == 2 and k.shape[1] == 128 and 0 < len(k) <= 262144, 'history')
    require(all(np.isfinite(v).all() for v in (q, k, weights)), 'nonfinite indexer')
    with np.errstate(over='ignore'):
        qs, qd = dynamic(finite_fp32(q, 'score query'))
        ks, kd = key_format(finite_fp32(k, 'score key'))
    require(np.isfinite(qd).all() and np.isfinite(kd).all(), 'nonfinite restored score input')
    qd, kd = qd.astype(np.float64), kd.astype(np.float64)
    actual = np.maximum(kd @ qd.T, 0) @ weights / math.sqrt(512)
    # Independent reduction: integer-like FP8 levels then head and key scales.
    qc = np.divide(qd, qs[:, None], out=np.zeros_like(qd), where=qs[:, None] != 0)
    kc = np.divide(kd, ks[:, None], out=np.zeros_like(kd), where=ks[:, None] != 0)
    expected = np.zeros(len(k))
    for head in range(4):
        dots = np.einsum('ij,j->i', kc, qc[head])
        expected += np.maximum(dots, 0) * (float(weights[head]) * qs[head].item())
    expected *= ks.astype(np.float64) / (math.sqrt(128) * 2)
    require(np.isfinite(actual).all(), 'nonfinite score')
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    if key_scales is not None:
        key_scales[:] = ks
    return actual


def history_rows(path):
    """Contiguous indexer input x before q_input_norm, one visible prefix."""
    rows, tail = divmod(path.stat().st_size, 4 * 3072)
    require(not tail and 0 < rows <= 262144, 'invalid indexer history size')
    return np.memmap(path, mode='r', dtype='<f4', shape=(rows, 3072))


LOGITS_STRIDE = 248 * 3072 + 262144  # text_logits.py, including vocabulary


def compare_capture(trace, baseline):
    require(trace.shape == baseline.shape, 'unpaired logits shape')
    for pos, (row, ref) in enumerate(zip(trace, baseline)):
        require(np.isfinite(row).all(), f'nonfinite logits trace at {pos}')
        unequal = row.view('<u4') != ref.view('<u4')
        if unequal.any():
            raise ValueError(f'capture changed stdout row={pos} col={unequal.argmax()}')


def capture_rows(logits_trace, logits_baseline):
    count, tail = divmod(logits_trace.stat().st_size, 4 * LOGITS_STRIDE)
    require(not tail and 0 < count <= 2048, 'invalid --logits trace size')
    trace = np.memmap(logits_trace, mode='r', dtype='<f4', shape=(count, LOGITS_STRIDE))
    if logits_baseline is not None:
        require(not logits_baseline.samefile(logits_trace), 'expected separate logits captures')
        require(logits_baseline.stat().st_size == trace.nbytes, 'unpaired logits size')
        baseline = np.memmap(logits_baseline, mode='r', dtype='<f4', shape=trace.shape)
        compare_capture(trace, baseline)
        print(f'capture_stdout rows={count} bitwise_equal=true '
              f'sha256={hashlib.sha256(trace).hexdigest()}')
    return trace


def trace_input(trace, logits, norm):
    """Reconstruct the reader before in-place QKV rounding, not exact device x."""
    require(trace.ndim == 2 and trace.shape[1] == LOGITS_STRIDE and
            0 < len(trace) <= 2048, 'invalid --logits trace')
    require(logits.shape == (3,) and norm.shape == (3072,) and
            np.isfinite(logits).all() and np.isfinite(norm).all(), 'reader layout')
    # prefix_replay.STAGES: Delta 11 writes 39:42. Rows 42:45 already
    # include attention 12. The text trunk uses 1e-5, not indexer eps.
    states = trace[:, 39*3072:42*3072].reshape(-1, 3, 3072)
    read = sigmoid(logits)
    x = np.empty((len(trace), 3072), dtype='<f4')
    for i, state in enumerate(states):
        require(np.isfinite(state).all(), 'nonfinite source 11 residual')
        x[i] = rms(read @ state.astype(np.float64), 1e-5) * norm
    require(np.isfinite(x).all(), 'nonfinite layer 12 reader')
    return x


def reader_difference(capture, reconstructed, *, width=3072, start=0):
    """Distinguish the first changed FP32 bit pattern from peak numeric error."""
    require(capture.shape == reconstructed.shape and capture.ndim == 2
            and capture.shape[1] == width and len(capture)
            and capture.dtype == reconstructed.dtype == np.dtype('<f4')
            and np.isfinite(capture).all() and np.isfinite(reconstructed).all(),
            'unpaired indexer capture')
    actual, ref = capture.view('<u4'), reconstructed.view('<u4')
    mismatch = actual != ref
    diff = np.abs(capture.astype(np.float64) - reconstructed)

    def point(flat):
        row, col = divmod(int(flat), width)
        return dict(row=start + row, col=col, captured=hex(int(actual[row, col])),
                    reconstructed=hex(int(ref[row, col])))

    return dict(max_abs=float(diff.max()), changed=int(np.count_nonzero(diff)),
                bit_changes=int(np.count_nonzero(mismatch)),
                first=point(mismatch.argmax()) if mismatch.any() else None,
                peak=point(diff.argmax()) if diff.any() else None)


def update_capture(report, actual, expected, start):
    diff = reader_difference(actual, expected, width=actual.shape[1], start=start)
    report['changed'] += diff['changed']
    report['bit_changes'] += diff['bit_changes']
    if report['first'] is None:
        report['first'] = diff['first']
    if diff['max_abs'] > report['max_abs']:
        report['max_abs'], report['peak'] = diff['max_abs'], diff['peak']


def check_finite_tile(actual, start, label, report, expected=None):
    bad = ~np.isfinite(actual)
    if bad.any():
        row, col = divmod(int(bad.argmax()), actual.shape[1])
        error = f'nonfinite device {label} row={start + row} col={col}'
        # A later invalid value prevents the final report. Prefer an
        # earlier completed tile, then the finite prefix of this tile.
        first = report['first']
        if first is not None:
            error += f" prior mismatch row={first['row']} col={first['col']}"
        elif expected is not None:
            diff = actual.view('<u4') != expected.view('<u4')
            prior = diff.ravel()[:bad.argmax()]
            if prior.any():
                r, c = divmod(int(prior.argmax()), actual.shape[1])
                error += f" prior mismatch row={start + r} col={c}"
        raise ValueError(error)


def check_device_queries(path, rows, project, *, device_keys=None):
    """Compare the four FP8-projected heads and their four unquantized weights."""
    for source in (getattr(rows, 'filename', None), device_keys):
        if source is not None:
            require(not path.samefile(source), 'expected separate query capture')
    count = len(rows)
    require(0 < count <= 262144 and path.stat().st_size == count * 516 * 4,
            'invalid device query length')
    data = np.memmap(path, mode='r', dtype='<f4', shape=(count, 516))
    report = dict(rows=count, first=None, peak=None, max_abs=0., changed=0, bit_changes=0)
    # queries() forms 512 x 96 FP64 partial sums per row.
    for start in range(0, count, 64):
        actual = data[start:start + 64]
        block = rows[start:start + 64].astype(np.float64)
        q, weights = project(block)
        require(q.shape == (len(block), 4, 128) and weights.shape == (len(block), 4),
                'invalid query projection layout')
        expected = np.empty(actual.shape, dtype='<f4')
        expected[:, :512] = finite_fp32(q, 'query projection').reshape(len(block), 512)
        expected[:, 512:] = finite_fp32(weights, 'head weight')
        check_finite_tile(actual, start, 'query', report, expected)
        update_capture(report, actual, expected, start)
    report['sha256'] = hashlib.sha256(data).hexdigest()
    print('device_queries', json.dumps(report, allow_nan=False), flush=True)
    require(not report['bit_changes'], 'device query bit mismatch')


def check_device_scales(path, rows, q_gain, q_bias, key_scales, *, sources):
    """Check the 96 Q input groups and both normalized-K scales in row order."""
    for source in (getattr(rows, 'filename', None), *sources):
        if source is not None:
            require(not path.samefile(source), 'expected separate scale capture')
    count = len(rows)
    require(0 < count <= 262144 and path.stat().st_size == count * 98 * 4,
            'invalid device scale length')
    require(key_scales.shape == (2, count), 'invalid reference key scales')
    data = np.memmap(path, mode='r', dtype='<f4', shape=(count, 98))
    report = dict(rows=count, first=None, peak=None, max_abs=0., changed=0, bit_changes=0)
    for start in range(0, count, 64):
        actual = data[start:start + 64]
        block = rows[start:start + 64].astype(np.float64)
        if not np.isfinite(block).all():
            check_finite_tile(actual, start, 'scale', report)
            raise ValueError('nonfinite scale history')
        x = layer_norm(block, q_gain, q_bias).astype(np.float32)
        require(np.isfinite(x).all(), 'nonfinite query input')
        expected = np.empty_like(actual, subok=False)
        expected[:, :96] = dynamic(x.reshape(-1, 32))[0].reshape(len(block), 96)
        # rank_prefix already computed both formats from the reference K.
        expected[:, 96:] = key_scales[:, start:start + 64].T
        check_finite_tile(actual, start, 'scale', report, expected)
        update_capture(report, actual, expected, start)
    report['sha256'] = hashlib.sha256(data).hexdigest()
    print('device_scales', json.dumps(report, allow_nan=False), flush=True)
    require(not report['bit_changes'], 'device scale bit mismatch')


class DeviceKeys:
    """Compare pre-quantization K while the reference projection is resident."""
    def __init__(self, path, count):
        require(path.stat().st_size == count * 128 * 4, 'invalid device key length')
        self.rows = np.memmap(path, mode='r', dtype='<f4', shape=(count, 128))
        self.report = dict(rows=count, first=None, peak=None, max_abs=0., changed=0,
                           bit_changes=0, scale_first={'pow2': None, 'page': None})

    def compare(self, tile, keys, scales):
        actual = self.rows[tile]
        expected_keys = keys.astype('<f4')
        check_finite_tile(actual, tile.start, 'key', self.report, expected_keys)
        report = self.report
        update_capture(report, actual, expected_keys, tile.start)
        # These are scales derived from captured K, not an on-device
        # scale receipt. Device scale files retain their separate gate.
        for label, fmt, expected in zip(('pow2', 'page'), (dynamic, page_keys), scales):
            if report['scale_first'][label] is not None:
                continue
            try:
                recorded = fmt(actual)[0].view('<u4')
            except ValueError as error:
                # Even an unencodable capture must retain the first
                # differing key and the global error peak.
                report['scale_first'][label] = dict(tile_start=tile.start, error=str(error))
                continue
            reference = expected.view('<u4')
            mismatch = recorded != reference
            if mismatch.any():
                i = int(mismatch.argmax())
                report['scale_first'][label] = dict(row=tile.start + i,
                    captured=hex(int(recorded[i])), expected=hex(int(reference[i])))

    def finish(self):
        self.report['sha256'] = hashlib.sha256(self.rows).hexdigest()
        print('device_keys', json.dumps(self.report, allow_nan=False), flush=True)
        require(not self.report['bit_changes'], 'device key bit mismatch')
        require(not any(self.report['scale_first'].values()), 'derived key scale mismatch')


def overlaps(a, b):
    """Include distinct NumPy mappings of the same file, even via hard links."""
    if np.shares_memory(a, b):
        return True

    def mapping(view):
        owner = None
        while view is not None:
            if isinstance(view, np.memmap):
                owner = view
            view = getattr(view, 'base', None)
        return owner

    left, right = mapping(a), mapping(b)
    if (left is None or right is None or left is right or
            not os.path.samefile(left.filename, right.filename)):
        return False
    # Give both views a common address space without reading the payload.
    # Byte offsets and strides preserve interleaved and reversed views.
    backing = np.memmap(left.filename, mode='r', dtype=np.uint8)

    def remap(view, owner):
        start = owner.offset + view.ctypes.data - owner.ctypes.data
        return np.ndarray(view.shape, view.dtype, backing, start, view.strides)

    return np.shares_memory(remap(a, left), remap(b, right))


def rank_prefix(q, weights, rows, project_keys, *, key_scales=None, head_scores=None,
                device_keys=None):
    """Publish optional diagnostics only after both formats rank the full prefix."""
    require(0 < len(rows) <= 262144, 'invalid prefix length')
    capture = DeviceKeys(device_keys, len(rows)) if device_keys is not None else None
    values = np.empty((2, len(rows)), dtype=np.float64)
    for output, label in ((key_scales, 'key scale'), (head_scores, 'head score')):
        if output is None:
            continue
        require(output.shape == values.shape and output.dtype == np.float32
                and output.flags.writeable, f'{label} layout')
        require(not any(overlaps(output, src) for src in (rows, q, weights))
                and (capture is None or not overlaps(output, capture.rows)),
                'diagnostic output overlaps ranking input')
        # Each format must have distinct cells, including across the two rows.
        require((len(rows) == 1 or abs(output.strides[1]) >= output.itemsize)
                and not np.shares_memory(output[0], output[1]),
                'overlapping diagnostic elements')
    staged_scales = None
    if key_scales is not None or capture is not None:
        staged_scales = np.empty(values.shape, dtype='<f4')
    if head_scores is not None:
        # Publishing head scores must not overwrite any committed key scale.
        # Disjoint strided views of one allocation are valid.
        require(key_scales is None or not overlaps(key_scales, head_scores),
                'overlapping diagnostic outputs')
        staged_scores = np.empty_like(head_scores)
        # Diagnose the original Q-only path with four rounded weights.
        heads = finite_fp32(weights, 'head weight')
    for start in range(0, len(rows), 512):
        block = rows[start:start+512]
        require(np.isfinite(block).all(), 'nonfinite history input')
        keys = project_keys(block)
        require(keys.shape == (len(block), 128), 'key projection shape')
        tile = slice(start, start + len(block))
        for i, fmt in enumerate((dynamic, page_keys)):
            scales = None if staged_scales is None else staged_scales[i, tile]
            values[i, tile] = scores(q, keys, weights, key_format=fmt, key_scales=scales)
            if head_scores is not None:
                reduced = scores(q, keys, heads, key_format=fmt)
                with np.errstate(over='ignore'):
                    staged_scores[i, tile] = reduced
                require(np.isfinite(staged_scores[i, tile]).all(), 'nonfinite FP32 head score')
        if capture is not None:
            capture.compare(tile, keys, staged_scales[:, tile])
    if capture is not None:
        capture.finish()
    order = np.argsort(-values, axis=1, kind='stable')[:, :2048]
    if key_scales is not None:
        key_scales[:] = staged_scales
    if head_scores is not None:
        head_scores[:] = staged_scores
    return values, order


def key_difference(values, order, scales):
    """Report the first score change and both positions at the first changed rank."""
    def point(pos):
        return dict(position=int(pos), pow2_scale=float(scales[0, pos]),
                    page_scale=float(scales[1, pos]), pow2_score=float(values[0, pos]),
                    page_score=float(values[1, pos]))

    changed = values[0] != values[1]
    swapped = order[0] != order[1]
    rank = int(swapped.argmax()) if swapped.any() else None
    positions = [] if rank is None else [point(row[rank]) for row in order]
    return dict(first_score=point(changed.argmax()) if changed.any() else None,
                first_rank=rank, positions=positions)


def score_rounding(reference, actual, expected, rank):
    """Diagnose a rejected order using rounded oracle scores, not device scores."""
    with np.errstate(over='ignore', under='ignore'):
        rounded = reference.astype(np.float32)
    if not np.isfinite(rounded).all():
        return dict(diagnosis='nonfinite_fp32_reference')
    # Even if the first discrepancy is a rounding tie, another captured
    # position may violate the stable FP32 order. Check the entire top K.
    order = np.argsort(-rounded, kind='stable')[:len(expected)]
    unequal = actual != order
    first = int(unequal.argmax()) if unequal.any() else None
    a, b = actual[rank], expected[rank]
    tie = bool(reference[a] != reference[b] and rounded[a] == rounded[b])
    return dict(source='fp64_reference',
                diagnosis='fp32_tie_consistent' if tie and first is None
                else 'fp32_order_mismatch',
                captured_fp64=float(reference[a]), expected_fp64=float(reference[b]),
                captured_fp32=float(rounded[a]), expected_fp32=float(rounded[b]),
                first_fp32_mismatch=None if first is None else dict(
                    rank=first, captured=int(actual[first]), expected=int(order[first])))


def compare_order(raw, expected, visible, *, reference=None):
    """Compare one captured top-k sequence of absolute positions, in rank order."""
    count = min(visible, 2048)
    require(len(raw) == count * 4 and expected.shape == (count,), 'invalid rank length')
    actual = np.frombuffer(raw, dtype='<u4')
    require((actual < visible).all(), 'future position in ranking')
    require(len(np.unique(actual)) == count, 'duplicate position in ranking')
    unequal = actual != expected
    if unequal.any():
        rank = int(unequal.argmax())
        if reference is not None:
            detail = score_rounding(reference, actual, expected, rank)
            print('score_rounding', json.dumps(detail, allow_nan=False), flush=True)
        raise ValueError(f'order mismatch rank={rank} captured={actual[rank]} '
                         f'expected={expected[rank]}')


def check_key_scales(raw, expected):
    """Compare logical positions, including keys outside the final top-k."""
    require(len(raw) == 4 * len(expected), 'invalid key scale length')
    actual = np.frombuffer(raw, dtype='<u4')
    reference = expected.astype('<f4', copy=False).view('<u4')
    mismatch = actual != reference
    if mismatch.any():
        i = int(mismatch.argmax())
        raise ValueError(f'key scale mismatch position={i} captured={actual[i]:#010x} '
                         f'expected={reference[i]:#010x}')


def check_device_scores(raw, ranked, reference, *, head_scores=None):
    """Separate inconsistent device ordering from loss at the FP32 boundary."""
    require(len(raw) == 4 * len(reference), 'invalid score length')
    captured = np.frombuffer(raw, dtype='<f4')
    bad = ~np.isfinite(captured)
    if bad.any():
        pos = int(bad.argmax())
        error = f'nonfinite device score position={pos}'
        # An invalid tail precludes sorting, but a stale or corrupt score
        # can already differ before it, even outside the retained top-k.
        prior = captured[:pos] != reference[:pos].astype('<f4')
        if prior.any():
            error += f' prior mismatch position={prior.argmax()}'
        raise ValueError(error)
    order = np.argsort(-captured, kind='stable')[:2048]
    compare_order(ranked, order, len(captured))
    rounded = reference.astype('<f4')
    if head_scores is not None:
        require(head_scores.shape == rounded.shape and np.isfinite(head_scores).all(),
                'invalid FP32 head scores')
        changed = head_scores != rounded
        if changed.any():
            first = int(changed.argmax())
            print(f'head_weight_rounding first_position={first} changed={changed.sum()} '
                  f'fp32_heads={float(head_scores[first])} fp64_heads={float(rounded[first])} '
                  f'capture_matches_fp32_heads={np.array_equal(captured, head_scores)}', flush=True)
    # Weight rounding is diagnostic. Keep the original score gate.
    unequal = captured != rounded
    if unequal.any():
        i = int(unequal.argmax())
        raise ValueError(f'device score mismatch position={i} captured={captured[i]} '
                         f'expected={rounded[i]}')


def check_device_files(device_order, device_scores, device_key_scales,
                       values, order, scales, heads):
    """Read rank order separately from position-indexed scores and scales."""
    fmt, path = device_order
    files = [Path(p) for p in (path, device_scores, device_key_scales) if p is not None]
    for a, b in combinations(files, 2):
        require(not a.samefile(b), 'expected separate ranking captures')
    index = {'pow2': 0, 'page': 1}[fmt]
    selected, reference_scores = order[index], values[index]
    count = len(reference_scores)
    with Path(path).open('rb') as src:
        raw = src.read(2048 * 4 + 1)
    # Keep first-difference diagnostics on failure, but only publish
    # positive receipts after all supplied files pass the same ranking.
    receipts = []
    if device_key_scales:
        with device_key_scales.open('rb') as src:
            recorded = src.read(count * 4 + 1)
        check_key_scales(recorded, scales[index])
        receipts.append(f'supplied_key_scales bitwise_match=true format={fmt} count={count} '
                        f'sha256={hashlib.sha256(recorded).hexdigest()}')
    if device_scores:
        with device_scores.open('rb') as src:
            recorded = src.read(count * 4 + 1)
        check_device_scores(recorded, raw, reference_scores,
                            head_scores=heads[index])
        receipts.append(f'supplied_scores fp32_match=true format={fmt} count={count} '
                        f'sha256={hashlib.sha256(recorded).hexdigest()}')
    # The device may sort its own FP32 scores exactly and still
    # disagree with the unrounded ranking. Always run both checks.
    compare_order(raw, selected, count, reference=reference_scores)
    receipts.append(f'supplied_order match=true format={fmt} count={len(selected)} '
                    f'sha256={hashlib.sha256(raw).hexdigest()}')
    print(*receipts, sep='\n', flush=True)


def layer_norm(y, weight, bias):
    centered = y - y.mean(axis=1, keepdims=True)
    z = centered / np.sqrt((centered**2).mean(axis=1, keepdims=True) + 1e-6)
    return z * weight + bias


def normalized_keys(block, wk, gain, bias):
    require(block.ndim == 2 and block.shape[1] == 3072 and wk.shape == (128, 3072)
            and gain.shape == bias.shape == (128,), 'invalid index key projection layout')
    return layer_norm(block.astype(np.float64, copy=False) @ wk.T, gain, bias)


def write_replay_heads(path, weights, queries_path):
    """Export only the last projection, without rounding it through the Q file."""
    require(weights.shape == (4,) and weights.dtype == np.float64, 'invalid replay heads')
    require((np.abs(weights) <= np.finfo(np.float32).max).all(), 'replay heads out of range')
    rounded = finite_fp32(weights, 'replay heads')
    with queries_path.open('rb') as src:
        src.seek(-16, os.SEEK_END)
        require(src.read() == rounded.astype('<f4').tobytes(), 'replay heads disagree with Q')
    raw = weights.astype('<f8').tobytes()
    with path.open('xb') as out:
        out.write(raw)
    print(f'replay_heads bytes={len(raw)} sha256={hashlib.sha256(raw).hexdigest()}')


def report_history(source, x, values, order, scales, heads,
                   device_order, device_scores, device_key_scales):
    row, page = values
    a, b = order
    difference = key_difference(values, order, scales)
    first = difference['first_rank']
    print(f'layer12 {source} sha256={hashlib.sha256(x).hexdigest()} '
          f'position={len(x)-1} visible={len(x)} selected={len(a)} '
          f'key_scale_score_differences={np.count_nonzero(row != page)} '
          f'max_abs={np.abs(row-page).max():.9g} first_rank_diff={first} '
          f'changed_members={len(np.setdiff1d(a, b))} '
          f'pow2_cutoff={a[-1]} page_cutoff={b[-1]} cuda=not_tested')
    print('key_difference', json.dumps(difference, allow_nan=False))
    for name, positions in (('pow2', a), ('page', b)):
        print(f'{name}_order_u32le_sha256={hashlib.sha256(positions.astype("<u4")).hexdigest()}')
    if device_order:
        check_device_files(device_order, device_scores, device_key_scales,
                           values, order, scales, heads)


def reference(root, x, *, history=False, logits_trace=None, logits_baseline=None,
              device_order=None, device_scores=None, device_key_scales=None, device_keys=None,
              device_queries=None, device_scales=None, replay_heads=None):
    if replay_heads is not None:
        require(device_scales is not None, 'replay heads require verified X/K/Q/S')
    if device_scales is not None:
        require(history and x is not None and device_keys is not None and device_queries is not None,
                'device scales require captured history, keys and queries')
    # Check the pinned headers before mapping any tensors. The caller must
    # separately verify full shard payloads, as for the other CPU oracles.
    for i, (base, size, digest) in enumerate(SHARDS, 1):
        shard = root / f'consolidated-{i:05}-of-00004.safetensors'
        with shard.open('rb') as f:
            require(shard.stat().st_size == size and
                    hashlib.sha256(f.read(base)).hexdigest() == digest, shard.name)
    tensors = index(root, 12)

    source = 'supplied_input'
    if logits_trace is not None:
        trace = capture_rows(logits_trace, logits_baseline)
        reconstructed = trace_input(
            trace, unpack(load(tensors, 'layers.12.attention_connection.reader.read_logit')),
            unpack(load(tensors, 'layers.12.attention_norm.weight')))
        print('source=logits_trace_fp32 residual=39:42 reader_eps=1e-5 '
              'reconstructed=true exact_device_input=false')
        if x is None:
            x = reconstructed
            source = 'reconstructed_input'
        else:
            errors = reader_difference(x, reconstructed)
            print(f'reader_capture max_abs={errors["max_abs"]:.9g} changed={errors["changed"]} '
                  'ranking_source=history')
            print('reader_difference', json.dumps(errors))

    def tensor(name, shape, dtype='<u2'):
        key = 'layers.12.attention.indexer.' + name
        require(tensors[key][1] == dtype and tensors[key][3] == shape, key)
        raw = load(tensors, key)
        if name.startswith('wq_b.'):
            digest = RANGES[0 if dtype == '<f4' else 1][2]
            require(hashlib.sha256(raw.tobytes()).hexdigest() == digest, key)
        value = raw if dtype == '<f4' else unpack(raw)
        require(np.isfinite(value).all(), key)
        if name.endswith('.weight'):
            require(np.any(value), 'empty ' + key)
        return value

    q_gain = tensor('q_input_norm.weight', (3072,))
    q_bias = tensor('q_input_norm.bias', (3072,))
    wq = tensor('wq_b.weight', (512, 3072))
    q_scales = tensor('wq_b.qscale_weight', (512, 96), '<f4')
    projection = tensor('weights_proj.weight', (4, 3072))

    def project_queries(block):
        q = queries(layer_norm(block, q_gain, q_bias), wq, q_scales)
        return q, block @ projection.T

    if device_queries is not None:
        check_device_queries(device_queries, x, project_queries, device_keys=device_keys)
    # Keep the original FP64 last-row weights for ranking even when the
    # diagnostic copy was supplied at the FP32 capture boundary.
    q, weights = project_queries(x[-1:].astype(np.float64) if history else x)
    wk = tensor('wk.weight', (128, 3072))
    gain, bias = tensor('k_norm.weight', (128,)), tensor('k_norm.bias', (128,))

    def project_keys(block):
        return normalized_keys(block, wk, gain, bias)

    if history:
        scales = np.empty((2, len(x)), dtype=np.float32)
        heads = np.empty_like(scales) if device_scores else None
        values, order = rank_prefix(q[0], weights[0], x, project_keys,
                                    key_scales=scales, head_scores=heads, device_keys=device_keys)
        if device_scales is not None:
            check_device_scales(device_scales, x, q_gain, q_bias, scales,
                                sources=(device_keys, device_queries, logits_trace, logits_baseline,
                                         device_order[1] if device_order else None,
                                         device_scores, device_key_scales))
        report_history(source, x, values, order, scales, heads,
                       device_order, device_scores, device_key_scales)
        if replay_heads is not None:
            write_replay_heads(replay_heads, weights[0], device_queries)
        return
    k = project_keys(x)
    changed = 0
    for t in range(len(x)):
        row = scores(q[t], k[:t+1], weights[t])
        page = scores(q[t], k[:t+1], weights[t], key_format=page_keys)
        changed += np.count_nonzero(row != page)
        print(f'position={t} pow2={row.tolist()} page={page.tolist()}')
    print(f'layer12 synthetic_input real_projections positions={len(x)} '
          f'key_scale_score_differences={changed} long_context=not_tested')


def sample(root, x):
    def read(i, dtype, shape):
        a, b, digest = RANGES[i]
        buf = (root/f'{a}-{b}.bin').read_bytes()
        require(hashlib.sha256(buf).hexdigest() == digest, 'query range digest')
        return np.frombuffer(buf, dtype=dtype).reshape(shape)
    w = unpack(read(1, '<u2', (512, 3072)))
    s = read(0, '<f4', (512, 96))
    q = queries(x, w, s)
    # Omitting E4M3 rounding or permuting the block scales must be observable.
    activation = dynamic(x.reshape(-1, 32))[1].reshape(x.shape).astype(np.float64)
    for values in (activation @ w.T, activation @ scaled(w, np.roll(s, 1, axis=1)).T,
                   x.astype(np.float64) @ scaled(w, s).T):
        require(not np.allclose(q.reshape(values.shape), values), 'insensitive query control')
    print(f'PASS real_wq_b synthetic_input max_query={np.abs(q).max():.9g} controls=3 '
          'real_keys=not_tested')


def test_weight_drop():
    # With exact cancellation on the first 2,048 keys, rounding only the
    # final scores keeps the winner. Rounding the head first loses it.
    keys = np.zeros((2049, 128), dtype=np.float32)
    keys[:-1, 0] = keys[:, 2] = keys[-1, 1] = 1
    weights = np.array([1., 1. + 2**-26, -1., 0.])
    heads = np.empty((2, len(keys)), dtype=np.float32)
    values, orders = rank_prefix(np.eye(4, 128), weights, keys, lambda block: block,
                                 head_scores=heads)
    for ref, order, device in zip(values, orders, heads):
        np.testing.assert_array_equal(ref[:-1], 0.)
        require(ref[-1] == 2**-26 / math.sqrt(512), 'missing last-key head residual')
        np.testing.assert_array_equal(order, [2048, *range(2047)])
        np.testing.assert_array_equal(np.argsort(-ref.astype('<f4'), kind='stable')[:2048], order)
        np.testing.assert_array_equal(device, 0.)
        rounded = np.arange(2048, dtype='<u4').tobytes()
        with np.testing.assert_raises_regex(ValueError, 'order mismatch rank=0 captured=0 expected=2048'):
            compare_order(rounded, order, len(keys))
    print('PASS synthetic weight_drop formats=2 winner=2048 fp32_heads_rank_rejections=2')

    # FP32 spacing changes by a factor of two at -1. Exactly halfway
    # rounds to -1 in both directions. One FP64 step farther crosses it.
    pair = np.zeros((2, 128), dtype=np.float32)
    pair[0, :2] = 1
    for gap in (-2**-23, 2**-24):
        midpoint = -1 + gap / 2
        for weight, rounded in ((midpoint, 0.), (np.nextafter(midpoint, -1 + gap), gap)):
            device = np.empty((2, 2), dtype=np.float32)
            values, orders = rank_prefix(np.eye(4, 128), np.array([1., weight, 0., 0.]),
                                         pair, lambda block: block, head_scores=device)
            np.testing.assert_array_equal(values[:, 0], (1 + weight) / math.sqrt(512))
            np.testing.assert_array_equal(orders, [[1, 0] if gap < 0 else [0, 1]] * 2)
            np.testing.assert_array_equal(device[:, 0], np.float32(rounded / math.sqrt(512)))
            np.testing.assert_array_equal(device[:, 1], 0.)
    print('PASS synthetic negative_half formats=2 directions=2 nearest_even=2 nextafter=2')


def test_score_rounding():
    # Head 1 wins even after rounding the final score, but its weight
    # becomes exactly one on conversion to the kernel input type.
    heads = np.empty((2, 2), dtype=np.float32)
    values, orders = rank_prefix(np.eye(4, 128), np.array([1., 1. + 2**-25, 0., 0.]),
                                 np.eye(2, 128), lambda block: block, head_scores=heads)
    for row, order, device in zip(values, orders, heads):
        np.testing.assert_array_equal(order, [1, 0])
        require(row.astype('<f4')[1] > row.astype('<f4')[0] and device[0] == device[1],
                'missing weight rounding tie')
        with redirect_stdout(io.StringIO()) as log:
            with np.testing.assert_raises_regex(ValueError, 'device score mismatch position=1'):
                check_device_scores(device.astype('<f4').tobytes(), np.arange(2, dtype='<u4').tobytes(),
                                    row, head_scores=device)
        require('first_position=1 changed=1' in log.getvalue() and
                'capture_matches_fp32_heads=True' in log.getvalue(), 'missing head diagnosis')
    print('PASS synthetic head_weight_rounding formats=2 score_rejections=2')

    # The last key activates all four heads across a 512-row tile boundary.
    # After cancellation, only the FP64 weights put it above row 2047.
    keys = np.zeros((2049, 128))
    keys[:2047, 0] = 2
    keys[2047, 0] = 1
    keys[2048, :4] = 1
    heads = np.empty((2, len(keys)), dtype=np.float32)
    values, orders = rank_prefix(np.eye(4, 128), np.array([1., 1. + 2**-25, -2., 1.]),
                                 keys, lambda block: block, head_scores=heads)
    ranked = np.arange(2048, dtype='<u4').tobytes()
    for row, order, device in zip(values, orders, heads):
        np.testing.assert_array_equal(order, [*range(2047), 2048])
        np.testing.assert_array_equal(np.flatnonzero(device != row.astype('<f4')), [2048])
        require(device[2047] == device[2048], 'missing cross-tile weight tie')
        for corrupt in (False, True):
            capture = device.copy()
            if corrupt:
                # Preserve the ranking but introduce a separate mismatch.
                capture[0] = np.nextafter(capture[0], np.float32(np.inf))
            first = 0 if corrupt else 2048
            with redirect_stdout(io.StringIO()) as log:
                with np.testing.assert_raises_regex(ValueError, f'device score mismatch position={first} '):
                    check_device_scores(capture.astype('<f4').tobytes(), ranked, row,
                                        head_scores=device)
            require('first_position=2048 changed=1' in log.getvalue() and
                    f'capture_matches_fp32_heads={not corrupt}' in log.getvalue(),
                    'incomplete weight rounding diagnosis')
    print('PASS synthetic signed_head_cutoff formats=2 rank=2047 score_rejections=4')

    def rejection(row, captured, expected, message):
        with redirect_stdout(io.StringIO()) as output:
            try:
                compare_order(captured.astype('<u4').tobytes(), expected, len(row),
                              reference=row)
            except ValueError as error:
                require(str(error) == 'order mismatch ' + message, error)
            else:
                raise AssertionError('accepted rounded order against FP64 reference')
        label, payload = output.getvalue().split(' ', 1)
        require(label == 'score_rounding', 'missing rounding diagnostic')
        return json.loads(payload)

    # The second head changes the FP64 cutoff but vanishes at the FP32
    # score interface. Both key formats represent these inputs exactly.
    k = np.zeros((2049, 128))
    k[:-2, 0], k[-2:, 0], k[-1, 1] = 2, 1, 1
    values, orders = rank_prefix(np.eye(4, 128), np.array([1., 2**-26, 0., 0.]),
                                 k, lambda block: block)
    captured = np.arange(2048, dtype='<u4')
    for row, expected in zip(values, orders):
        np.testing.assert_array_equal(row[-2:], [0.044194173824159216, 0.04419417448270373])
        np.testing.assert_array_equal(expected, [*range(2047), 2048])
        raw = row.astype('<f4').tobytes()
        check_device_scores(raw, captured.tobytes(), row)
        for data, ranks, error in (
                (raw[:-1], captured, 'invalid score length'),
                (raw + b'x', captured, 'invalid score length'),
                (raw[:-4] + np.float32(np.nan).tobytes(), captured, 'nonfinite device score position=2048'),
                (raw[:-4] + bytes(4), captured, 'device score mismatch position=2048'),
                (raw, expected, 'order mismatch rank=2047')):
            with np.testing.assert_raises_regex(ValueError, error):
                check_device_scores(data, ranks.astype('<u4').tobytes(), row)
        detail = rejection(row, captured, expected, 'rank=2047 captured=2047 expected=2048')
        require(detail['diagnosis'] == 'fp32_tie_consistent' and
                detail['captured_fp32'] == detail['expected_fp32'] == 0.04419417306780815
                and detail['first_fp32_mismatch'] is None, 'missed FP32 cutoff tie')
    # The first pair is a genuine rounding tie, but the next two rows
    # are reversed despite distinct scores at both precisions.
    row = np.array([1., 1. + 2**-26, .5, .25])
    detail = rejection(row, np.array([0, 1, 3, 2]), np.array([1, 0, 2, 3]),
                       'rank=0 captured=0 expected=1')
    require(detail['diagnosis'] == 'fp32_order_mismatch' and
            detail['first_fp32_mismatch'] == dict(rank=2, captured=3, expected=2),
            'misattributed out-of-order capture to FP32 tie')
    # At 256K with the final prediction reserved, either page neighbour
    # rounds to the winning tail score. Only the older one is consistent
    # with the stable FP32 ranking. Both still fail the FP64 gate.
    row = np.zeros(262143)
    row[:2047] = 2
    row[65535:65537] = 1
    row[-1] = 1 + 2**-25
    expected = np.array([*range(2047), len(row) - 1])
    for candidate in (65535, 65536):
        actual = expected.copy()
        actual[-1] = candidate
        detail = rejection(row, actual, expected, f'rank=2047 captured={candidate} expected=262142')
        if candidate == 65535:
            require(detail['diagnosis'] == 'fp32_tie_consistent' and
                    detail['first_fp32_mismatch'] is None, 'lost stable page tie')
        else:
            require(detail['diagnosis'] == 'fp32_order_mismatch' and
                    detail['first_fp32_mismatch'] == dict(rank=2047, captured=65536, expected=65535),
                    'rounded tail masked wrong page at cutoff')
    print('PASS synthetic cutoff_lane fp64_rejections=2 stable_fp32=1 wrong_page=1')
    detail = rejection(np.array([0., 1e40]), np.array([0, 1]), np.array([1, 0]),
                       'rank=0 captured=0 expected=1')
    require(detail['diagnosis'] == 'nonfinite_fp32_reference', 'missing FP32 overflow')
    print('PASS synthetic score_rounding formats=2 rank=2047 captured=2047 expected=2048 '
          'fp64_rejections=4 later_mismatch_rank=2 overflow=1')


def test_capture_files(root):
    on, off, history = root/'on', root/'off', root/'history'
    rows = np.zeros((2, LOGITS_STRIDE), dtype='<f4')
    rows[:, 39*3072:40*3072] = [[2], [-2]]
    rows.tofile(on)
    rows.tofile(off)
    expected = np.full((2, 3072), 1 / math.sqrt(1 + 1e-5), dtype='<f4')
    expected[1] *= -1
    expected.tofile(history)
    with redirect_stdout(io.StringIO()) as log:
        actual = trace_input(capture_rows(on, off), np.zeros(3), np.ones(3072))
    require(log.getvalue() == f'capture_stdout rows=2 bitwise_equal=true '
            f'sha256={hashlib.sha256(rows).hexdigest()}\n', 'capture digest')
    require(reader_difference(history_rows(history), actual)['bit_changes'] == 0,
            'unpaired history rows')
    # Different paths must not let a single capture stand in for both runs.
    alias = root/'on-linked'
    os.link(on, alias)
    for trace, baseline in ((on, on), (on, alias), (alias, on)):
        with np.testing.assert_raises_regex(ValueError, 'expected separate logits captures'):
            capture_rows(trace, baseline)
    rows[1, -1] = -0.
    rows.tofile(off)
    with np.testing.assert_raises_regex(ValueError, f'changed stdout row=1 col={LOGITS_STRIDE-1}'):
        capture_rows(on, off)
    rows[:1].tofile(off)
    with np.testing.assert_raises_regex(ValueError, 'unpaired logits size'):
        capture_rows(on, off)
    with on.open('ab') as f:
        f.write(b'x')
    with np.testing.assert_raises_regex(ValueError, 'invalid --logits trace size'):
        capture_rows(on, off)
    expected[:1].tofile(history)
    with np.testing.assert_raises_regex(ValueError, 'unpaired indexer capture'):
        reader_difference(history_rows(history), actual)
    print('PASS synthetic capture_files rows=2 invalid=7 hardlinks=2')


def test_replay_heads(root):
    path, q = root/'heads', root/'heads_q'
    limit = float(np.finfo(np.float32).max)
    values = np.array([1. + 2**-25, -0., limit, -limit])
    q.write_bytes(bytes(512 * 4) + values.astype('<f4').tobytes())
    for pos, value in [(0, 2.), (1, 0.), (2, math.nextafter(limit, math.inf)),
                       (3, math.nextafter(-limit, -math.inf)), (0, np.nan), (1, np.inf)]:
        bad = values.copy()
        bad[pos] = value
        with np.testing.assert_raises(ValueError):
            write_replay_heads(path, bad, q)
        require(not path.exists(), 'bad heads published')
    write_replay_heads(path, values, q)
    with np.testing.assert_raises(FileExistsError):
        write_replay_heads(path, values.astype('<f4').astype(float), q)
    require(path.read_bytes() == values.astype('<f8').tobytes(), 'lost original weights')
    print('PASS synthetic replay_heads FP64=4 rejected=7')


def test_device_queries(root):
    history, path = root/'query_input', root/'device_q'
    x = np.zeros((65, 3072), dtype='<f4')
    x[:, 0] = np.arange(len(x))
    x.tofile(history)
    rows = history_rows(history)
    offsets = np.array([1. + 2**-26, -1., 2., -2.])

    def project(block):
        require(block.dtype == np.float64, 'query projection precision')
        q = block[:, :512].astype('<f4').reshape(-1, 4, 128)
        return q, block[:, :1] + offsets

    expected = np.zeros((65, 516), dtype='<f4')
    expected[:, 0] = x[:, 0]
    expected[:, 512:] = x[:, :1] + [1, -1, 2, -2]
    raw = expected.tobytes()
    for invalid in (raw[:-1], raw + b'x'):
        path.write_bytes(invalid)
        with np.testing.assert_raises_regex(ValueError, 'invalid device query length'):
            check_device_queries(path, rows, project)
    alias = root/'query_alias'
    os.link(history, alias)
    with np.testing.assert_raises_regex(ValueError, 'expected separate query capture'):
        check_device_queries(alias, rows, project)
    with np.testing.assert_raises_regex(ValueError, 'expected separate query capture'):
        check_device_queries(alias, x, project, device_keys=history)
    actual = expected.copy()
    for col, bad in ((511, np.inf), (512, -np.inf), (515, np.nan)):
        actual[64, col] = bad
        actual.tofile(path)
        with np.testing.assert_raises_regex(ValueError, f'nonfinite device query row=64 col={col}'):
            check_device_queries(path, rows, project)
        actual[64, col] = expected[64, col]
    actual[-1, 1], actual[-1, -1] = -0., np.inf
    actual.tofile(path)
    with np.testing.assert_raises_regex(ValueError,
            'nonfinite device query row=64 col=515 prior mismatch row=64 col=1$'):
        check_device_queries(path, rows, project)
    actual[-1] = expected[-1]
    actual[63, 511] = -0.
    actual[64, 512] = np.inf
    actual.tofile(path)
    with np.testing.assert_raises_regex(ValueError,
            'nonfinite device query row=64 col=512 prior mismatch row=63 col=511'):
        check_device_queries(path, rows, project)
    actual[64, 512] = expected[64, 512]
    actual[64, 515] += 8
    actual.tofile(path)
    with redirect_stdout(io.StringIO()) as log:
        with np.testing.assert_raises_regex(ValueError, 'device query bit mismatch'):
            check_device_queries(path, rows, project)
    report = json.loads(log.getvalue().removeprefix('device_queries '))
    require(report['first'] == dict(row=63, col=511, captured='0x80000000', reconstructed='0x0')
            and report['peak']['row'] == 64 and report['peak']['col'] == 515
            and report['bit_changes'] == 2 and report['changed'] == 1 and report['max_abs'] == 8,
            'incorrect device query differences')
    path.write_bytes(raw)
    with redirect_stdout(io.StringIO()) as log:
        check_device_queries(path, rows, project)
    report = json.loads(log.getvalue().removeprefix('device_queries '))
    require(not report['bit_changes'] and report['sha256'] == hashlib.sha256(raw).hexdigest(),
            'matching device projections rejected')
    print('PASS synthetic device_queries rows=65 invalid=10 retry=1')

    # Identical captures would hide a one-row or one-head weight
    # broadcast and a flattening of both projection dimensions.
    np.zeros_like(expected).tofile(path)
    for q_shape, w_shape in (((64, 512), (64, 4)), ((64, 4, 128), (1, 4)),
                             ((64, 4, 128), (64, 1)), ((64, 4, 128), (4,))):
        def wrong_shape(block):
            if len(block) == 64:
                return np.zeros(q_shape), np.zeros(w_shape)
            return np.zeros((1, 4, 128)), np.zeros((1, 4))
        with np.testing.assert_raises_regex(ValueError, 'invalid query projection layout'):
            check_device_queries(path, rows, wrong_shape)
    print('PASS synthetic query_projection_layout rejected=4')

    # A finite FP64 head weight can exceed the range of the captured
    # FP32 row. Do not turn this into an unrelated capture mismatch.
    path.write_bytes(raw)
    for label in ('query projection', 'head weight'):
        for sign in (-1., 1.):
            def overflow(block):
                q, weights = project(block)
                q = q.astype(np.float64)
                if len(block) == 1:
                    target = q if label == 'query projection' else weights
                    target.flat[-1] = sign * 2.**128
                return q, weights

            with redirect_stdout(io.StringIO()) as log:
                with np.testing.assert_raises_regex(ValueError, f'nonfinite FP32 {label}'):
                    check_device_queries(path, rows, overflow)
            require(not log.getvalue(), 'published invalid reference query')
    with redirect_stdout(io.StringIO()):
        check_device_queries(path, rows, project)
    print('PASS synthetic query_capture_overflow rejected=4 retry=1')



def test_device_scales(root):
    path, history = root/'qk_scales', root/'scale_input'
    # Unit variance makes each group's peak just below its gain. The last
    # row has zero variance, leaving only the bias in the final group.
    x = np.ones((65, 3072), dtype='<f4')
    x[:, 1::2] = -1
    x[-1] = 0
    x.tofile(history)
    rows = history_rows(history)
    gain = np.tile([1., 2., 4.], 32).repeat(32)
    bias = np.zeros(3072)
    bias[-1] = -449
    expected = np.zeros((65, 98), dtype='<f4')
    expected[:-1, :96] = gain[::32] / 256
    expected[:, 95] = 2
    expected[:-1, 96:] = [1, .75]
    expected[-1, 96:] = [0, 1]
    keys = np.zeros((65, 128), dtype='<f4')
    keys[:-1, -1] = -336
    scales = np.stack((dynamic(keys)[0], page_keys(keys)[0]))

    def verify(target=path, sources=()):
        check_device_scales(target, rows, gain, bias, scales, sources=sources)

    alias = root/'scale_alias'
    os.link(history, alias)
    with np.testing.assert_raises_regex(ValueError, 'expected separate scale capture'):
        verify(alias)
    raw = expected.tobytes()
    for invalid in (raw[:-1], raw + b'x'):
        path.write_bytes(invalid)
        with np.testing.assert_raises_regex(ValueError, 'invalid device scale length'):
            verify()
    with np.testing.assert_raises_regex(ValueError, 'expected separate scale capture'):
        verify(sources=(None, path))
    actual = expected.copy()
    for col, bad in ((95, np.nan), (96, np.inf), (97, -np.inf)):
        actual[64, col] = bad
        actual.tofile(path)
        with np.testing.assert_raises_regex(ValueError, f'nonfinite device scale row=64 col={col}'):
            verify()
        actual[64, col] = expected[64, col]
    actual[-1, 1], actual[-1, -1] = -0., np.inf
    actual.tofile(path)
    with np.testing.assert_raises_regex(ValueError,
            'nonfinite device scale row=64 col=97 prior mismatch row=64 col=1$'):
        verify()
    actual[-1] = expected[-1]
    actual[63, 95] = np.nextafter(np.float32(2), np.float32(0))
    actual[64, 96:] = [np.inf, np.nan]
    actual.tofile(path)
    with np.testing.assert_raises_regex(ValueError,
            'nonfinite device scale row=64 col=96 prior mismatch row=63 col=95'):
        verify()
    actual[64, 96:] = expected[64, 96:]
    actual[64, 0] = -0.
    actual[64, 96:] = actual[64, 96:][::-1]
    actual.tofile(path)
    with redirect_stdout(io.StringIO()) as log:
        with np.testing.assert_raises_regex(ValueError, 'device scale bit mismatch'):
            verify()
    report = json.loads(log.getvalue().removeprefix('device_scales '))
    require(report['first'] == dict(row=63, col=95, captured='0x3fffffff', reconstructed='0x40000000')
            and report['peak']['row'] == 64 and report['peak']['col'] == 96
            and report['bit_changes'] == 4 and report['changed'] == 3, 'device scale locations')
    # A sign-only change must fail on its own, even without a numeric peak.
    for col in (0, 96):
        actual = expected.copy()
        actual[64, col] = -0.
        actual.tofile(path)
        with redirect_stdout(io.StringIO()) as log:
            with np.testing.assert_raises_regex(ValueError, 'device scale bit mismatch'):
                verify()
        report = json.loads(log.getvalue().removeprefix('device_scales '))
        require(report['first'] == dict(row=64, col=col, captured='0x80000000', reconstructed='0x0')
                and report['bit_changes'] == 1 and not report['changed']
                and report['max_abs'] == 0 and report['peak'] is None, 'scale sign lost')
    path.write_bytes(raw)
    with redirect_stdout(io.StringIO()) as log:
        verify()
    report = json.loads(log.getvalue().removeprefix('device_scales '))
    require(not report['bit_changes'] and report['sha256'] == hashlib.sha256(raw).hexdigest(),
            'matching device scales rejected')
    print('PASS synthetic device_scales rows=65 width=98 invalid=12 retry=1')


def test_scale_boundaries(root):
    path = root/'boundary_scales'
    # Isolate the last/first lane of adjacent groups. At each power of
    # two, only a peak one FP32 step above the threshold raises the scale.
    rows = np.zeros((65, 3072), dtype='<f4')
    gain, bias = np.ones(3072), np.zeros(3072)
    expected = np.zeros((65, 98), dtype='<f4')
    for group, scale in enumerate(np.exp2(np.arange(-16, 16))):
        peak = np.float32(448 * scale)
        start = 96 * group
        bias[start + 31] = -np.nextafter(peak, np.float32(0))
        bias[start + 32] = np.nextafter(peak, np.float32(np.inf))
        bias[start + 95] = -peak
        expected[:, 3*group:3*group + 3] = [scale, 2*scale, scale]
    expected[:, 96:] = [1, .75]
    scales = expected[:, 96:].T.copy()

    def verify():
        check_device_scales(path, rows, gain, bias, scales, sources=())

    swapped = expected.copy()
    swapped[63:, 96:] = expected[63:, 96:][:, ::-1]
    swapped.tofile(path)
    with redirect_stdout(io.StringIO()) as log:
        with np.testing.assert_raises_regex(ValueError, 'device scale bit mismatch'):
            verify()
    report = json.loads(log.getvalue().removeprefix('device_scales '))
    require(report['bit_changes'] == 4 and report['max_abs'] == .25
            and report['first'] == report['peak'] == dict(row=63, col=96, captured='0x3f400000',
                                                         reconstructed='0x3f800000'),
            'equal K scale errors must retain the earliest peak')
    # A later invalid input must suppress even a partial mismatch report.
    def reject(message, reference=scales):
        with redirect_stdout(io.StringIO()) as log:
            with np.testing.assert_raises_regex(ValueError, message):
                check_device_scales(path, rows, gain, bias, reference, sources=())
        require(not log.getvalue(), 'partial scale report after invalid input')

    # In particular a singleton format or tail can silently broadcast.
    for invalid in (scales.T, scales[:1], scales[:, :1], scales[:, :-1]):
        reject('invalid reference key scales', invalid)
    for pos, bad in ((0, np.inf), (64, np.nan)):
        rows[pos, 0] = bad
        reject('nonfinite scale history')
        rows[pos, 0] = 0
    # A single outlier on the tail row has normalized magnitude > 1.
    # All operands are finite, only the final cast to FP32 overflows.
    rows[64, -1] = 1
    gain[-1] = np.finfo(np.float32).max
    with np.errstate(over='ignore'):
        reject('nonfinite query input')
    rows[64, 0] = np.nan
    swapped[64, 97] = np.inf
    swapped.tofile(path)
    reject('nonfinite device scale row=64 col=97')
    rows[64] = 0
    gain[-1] = 1
    expected.tofile(path)
    with redirect_stdout(io.StringIO()) as log:
        verify()
    report = json.loads(log.getvalue().removeprefix('device_scales '))
    require(report['bit_changes'] == 0 and report['rows'] == 65, 'scale boundary retry')

    # Both sides of the tile boundary have nonzero Q groups. Flipping the
    # sign of a unit-variance row changes each peak from ~1.125 to ~0.625
    # (times its gain factor), straddling 448 / 512 without a tie.
    rows[:, ::2], rows[:, 1::2] = 1, -1
    rows[64] *= -1
    factors = np.tile([1., 2., 4.], 32)
    gain.fill(0)
    bias.fill(0)
    gain[::32], bias[::32] = .875 * factors, .25 * factors
    expected[:64, :96], expected[64, :96] = factors / 256, factors / 512
    swapped = expected.copy()
    swapped[[63, 64], :96] = expected[[64, 63], :96]
    swapped.tofile(path)
    with redirect_stdout(io.StringIO()) as log:
        with np.testing.assert_raises_regex(ValueError, 'device scale bit mismatch'):
            verify()
    report = json.loads(log.getvalue().removeprefix('device_scales '))
    require(report['bit_changes'] == report['changed'] == 192 and report['max_abs'] == 4 / 512
            and report['first'] == dict(row=63, col=0, captured='0x3b000000', reconstructed='0x3b800000')
            and report['peak'] == dict(row=63, col=2, captured='0x3c000000', reconstructed='0x3c800000'),
            'Q group swap lost the first or peak position')
    expected.tofile(path)
    with redirect_stdout(io.StringIO()):
        verify()
    print('PASS synthetic scale_boundaries groups=96 key_swaps=2 query_swaps=96 invalid_inputs=8 retry=2')


def test_device_keys(root):
    path = root/'normalized_keys'
    keys = np.zeros((513, 128), dtype='<f4')
    keys[:, 0] = 1
    keys[-1, 0] = 2
    scales = np.full((2, len(keys)), -1, dtype='<f4')

    def verify():
        return rank_prefix(np.eye(4, 128), np.ones(4), keys, lambda b: b,
                           key_scales=scales, device_keys=path)

    raw = keys.tobytes()
    for invalid in (raw[:-1], raw + b'x'):
        path.write_bytes(invalid)
        with np.testing.assert_raises_regex(ValueError, 'invalid device key length'):
            verify()
    actual = keys.copy()
    for bad in (np.inf, -np.inf, np.nan):
        actual[-1, -1] = bad
        actual.tofile(path)
        with np.testing.assert_raises_regex(ValueError, 'nonfinite device key row=512 col=127'):
            verify()

    actual[-1, 1], actual[-1, -1] = -0., np.inf
    actual.tofile(path)
    with np.testing.assert_raises_regex(ValueError,
            'nonfinite device key row=512 col=127 prior mismatch row=512 col=1$'):
        verify()
    actual[-1] = keys[-1]
    actual[511, 127] = -0.
    actual[512, 0] = np.nan
    actual.tofile(path)
    with np.testing.assert_raises_regex(ValueError,
            'nonfinite device key row=512 col=0 prior mismatch row=511 col=127'):
        verify()
    require((scales == -1).all(), 'published scales after a failed key tile')
    for value in (2., 8., np.nextafter(np.float32(0), np.float32(1))):
        actual[-1, 0] = value
        actual.tofile(path)
        with redirect_stdout(io.StringIO()) as log:
            with np.testing.assert_raises_regex(ValueError, 'device key bit mismatch'):
                verify()
        report = json.loads(log.getvalue().removeprefix('device_keys '))
        require(report['first'] == dict(row=511, col=127, captured='0x80000000', reconstructed='0x0')
                and report['sha256'] == hashlib.sha256(actual).hexdigest(), 'lost signed-zero change')
        if value == 2:
            require(report['bit_changes'] == 1 and report['peak'] is None
                    and not any(report['scale_first'].values()), 'signed-zero key diagnosis')
        elif value == 8:
            require(report['bit_changes'] == 2 and report['changed'] == 1
                    and report['peak']['row'] == 512 and report['max_abs'] == 6
                    and all(v['row'] == 512 for v in report['scale_first'].values()),
                    'key peak or derived scale mismatch')
        else:
            require(report['scale_first']['page']['error'] == 'page scale underflow',
                    'lost derived scale error')
    require((scales == -1).all(), 'published scales after device key failure')
    path.write_bytes(raw)
    with redirect_stdout(io.StringIO()) as log:
        _, order = verify()
    report = json.loads(log.getvalue().removeprefix('device_keys '))
    require(not report['bit_changes'] and report['first'] is None and report['rows'] == len(keys),
            'invalid matching key report')
    np.testing.assert_array_equal(order, [[512, *range(512)]] * 2)
    for i, fmt in enumerate((dynamic, page_keys)):
        np.testing.assert_array_equal(scales[i], fmt(keys)[0])
    print('PASS synthetic device_keys rows=513 invalid=10 retry=1 formats=2')


def test_index_slot_exchange(root):
    # Eight independent WK views see the same FP32 reader. Each balanced
    # pair has a different channel, but identical scales and visible score.
    path = root/'slot_keys'
    x = np.zeros((17, 3072), dtype='<f4')
    x[15:, -1] = [1., -2.]
    wk = np.zeros((128, 3072))
    gain, bias = np.ones(128), np.zeros(128)
    bias[0] = 16.
    q, weights = np.eye(4, 128), np.ones(4)
    captures = []
    for slot in range(8):
        wk[:, -1] = 0
        wk[4 + 2*slot:6 + 2*slot, -1] = [1., -1.]
        projected = normalized_keys(x, wk, gain, bias).astype('<f4')
        expected = np.zeros_like(projected)
        expected[:, 0] = 16
        for token, value in ((15, 1.), (16, -2.)):
            amplitude = value / math.sqrt(value**2 / 64 + 1e-6)
            expected[token, 4 + 2*slot:6 + 2*slot] = [amplitude, -amplitude]
        np.testing.assert_array_equal(projected.view('<u4'), expected.view('<u4'))
        captures.append(expected)

    for slot, expected in enumerate(captures):
        scales = np.stack([fmt(expected)[0] for fmt in (dynamic, page_keys)])
        for source, captured in enumerate(captures):
            captured.tofile(path)
            with redirect_stdout(io.StringIO()) as log:
                capture = DeviceKeys(path, len(x))
                capture.compare(slice(0, len(x)), expected, scales)
                if source == slot:
                    capture.finish()
                else:
                    with np.testing.assert_raises_regex(ValueError, 'device key bit mismatch'):
                        capture.finish()
            report = json.loads(log.getvalue().removeprefix('device_keys '))
            require(not any(report['scale_first'].values()), 'slot scales diverged')
            if source != slot:
                require(report['first']['row'] == 15 and report['bit_changes'] == 8,
                        'missed slot exchange at page boundary')
        values, order = rank_prefix(q, weights, expected, lambda b: b)
        for row, ranked in zip(values, order):
            np.testing.assert_array_equal(row, 16 / math.sqrt(512))
            np.testing.assert_array_equal(ranked, np.arange(17))
        # A page-boundary swap within the same slot also preserves scales,
        # scores and ranking. Only the independent K projection can see it.
        swapped = expected.copy()
        swapped[[15, 16]] = expected[[16, 15]]
        swapped.tofile(path)
        with redirect_stdout(io.StringIO()) as log:
            with np.testing.assert_raises_regex(ValueError, 'device key bit mismatch'):
                rank_prefix(q, weights, expected, lambda b: b, device_keys=path)
        report = json.loads(log.getvalue().removeprefix('device_keys '))
        require(report['first']['row'] == 15 and report['first']['col'] == 4 + 2*slot
                and report['bit_changes'] == 4 and not any(report['scale_first'].values()),
                'lost within-slot page exchange')
        # A one-ulp peak error on the next page is invisible to the pow2
        # scale. The direct page scale must still identify the changed row.
        drift = expected.copy()
        drift[16, 0] = np.nextafter(np.float32(16), np.float32(np.inf))
        drift.tofile(path)
        with redirect_stdout(io.StringIO()) as log:
            with np.testing.assert_raises_regex(ValueError, 'device key bit mismatch'):
                rank_prefix(q, weights, expected, lambda b: b, device_keys=path)
        report = json.loads(log.getvalue().removeprefix('device_keys '))
        first = report['scale_first']
        require(report['bit_changes'] == 1 and report['first']['col'] == 0
                and first['pow2'] is None and first['page']['row'] == 16
                and int(first['page']['captured'], 16) == int(first['page']['expected'], 16) + 1,
                'missed one-ulp page scale drift')
    print('PASS synthetic index_slot_exchange matched=8 rejected=56 page_swaps=8 scale_drift=8 rows=17 formats=2')


def test_query_slot_exchange(root):
    # Route each synthetic slot through its own input group. Compensating
    # head weights make even a complete Q + weights swap invisible to rank.
    rows = np.zeros((8, 3072), dtype='<f4')
    w = np.zeros((512, 3072), dtype='<f4')
    scales = np.ones((512, 96), dtype='<f4')
    gains = np.exp2(np.arange(-16, 16, dtype='<f4').reshape(8, 4))
    for slot in range(8):
        rows[slot, 32 * slot] = 1
        for head in range(4):
            col = 128 * head + head
            w[col, 32 * slot] = scales[col, slot] = gains[slot, head]
    q = queries(rows, w, scales)
    expected = np.eye(4, 128, dtype='<f4')[None] * gains[:, :, None]
    np.testing.assert_array_equal(q, expected)
    weights = 1 / gains
    keys = np.zeros((17, 128), dtype='<f4')
    keys[:, :4] = 1
    keys[15, :4] = 2
    path = root/'slot_queries'
    for slot in range(8):
        values, order = rank_prefix(q[slot], weights[slot], keys, lambda b: b)
        for score, ranked in zip(values, order):
            np.testing.assert_array_equal(score, keys[:, 0].astype(float) * 4 / math.sqrt(512))
            np.testing.assert_array_equal(ranked, [15, *range(15), 16])
        # Only the first row of the next page comes from a different slot.
        source = np.full((17, 1), slot)

        def project(block):
            indices = block[:, 0].astype(int)
            return q[indices], weights[indices]

        for other in range(8):
            capture = source[:, 0].copy()
            capture[-1] = other
            np.column_stack((expected[capture].reshape(17, 512), weights[capture])).tofile(path)
            with redirect_stdout(io.StringIO()) as log:
                if slot == other:
                    check_device_queries(path, source, project)
                    continue
                with np.testing.assert_raises_regex(ValueError, 'device query bit mismatch'):
                    check_device_queries(path, source, project)
            report = json.loads(log.getvalue().removeprefix('device_queries '))
            require(report['first']['row'] == 16 and report['first']['col'] == 0
                    and report['bit_changes'] == 8, 'missed page-boundary query slot exchange')
    print('PASS synthetic query_slot_exchange matched=8 rejected=56 rows=17 formats=2')


def test_evicted_capture(root):
    # The last row loses a 2,049-way tie. Its key must still be checked,
    # including bits outside every query head's support.
    path = root/'evicted_keys'
    keys = np.zeros((2049, 128), dtype='<f4')
    keys[:, 0] = 16
    keys[-1, -1] = -8
    scales = np.full((2, len(keys)), -1, dtype='<f4')
    heads = np.full_like(scales, -2)

    def rank():
        return rank_prefix(np.eye(4, 128), np.ones(4), keys, lambda b: b,
                           key_scales=scales, head_scores=heads, device_keys=path)

    stale = keys.copy()
    stale[-1] = stale[-2]
    stale.tofile(path)
    with redirect_stdout(io.StringIO()) as log:
        with np.testing.assert_raises_regex(ValueError, 'device key bit mismatch'):
            rank()
    report = json.loads(log.getvalue().removeprefix('device_keys '))
    require(report['first']['row'] == 2048 and report['first']['col'] == 127
            and report['bit_changes'] == 1 and not any(report['scale_first'].values()),
            'lost evicted key mismatch')
    require((scales == -1).all() and (heads == -2).all(), 'published failed capture')
    keys.tofile(path)
    with redirect_stdout(io.StringIO()):
        values, order = rank()
    np.testing.assert_array_equal(order, [np.arange(2048)] * 2)
    np.testing.assert_array_equal(values, 16 / math.sqrt(512))
    np.testing.assert_array_equal(heads, values.astype('<f4'))
    np.testing.assert_array_equal(scales[0], np.float32(1/16))
    np.testing.assert_array_equal(scales[1], np.float32(16/448))
    print('PASS synthetic evicted_capture rows=2049 rejected=1 retry_formats=2')


def test_history_report(root):
    # The two digests are logged before checking the requested device rank.
    # Keep both orders available, even when the captured scores match exactly.
    keys = np.zeros((3, 128), dtype='<f4')
    keys[:, 0] = (1., 1.05, 0.)
    scales = np.empty((2, 3), dtype='<f4')
    heads = np.empty_like(scales)
    values, orders = rank_prefix(np.eye(4, 128), np.array([1., 0., 0., 0.]),
                                 keys, lambda block: block, key_scales=scales, head_scores=heads)
    np.testing.assert_array_equal(orders, [[0, 1, 2], [1, 0, 2]])
    ranks, score_file = root/'history_order', root/'history_scores'
    for i, fmt in enumerate(('pow2', 'page')):
        orders[i].astype('<u4').tofile(ranks)
        values[i].astype('<f4').tofile(score_file)
        with redirect_stdout(io.StringIO()) as log:
            report_history('synthetic', keys, values, orders, scales, heads,
                           (fmt, ranks), score_file, None)
        require(f'supplied_order match=true format={fmt} count=3' in log.getvalue(),
                'missing history rank receipt')
        orders[i, ::-1].astype('<u4').tofile(ranks)
        with redirect_stdout(io.StringIO()), np.testing.assert_raises_regex(ValueError, 'rank=0'):
            report_history('synthetic', keys, values, orders, scales, heads,
                           (fmt, ranks), None, None)
    print('PASS synthetic history_report formats=2 reversed=2')


def test_device_files(root):
    ranks, score_file, scale_file = root/'order', root/'scores', root/'scales'
    keys = np.zeros((2050, 128), dtype='<f4')
    keys[:, 0] = 2
    keys[512, 0] = 4
    keys[-2:, 0] = [1, .525]
    scales = np.empty((2, len(keys)), dtype='<f4')
    heads = np.empty_like(scales)
    values, order = rank_prefix(np.eye(4, 128), np.array([1., 0., 0., 0.]),
                                keys, lambda block: block, key_scales=scales, head_scores=heads)
    positions = np.array([512, *range(512), *range(513, 2048)], dtype='<u4')
    positions.tofile(ranks)
    # A one-bit error outside both top-k lists can leave both scales
    # and every dot product unchanged. Compare the raw K regardless.
    key_file = root/'unranked_keys'
    require(not (order == 2048).any(), 'key fixture lost its unranked row')
    damaged = keys.copy()
    damaged.view('<u4')[2048, 127] ^= 1
    for data, first in ((damaged, (2048, 127)), (keys.byteswap(), (0, 0))):
        data.tofile(key_file)
        with redirect_stdout(io.StringIO()) as log:
            with np.testing.assert_raises_regex(ValueError, 'device key bit mismatch'):
                rank_prefix(np.eye(4, 128), np.array([1., 0., 0., 0.]), keys, lambda b: b,
                            device_keys=key_file)
        report = json.loads(log.getvalue().removeprefix('device_keys '))
        require((report['first']['row'], report['first']['col']) == first, 'wrong first key')
        if data is damaged:
            require(report['bit_changes'] == 1 and not any(report['scale_first'].values()),
                    'unranked bit change affected scales')
    print('PASS synthetic unranked_key_bit endian_swap invalid=2')
    for fmt, divisor in (('pow2', 256), ('page', 448)):
        peaks = keys[:, 0].copy()
        if fmt == 'pow2':
            # At scale 1/512, .525 rounds to the E4M3 level 256.
            peaks[-1] = .5
        scales_by_pos = peaks / np.float32(divisor)
        scores_by_pos = (peaks.astype(np.float64) / math.sqrt(512)).astype('<f4')
        scales_by_pos.tofile(scale_file)
        scores_by_pos.tofile(score_file)

        def verify(score=score_file, scale=scale_file):
            check_device_files((fmt, ranks), score, scale, values, order, scales,
                               heads if score else None)

        # Omitted captures must not produce positive diagnostics. Supplying
        # either optional file must never bypass the mandatory rank check.
        swapped_ranks = positions.copy()
        swapped_ranks[-2:] = positions[-2:][::-1]
        for score, scale in product((None, score_file), (None, scale_file)):
            with redirect_stdout(io.StringIO()) as log:
                verify(score, scale)
            supplied = [label for path, label in ((scale, 'supplied_key_scales'),
                                                  (score, 'supplied_scores'),
                                                  (ranks, 'supplied_order')) if path]
            require([line.split()[0] for line in log.getvalue().splitlines()] == supplied,
                    'unexpected file checks')
            swapped_ranks.tofile(ranks)
            with redirect_stdout(io.StringIO()) as log:
                with np.testing.assert_raises_regex(ValueError, 'order mismatch rank=2046 '):
                    verify(score, scale)
            require('supplied_' not in log.getvalue(), 'accepted permuted ranking')
            positions.tofile(ranks)
        # Cross the tile boundary and then swap only rows outside top-k.
        for pos in (511, 2048):
            for path, data, error in (
                    (scale_file, scales_by_pos, f'key scale mismatch position={pos} '),
                    (score_file, scores_by_pos, 'order mismatch rank=0 ' if pos == 511
                     else 'device score mismatch position=2048 ')):
                swapped = data.copy()
                swapped[pos:pos+2] = data[pos:pos+2][::-1]
                swapped.tofile(path)
                with redirect_stdout(io.StringIO()) as log:
                    with np.testing.assert_raises_regex(ValueError, error):
                        verify()
                require('supplied_' not in log.getvalue(), 'accepted permuted capture')
                data.tofile(path)
    print('PASS synthetic device_files formats=2 rows=2050 valid=8 bad_ranks=8 swapped_pairs=8')


def test_first_eviction_widths():
    # Long score storage grows by a word but the rank buffer stops at
    # 2048. A losing tail makes a truncated score capture look plausible.
    for n in (2047, 2048, 2049, 2050):
        count = min(n, 2048)
        ids = np.arange(count, dtype='<u4').tobytes()
        reference = np.zeros(n, dtype=np.float64)
        scores = reference.astype('<f4').tobytes()
        check_device_scores(scores, ids, reference)
        for bad in (scores[:-4], scores + bytes(4)):
            with np.testing.assert_raises_regex(ValueError, 'invalid score length'):
                check_device_scores(bad, ids, reference)
        for bad in (ids[:-4], ids + count.to_bytes(4, 'little')):
            with np.testing.assert_raises_regex(ValueError, 'invalid rank length'):
                check_device_scores(scores, bad, reference)
    print('PASS synthetic first_eviction_widths lengths=2047..2050 wrong_scores=8 wrong_ranks=8')

    # Reset at exactly the same width. A single step above the tie
    # promotes the previously excluded last row ahead of all 2048 others.
    tied = np.ones(2049, dtype='<f4')
    promoted = tied.copy()
    promoted[-1] = np.nextafter(np.float32(1), np.float32(2))
    first = np.arange(2048, dtype='<u4').tobytes()
    second = np.array([2048, *range(2047)], dtype='<u4').tobytes()
    for current, rank, previous, old_rank in (
            (promoted, second, tied, first), (tied, first, promoted, second)):
        reference = current.astype(np.float64)
        with np.testing.assert_raises_regex(ValueError, 'order mismatch rank=0 '):
            check_device_scores(current.tobytes(), old_rank, reference)
        with np.testing.assert_raises_regex(ValueError, 'device score mismatch position=2048 '):
            check_device_scores(previous.tobytes(), old_rank, reference)
        check_device_scores(current.tobytes(), rank, reference)
    print('PASS synthetic first_eviction_reset stale_rank=2 stale_pair=2 restored=2')

    # Shorten across a page boundary. The old winner is still in range
    # and ties the new winner numerically. Its positive sign cannot give
    # it priority over the earlier negative zero at the previous page end.
    longer = np.full(2065, -1, dtype='<f4')
    longer[:2047] = 1
    longer[2048] = 0.
    shorter = longer[:2049].copy()
    shorter[2047] = -0.
    earlier = np.arange(2048, dtype='<u4').tobytes()
    later = np.array([*range(2047), 2048], dtype='<u4').tobytes()
    for row, valid, stale in ((shorter, earlier, later), (longer, later, earlier)):
        reference = row.astype(np.float64)
        check_device_scores(row.tobytes(), valid, reference)
        with np.testing.assert_raises_regex(ValueError, 'order mismatch rank=2047 '):
            check_device_scores(row.tobytes(), stale, reference)
    print('PASS synthetic signed_zero_reset lengths=2049,2065 stale_last_seat=2')


def test_wide_key_cutoff():
    # Rows 0 and 65536 have the same low bits. Only the last position
    # falls in a singleton tile. Run both quantizers and four-head scoring,
    # not just the order checker on a precomputed vector.
    peaks = np.zeros(65537, dtype='<f4')
    peaks[1:2048] = 2
    peaks[[0, -1]] = [1, 1.05]

    def project(block):
        keys = np.zeros((len(block), 128), dtype='<f4')
        keys[:, -1] = block
        return keys

    query = np.zeros((4, 128), dtype='<f4')
    query[3, -1] = 2
    scales = np.empty((2, len(peaks)), dtype='<f4')
    values, order = rank_prefix(query, np.array([0., 0., 0., 2.]), peaks, project,
                                key_scales=scales)
    for fmt, winner in enumerate((0, 65536)):
        expected = np.array([*range(1, 2048), winner], dtype='<u4')
        np.testing.assert_array_equal(order[fmt], expected)
        restored = peaks.copy()
        if fmt == 0:
            restored[-1] = 1
            steps = restored / np.float32(256)
        else:
            steps = np.where(peaks == 0, np.float32(1), peaks / np.float32(448))
            restored = np.where(peaks == 0, np.float32(0), steps * np.float32(448))
        np.testing.assert_array_equal(scales[fmt], steps)
        scores = 4 * restored.astype(np.float64) / math.sqrt(512)
        np.testing.assert_array_equal(values[fmt], scores)
        check_device_scores(scores.astype('<f4').tobytes(), expected.tobytes(), values[fmt])
    delta = key_difference(values, order, scales)
    require(delta['first_score']['position'] == 65536 and delta['first_rank'] == 2047 and
            [v['position'] for v in delta['positions']] == [0, 65536], 'wide cutoff mismatch')
    print('PASS synthetic wide_key_cutoff rows=65537 pow2=0 page=65536')

    # Simulate reading row zero for the final key. Scores and ranks then
    # agree with each other, and even pass the pow2 control. Page validation
    # must report the absolute position independently for both streams.
    stale_scores = values[1].astype('<f4')
    stale_scores[-1] = stale_scores[0]
    stale_steps = scales[1].copy()
    stale_steps[-1] = stale_steps[0]
    stale_order = order[0].astype('<u4').tobytes()
    check_device_scores(stale_scores.tobytes(), stale_order, values[0])
    with np.testing.assert_raises_regex(ValueError, 'device score mismatch position=65536 '):
        check_device_scores(stale_scores.tobytes(), stale_order, values[1])
    with np.testing.assert_raises_regex(ValueError, 'key scale mismatch position=65536 '):
        check_key_scales(stale_steps.tobytes(), scales[1])
    print('PASS synthetic wrapped_key_capture pow2_control=1 page_rejections=2')

    # Reserve the final prediction at 256K. Four keys share the same
    # low 16 bits; two survive, but the survivors differ by format.
    peaks = np.zeros(262143, dtype='<f4')
    peaks[:2046] = 2
    positions = [65534, 131070, 196606, 262142]
    peaks[positions] = [1, 1.01, 1.02, 1.05]
    scales = np.empty((2, len(peaks)), dtype='<f4')
    values, order = rank_prefix(query, np.array([0., 0., 0., 2.]), peaks, project,
                                key_scales=scales)
    for fmt, survivors in enumerate((positions[:2], positions[-2:][::-1])):
        expected = np.array([*range(2046), *survivors], dtype='<u4')
        np.testing.assert_array_equal(order[fmt], expected)
        steps = (np.full(4, 1/256, dtype='<f4') if fmt == 0 else
                 peaks[positions] / np.float32(448))
        np.testing.assert_array_equal(scales[fmt, positions], steps)
        restored = steps * (256 if fmt == 0 else 448)
        scores = 4 * restored.astype(np.float64) / math.sqrt(512)
        np.testing.assert_array_equal(values[fmt, positions], scores)
        check_device_scores(values[fmt].astype('<f4').tobytes(), expected.tobytes(), values[fmt])
    print('PASS synthetic reserved_256k low16_aliases=4 different_survivors=2')

    # Swap just the two page-format losers. Both top-k lists remain
    # unchanged and the two pow2 scores/scales are indistinguishable.
    a, b = positions[:2]
    for fmt in range(2):
        stale = values[fmt].astype('<f4')
        steps = scales[fmt].copy()
        stale[[a, b]] = stale[[b, a]]
        steps[[a, b]] = steps[[b, a]]
        ranked = order[fmt].astype('<u4').tobytes()
        if fmt == 0:
            check_device_scores(stale.tobytes(), ranked, values[fmt])
            check_key_scales(steps.tobytes(), scales[fmt])
        else:
            with np.testing.assert_raises_regex(ValueError, f'device score mismatch position={a} '):
                check_device_scores(stale.tobytes(), ranked, values[fmt])
            with np.testing.assert_raises_regex(ValueError, f'key scale mismatch position={a} '):
                check_key_scales(steps.tobytes(), scales[fmt])
    print('PASS synthetic wrapped_loser_swap unchanged_order=2 page_rejections=2')


def test_long_device_order():
    # The resident path reserves one logical token for the last prediction.
    # Full-page standalone rankings remain separate controls at every tier.
    # Truncating the winning ID to 16 bits still yields a legal, unique ID.
    limits = (8192, 32768, 131072, 262144)
    for limit, reserved in product(limits, (1, 0)):
        n = limit - reserved
        mid = n // 2
        scores = np.zeros(n, dtype='<f4')
        scores[:2045] = 1
        scores[[mid, mid + 1, n - 1]] = [2, 2, 3]
        scores[[mid - 1, n - 2]] = [-1, -2]
        order = np.array([n - 1, mid, mid + 1, *range(2045)], dtype='<u4')
        reference = scores.astype(np.float64)
        raw = scores.tobytes()
        check_device_scores(raw, order.tobytes(), reference)
        if reserved:
            # Charging the prediction as another page lane is wrong even
            # if its zero score cannot affect any of the returned IDs.
            with np.testing.assert_raises_regex(ValueError, 'invalid score length'):
                check_device_scores(raw + bytes(4), order.tobytes(), reference)
            future = order.copy()
            future[0] = n
            with np.testing.assert_raises_regex(ValueError, 'future position'):
                check_device_scores(raw, future.tobytes(), reference)
        for rank, replacement in ((0, (n - 1) & 0xffff if n > 65536 else n - 17),
                                  (1, mid + 1), (2047, n - 2)):
            wrong = order.copy()
            if rank == 1:
                wrong[2] = mid
            wrong[rank] = replacement
            with np.testing.assert_raises_regex(ValueError, f'order mismatch rank={rank} '):
                check_device_scores(raw, wrong.tobytes(), reference)
        # Moving either unselected score leaves the full top-k unchanged.
        # Exercise both a dropped word and length-preserving duplicates.
        for pos in (mid - 1, n - 2):
            with np.testing.assert_raises_regex(ValueError, 'invalid score length'):
                check_device_scores(raw[:4*pos] + raw[4*pos+4:], order.tobytes(), reference)
            damaged = scores.copy()
            damaged[pos] = damaged[pos - 1]
            with np.testing.assert_raises_regex(ValueError, f'device score mismatch position={pos} '):
                check_device_scores(damaged.tobytes(), order.tobytes(), reference)
        for pos, bad in ((mid, np.inf), (n - 1, -np.inf), (n - 1, np.nan)):
            damaged = scores.copy()
            damaged[[mid - 1, pos]] = [-.5, bad]
            error = f'nonfinite device score position={pos} prior mismatch position={mid - 1}$'
            with np.testing.assert_raises_regex(ValueError, error):
                check_device_scores(damaged.tobytes(), order.tobytes(), reference)
            damaged[mid - 1] = -1
            with np.testing.assert_raises_regex(ValueError, f'nonfinite device score position={pos}$'):
                check_device_scores(damaged.tobytes(), order.tobytes(), reference)
        # A new request of identical length swaps the two leading scores.
        # The old scores and ranks still agree with each other, so only the
        # new independent reference can catch a complete stale pair.
        next_scores = scores.copy()
        next_scores[[mid, n - 1]] = scores[[n - 1, mid]]
        next_reference = next_scores.astype(np.float64)
        next_order = order.copy()
        next_order[:3] = [mid, mid + 1, n - 1]
        with np.testing.assert_raises_regex(ValueError, f'device score mismatch position={mid} '):
            check_device_scores(raw, order.tobytes(), next_reference)
        check_device_scores(next_scores.tobytes(), next_order.tobytes(), next_reference)
        check_device_scores(raw, order.tobytes(), reference)
    print('PASS synthetic long_device_order prefixes=8 rejected=24 prediction_rejections=8')
    print('PASS synthetic long_unselected dropped=16 duplicated=16')
    print('PASS synthetic first_score unselected_prior=24 nonfinite_only=24')
    print('PASS synthetic long_retry stale_pairs=8 fresh_pairs=8 restored=8')

    # Only one slot remains. Across the 16-bit wrap the newer page lane
    # looks smaller if the tie-breaker truncates the absolute position.
    for limit in limits:
        boundary = min(65536, limit // 2)
        scores = np.zeros(limit - 1, dtype='<f4')
        scores[:2047] = 2
        scores[boundary-1:boundary+1] = 1
        scores[-1] = 1
        reference = scores.astype(np.float64)
        order = np.array([*range(2047), boundary - 1], dtype='<u4')
        check_device_scores(scores.tobytes(), order.tobytes(), reference)
        wrong = order.copy()
        wrong[-1] = boundary
        error = f'order mismatch rank=2047 captured={boundary} expected={boundary - 1}'
        with np.testing.assert_raises_regex(ValueError, error):
            check_device_scores(scores.tobytes(), wrong.tobytes(), reference)

        # A single FP32 step on the last committed row moves only the
        # last seat. A matching but stale score/rank pair must also fail.
        tail = len(scores) - 1
        promoted = scores.copy()
        promoted[tail] = np.nextafter(np.float32(1), np.float32(2))
        updated = order.copy()
        updated[-1] = tail
        for current, rank, stale, old in ((promoted, updated, scores, order),
                                           (scores, order, promoted, updated)):
            reference = current.astype(np.float64)
            check_device_scores(current.tobytes(), rank.tobytes(), reference)
            with np.testing.assert_raises_regex(ValueError, 'order mismatch rank=2047 '):
                check_device_scores(current.tobytes(), old.tobytes(), reference)
            with np.testing.assert_raises_regex(ValueError, f'device score mismatch position={tail} '):
                check_device_scores(stale.tobytes(), old.tobytes(), reference)
    print('PASS synthetic final_page_tie reserved_prefixes=4 rejected=4')
    print('PASS synthetic tail_score_step stale_rank=8 stale_pair=8 fresh=8')


def test_mapped_alias(root):
    path, link = root/'mapped_keys', root/'mapped_link'
    keys = np.ones((2, 128), dtype='<f4')
    keys.tofile(path)
    os.link(path, link)
    rows = np.memmap(path, mode='r', dtype='<f4', shape=keys.shape)
    # Reversed plain ndarray views hide both the mapping and its offset.
    out = np.asarray(np.memmap(link, mode='r+', offset=4, dtype='<f4', shape=(2, 4)))[:, ::-2]
    q, weights = np.eye(4, 128), np.ones(4)
    for history, capture in ((rows, None), (keys, path)):
        with np.testing.assert_raises_regex(ValueError, 'diagnostic output overlaps ranking input'):
            rank_prefix(q, weights, history, lambda b: b, device_keys=capture, key_scales=out)
    peer = np.memmap(path, mode='r+', dtype='<f4', shape=(2, 4))
    with np.testing.assert_raises_regex(ValueError, 'overlapping diagnostic outputs'):
        rank_prefix(q, weights, keys, lambda b: b, key_scales=out, head_scores=peer[:, ::2])
    require(path.read_bytes() == keys.tobytes(), 'modified mapped key evidence')
    values, _ = rank_prefix(q, weights, keys, lambda b: b, key_scales=out, head_scores=peer[:, 1::2])
    np.testing.assert_array_equal(peer[:, 1::2], values.astype('<f4'))
    np.testing.assert_array_equal(out, np.stack([fmt(keys)[0] for fmt in (dynamic, page_keys)]))
    print('PASS synthetic mapped_alias rejected=3 disjoint_retry=1')


def test_rank_aliases(root):
    # One zero key produces identical bytes for the pow2 scale, score
    # and sole position. Check file identity without rejecting equal data.
    paths = [root/name/'zero.bin' for name in ('zero_rank', 'zero_score', 'zero_scale')]
    for path in paths:
        path.parent.mkdir()
        path.write_bytes(bytes(4))
    scales = np.empty((2, 1), dtype='<f4')
    heads = np.empty_like(scales)
    values, order = rank_prefix(np.eye(4, 128), np.ones(4), np.zeros((1, 128)),
                                lambda block: block, key_scales=scales, head_scores=heads)

    def verify(rank, score, scale):
        check_device_files(('pow2', rank), score, scale, values, order, scales, heads)

    for i, j in ((0, 1), (0, 2), (1, 2)):
        linked = paths.copy()
        linked[j] = root/f'zero_link_{i}_{j}'
        os.link(paths[i], linked[j])
        for duplicate in (paths[i], linked[j]):
            pair = paths.copy()
            pair[j] = duplicate
            with redirect_stdout(io.StringIO()) as log:
                with np.testing.assert_raises_regex(ValueError, 'expected separate ranking captures'):
                    verify(*pair)
            require(not log.getvalue(), 'reported a reused ranking capture')
    rank, score, scale = paths
    for path, label in zip(paths, ('rank', 'score', 'key scale')):
        path.write_bytes(bytes(2))
        with redirect_stdout(io.StringIO()) as log:
            with np.testing.assert_raises_regex(ValueError, f'invalid {label} length'):
                verify(*paths)
        require('supplied_' not in log.getvalue(), 'published a partial ranking receipt')
        path.write_bytes(bytes(4))
    for score_file, scale_file in product((score, None), (scale, None)):
        with redirect_stdout(io.StringIO()) as log:
            verify(rank, score_file, scale_file)
        count = 1 + (score_file is not None) + (scale_file is not None)
        require(len(log.getvalue().splitlines()) == count, 'rejected equal independent files')
    print('PASS synthetic rank_aliases rejected=6 truncated=3 independent_combinations=4')


def test_permuted_heads(root):
    # The captured Q contains four 128-wide projections, then four weights.
    # A coordinated swap leaves every score and rank intact, even at cutoff.
    # It must still fail the independent bitwise projection check.
    keys = np.zeros((2049, 128), dtype='<f4')
    keys[:, 0] = 1
    for row, col in ((511, 66), (512, 127), (2047, 33), (2048, 66)):
        keys[row, 0] = 0
        keys[row, col] = 1
    q = np.eye(128, dtype='<f4')[[0, 33, 66, 127]]
    weights = np.array([1, -1, 2, 4], dtype='<f4')
    expected = np.ones(len(keys))
    expected[[511, 512, 2047, 2048]] = [2, 4, -1, 2]
    expected /= math.sqrt(512)
    ranking = [512, 511, 2048, *range(511), *range(513, 2047)]
    key_path, query_path = root/'head_keys', root/'head_queries'
    keys.tofile(key_path)
    capture = np.zeros((len(keys), 516), dtype='<f4')

    def project(block):
        heads = np.zeros((len(block), 4, 128), dtype='<f4')
        coeff = np.zeros((len(block), 4), dtype='<f4')
        last = block[:, 0] == len(keys) - 1
        heads[last], coeff[last] = q, weights
        return heads, coeff

    rows = np.arange(len(keys))[:, None]
    for i, j in ((0, 1), (1, 2), (2, 3), (0, 0)):
        perm = np.arange(4)
        perm[[i, j]] = perm[[j, i]]
        capture[-1, :512] = q[perm].ravel()
        capture[-1, 512:] = weights[perm]
        capture.tofile(query_path)
        with redirect_stdout(io.StringIO()):
            values, order = rank_prefix(capture[-1, :512].reshape(4, 128), capture[-1, 512:],
                                        keys, lambda block: block, device_keys=key_path)
            for scores_by_position, ranked in zip(values, order):
                np.testing.assert_array_equal(scores_by_position, expected)
                np.testing.assert_array_equal(ranked, ranking)
            if i == j:
                check_device_queries(query_path, rows, project, device_keys=key_path)
            else:
                with np.testing.assert_raises_regex(ValueError, 'device query bit mismatch'):
                    check_device_queries(query_path, rows, project, device_keys=key_path)
    print('PASS synthetic permuted_heads rows=2049 formats=2 rejected=3 restored=1')

    # These tied winners straddle the 512-row projection tiles. A stale
    # page can exchange them without changing either scale or the top K.
    keys[511, 1], keys[2048, 1] = -1, 1
    swapped = keys.copy()
    swapped[[511, 2048]] = keys[[2048, 511]]
    swapped.tofile(key_path)
    values, order = rank_prefix(q, weights, swapped, lambda block: block)
    for scores_by_position, ranked in zip(values, order):
        np.testing.assert_array_equal(scores_by_position, expected)
        np.testing.assert_array_equal(ranked, ranking)
    with redirect_stdout(io.StringIO()) as log:
        with np.testing.assert_raises_regex(ValueError, 'device key bit mismatch'):
            rank_prefix(q, weights, keys, lambda block: block, device_keys=key_path)
    report = json.loads(log.getvalue().removeprefix('device_keys '))
    require(report['first']['row'] == 511 and report['first']['col'] == 1
            and report['bit_changes'] == 2 and not any(report['scale_first'].values()),
            'missed cross-tile exchange of equally ranked keys')
    keys.tofile(key_path)
    with redirect_stdout(io.StringIO()):
        rank_prefix(q, weights, keys, lambda block: block, device_keys=key_path)
    print('PASS synthetic tied_key_exchange rows=511,2048 rejected=1 restored=1')


def test_mixed_device_files(root):
    # Both captures are internally valid. Only the page scale breaks the
    # final tie, so the two files differ even at the 2048th selected ID.
    keys = np.zeros((2049, 128), dtype='<f4')
    keys[:, 0] = 2
    keys[-2:, 0] = [1, 1.05]
    scales = np.empty((2, len(keys)), dtype='<f4')
    heads = np.empty_like(scales)
    values, order = rank_prefix(np.eye(4, 128), np.eye(4)[0], keys, lambda block: block,
                                key_scales=scales, head_scores=heads)
    formats = ('pow2', 'page')
    for fmt, divisor, last in (('pow2', 256, 2047), ('page', 448, 2048)):
        peaks = keys[:, 0].copy()
        if fmt == 'pow2':
            peaks[-1] = 1
        np.array([*range(2047), last], dtype='<u4').tofile(root/f'{fmt}.order')
        (peaks / np.float32(divisor)).tofile(root/f'{fmt}.scales')
        (peaks.astype(np.float64) / math.sqrt(512)).astype('<f4').tofile(root/f'{fmt}.scores')

    for fmt, ranks, score, scale in product(formats, repeat=4):
        args = ((fmt, root/f'{ranks}.order'), root/f'{score}.scores', root/f'{scale}.scales',
                values, order, scales, heads)
        with redirect_stdout(io.StringIO()) as log:
            if scale == score == ranks == fmt:
                check_device_files(*args)
                require(f'supplied_order match=true format={fmt} count=2048 ' in log.getvalue(),
                        'missing complete capture')
                continue
            if scale != fmt:
                error = 'key scale mismatch position=0 '
            elif ranks != score:
                error = 'order mismatch rank=2047 '
            else:
                error = 'device score mismatch position=2048 '
            with np.testing.assert_raises_regex(ValueError, error):
                check_device_files(*args)
            require('supplied_' not in log.getvalue(), 'accepted mixed capture')
    print('PASS synthetic mixed_device_files valid=2 rejected=14')


def test_stale_cutoff_scales(root):
    # The only two losers straddle a page and tile boundary. Swapping
    # their peaks leaves every score and rank intact, but one FP32 step
    # above 448 doubles the power-of-two scale.
    keys = np.zeros((2050, 128), dtype='<f4')
    keys[:, 0] = 448
    keys[2047:2049, 0] = 0
    keys[2047:2049, -1] = [np.nextafter(np.float32(448), np.float32(449)), 448]
    ranks, scores_file, scales_file = (root/name for name in ('ids', 'dots', 'steps'))
    old_order = np.array([*range(2047), 2049], dtype='<u4')
    old_scores = (keys[:, 0].astype(np.float64) / math.sqrt(512)).astype('<f4')
    old_order.tofile(ranks)
    old_scores.tofile(scores_file)
    scales = np.empty((2, len(keys)), dtype='<f4')
    heads = np.empty_like(scales)
    for attempt in range(2):
        if attempt:
            previous = scales.copy()
            keys[[2047, 2048]] = keys[[2048, 2047]]
        values, order = rank_prefix(np.eye(4, 128), np.ones(4), keys, lambda block: block,
                                    key_scales=scales, head_scores=heads)
        for i, fmt in enumerate(('pow2', 'page')):
            high = 2 if not i else np.nextafter(np.float32(1), np.float32(2))
            expected = np.ones(len(keys), dtype='<f4')
            expected[2047 + attempt] = high
            np.testing.assert_array_equal(scales[i], expected)
            args = ((fmt, ranks), scores_file, scales_file, values, order, scales, heads)
            with redirect_stdout(io.StringIO()) as log:
                if attempt:
                    previous[i].tofile(scales_file)
                    with np.testing.assert_raises_regex(ValueError, 'key scale mismatch position=2047 '):
                        check_device_files(*args)
                    require('supplied_' not in log.getvalue(), 'published stale scale receipt')
                expected.tofile(scales_file)
                check_device_files(*args)
    print('PASS synthetic stale_cutoff_scales rows=2050 rejected=2 valid=4')

    # Changing only Q promotes both losers. Old scores and order still
    # agree with each other and the current K scales are valid. Require
    # the new score reference before publishing any receipt.
    q = np.eye(4, 128)
    q[1, 1], q[1, -1] = 0, 2
    prior_scales = scales.copy()
    values, order = rank_prefix(q, np.ones(4), keys, lambda block: block,
                                key_scales=scales, head_scores=heads)
    np.testing.assert_array_equal(scales, prior_scales)
    for i, fmt in enumerate(('pow2', 'page')):
        positions = (2047, 2048) if not i else (2048, 2047)
        np.testing.assert_array_equal(order[i], [*positions, *range(2046)])
        old_order.tofile(ranks)
        old_scores.tofile(scores_file)
        scales[i].tofile(scales_file)
        args = ((fmt, ranks), scores_file, scales_file, values, order, scales, heads)
        with redirect_stdout(io.StringIO()) as log:
            with np.testing.assert_raises_regex(ValueError, 'device score mismatch position=2047 '):
                check_device_files(*args)
            require('supplied_' not in log.getvalue(), 'published stale query receipt')
            np.array([*positions, *range(2046)], dtype='<u4').tofile(ranks)
            expected = keys[:, 0].astype(np.float64)
            expected[2047:2049] = 896
            if fmt == 'page':
                expected[2048] = np.float32(896) * np.nextafter(np.float32(1), np.float32(2))
            (expected / math.sqrt(512)).astype('<f4').tofile(scores_file)
            check_device_files(*args)
    print('PASS synthetic promoted_cutoff stale_pairs=2 fresh_pairs=2')


def test_last_tile_failure():
    # A whole top-k is available after four tiles, but row 2048 must still
    # participate. In the last case only the second key format fails.
    keys = np.ones((2049, 128), dtype='<f4')
    keys[-1, 0] = 2
    scales = np.full((2, len(keys)), -1, dtype='<f4')
    heads = np.full_like(scales, -2)

    def rank(rows, project):
        return rank_prefix(np.eye(4, 128), np.ones(4), rows, project,
                           key_scales=scales, head_scores=heads)

    bad = keys.copy()
    bad[-1, 0] = np.nan
    tiny = keys.copy()
    tiny[-1] = np.nextafter(np.float32(0), np.float32(1))
    for rows, project, error in (
            (bad, lambda b: b, 'nonfinite history input'),
            (keys, lambda b: b if len(b) == 512 else b[:0], 'key projection shape'),
            (tiny, lambda b: b, 'page scale underflow')):
        with np.testing.assert_raises_regex(ValueError, error):
            rank(rows, project)
        require((scales == -1).all() and (heads == -2).all(), 'published partial ranking data')
    # All inputs and FP64 scores are finite. The final key rounds to 22
    # with the power-of-two scale, but the page retains 22.75 > sqrt(512).
    # Only the final FP32 page score overflows, after the other tiles pass.
    wide = keys.copy()
    wide[-1, 0] = 22.75
    for sign in (-1., 1.):
        weights = np.array([sign * float(np.finfo(np.float32).max), 0., 0., 0.])
        with np.testing.assert_raises_regex(ValueError, 'nonfinite FP32 head score'):
            rank_prefix(np.eye(4, 128), weights, wide, lambda b: b,
                        key_scales=scales, head_scores=heads)
        require((scales == -1).all() and (heads == -2).all(), 'published overflowing score')
    print('PASS synthetic final_page_score_overflow rejected=2 preserved_formats=2')
    # Out-of-range values in the final column cannot enter the FP8
    # scale table even if the dot product would ignore that column.
    for label in ('score query', 'score key', 'head weight'):
        q = np.eye(4, 128)
        history, weights = keys.astype(np.float64), np.ones(4)
        for sign in (-1., 1.):
            operand = {'score query': q, 'score key': history, 'head weight': weights}[label]
            operand.flat[-1] = sign * 2.**128
            with np.testing.assert_raises_regex(ValueError, f'nonfinite FP32 {label}'):
                rank_prefix(q, weights, history, lambda b: b,
                            key_scales=scales, head_scores=heads)
            require((scales == -1).all() and (heads == -2).all(), 'published partial scales')
    print('PASS synthetic FP32 score_inputs rejected=6 preserved_formats=2')
    values, order = rank(keys, lambda b: b)
    for i, fmt in enumerate((dynamic, page_keys)):
        np.testing.assert_array_equal(order[i], [2048, *range(2047)])
        np.testing.assert_array_equal(scales[i], fmt(keys)[0])
        np.testing.assert_array_equal(heads[i], values[i].astype('<f4'))
    print('PASS synthetic last_tile_failure rows=2049 invalid=3 retry_formats=2')

    # Even a single shared position per format would corrupt the scale
    # capture on the second write. Reject before projecting any blocks.
    def unexpected_projection(block):
        raise AssertionError('projected into overlapping outputs')

    # The capture may be read-only while another view of the same storage
    # is writable. Publishing either diagnostic must preserve all inputs.
    sources = (np.ones((2, 128), '<f4'), np.eye(4, 128, dtype='<f4'), np.ones(4, '<f4'))
    for src, name in product(sources, ('key_scales', 'head_scores')):
        output = src.ravel()[:4].reshape(2, 2)[:, ::-1]
        saved = src.tobytes()
        src.flags.writeable = False
        with np.testing.assert_raises_regex(ValueError, 'diagnostic output overlaps ranking input'):
            rank_prefix(sources[1], sources[2], sources[0], unexpected_projection, **{name: output})
        require(src.tobytes() == saved, 'overwrote ranking input')
        src.flags.writeable = True
    print('PASS synthetic input_overlap rejected=6')

    shared = np.full((2, 2*len(keys)-1), -0., dtype='<f4')
    scales = shared[:, :len(keys)]
    saved = shared.view('<u4').copy()
    for heads in (scales, scales[:, ::-1], shared[:, 1:len(keys)+1], shared[:, -len(keys):]):
        with np.testing.assert_raises_regex(ValueError, 'overlapping diagnostic outputs'):
            rank(keys, unexpected_projection)
        np.testing.assert_array_equal(shared.view('<u4'), saved)
    print('PASS synthetic overlapping_outputs rejected=4 preserved_formats=2')

    # A single output may alias itself even when no other output is requested.
    # Cover a repeated column, a sub-float stride, one shared endpoint
    # and a single shared byte between the two key formats.
    for strides in ((len(keys)*4, 0), (len(keys)*4, 2),
                    ((len(keys)-1)*4, -4), (len(keys)*4-1, 4)):
        view = np.ndarray((2, len(keys)), '<f4', buffer=shared, strides=strides,
                          offset=(len(keys)-1)*4 if strides[1] < 0 else 0)
        for field in ('key_scales', 'head_scores'):
            with np.testing.assert_raises_regex(ValueError, 'overlapping diagnostic elements'):
                rank_prefix(np.eye(4, 128), np.ones(4), keys, unexpected_projection, **{field: view})
            np.testing.assert_array_equal(shared.view('<u4'), saved)
    print('PASS synthetic internal_overlap rejected=8')

    # The last byte of the scales is also the first byte of the scores.
    # No pair of float start addresses is equal.
    shared = np.zeros((4, len(keys)), dtype='<f4')
    scales = shared[:2]
    heads = np.ndarray(scales.shape, '<f4', buffer=shared, offset=scales.nbytes-1)
    with np.testing.assert_raises_regex(ValueError, 'overlapping diagnostic outputs'):
        rank(keys, unexpected_projection)
    require(not shared.view('<u4').any(), 'partial write into overlapping outputs')
    print('PASS synthetic single_byte_overlap rejected=1')

    # A size-one dimension with zero stride repeats no cell. Interleave
    # both formats and both output types in four adjacent floats.
    pair = np.full((2, 2), np.nan, dtype='<f4')
    scales, heads = pair[:, 0, None], pair[:, 1, None]
    single, selected = rank(keys[-1:], lambda b: b)
    np.testing.assert_array_equal(selected, [[0], [0]])
    np.testing.assert_array_equal(heads, single.astype('<f4'))
    for i, fmt in enumerate((dynamic, page_keys)):
        np.testing.assert_array_equal(scales[i], fmt(keys[-1:])[0])
    print('PASS synthetic singleton_zero_stride formats=2')

    # Replay over an existing capture. The two disjoint views share one
    # allocation, with an untouched guard between every pair of writes.
    storage = np.full((2, len(keys), 4), -0., dtype='<f4')
    scales, heads = storage[:, :, 1], storage[:, ::-1, 3]
    old = keys * 4
    old[-1] = 1
    _, previous = rank(old, lambda b: b)
    np.testing.assert_array_equal(previous, [np.arange(2048)] * 2)
    require((heads > 0).all() and (scales > 0).all(), 'empty prior capture')
    saved = storage.view('<u4').copy()
    with np.testing.assert_raises_regex(ValueError, 'page scale underflow'):
        rank(tiny, lambda b: b)
    np.testing.assert_array_equal(storage.view('<u4'), saved)
    replay, selected = rank(keys, lambda b: b)
    np.testing.assert_array_equal(replay, values)
    np.testing.assert_array_equal(selected, order)
    np.testing.assert_array_equal(storage.view('<u4')[:, :, ::2], saved[:, :, ::2])
    for i, fmt in enumerate((dynamic, page_keys)):
        np.testing.assert_array_equal(scales[i], fmt(keys)[0])
        np.testing.assert_array_equal(heads[i], values[i].astype('<f4'))
    print('PASS synthetic strided_retry prior_rows=2049 retained_formats=2 retry_formats=2')

    # Keep both output views and the immutable history across failures.
    # Neither buffer may be touched when only the other one is read-only.
    source = keys.copy()
    source.flags.writeable = False
    for output, label in ((scales, 'key scale'), (heads, 'head score')):
        storage.fill(-0.)
        output.flags.writeable = False
        with np.testing.assert_raises_regex(ValueError, label + ' layout'):
            rank(source, unexpected_projection)
        np.testing.assert_array_equal(storage.view('<u4'), 0x80000000)
        output.flags.writeable = True
        replay, selected = rank(source, lambda block: block)
        np.testing.assert_array_equal(replay, values)
        np.testing.assert_array_equal(selected, order)
        np.testing.assert_array_equal(storage.view('<u4')[:, :, ::2], 0x80000000)
        np.testing.assert_array_equal(heads, values.astype('<f4'))
        for i, fmt in enumerate((dynamic, page_keys)):
            np.testing.assert_array_equal(scales[i], fmt(keys)[0])
    np.testing.assert_array_equal(source, keys)
    print('PASS synthetic read_only_outputs rejected=2 retried=2 formats=2')

    # Corrupt two logical positions, including the first one outside top-k.
    # Even an unranked NaN in the reversed head view must invalidate it.
    for i, fmt in enumerate((dynamic, page_keys)):
        expected = fmt(keys)[0]
        scales[i, [512, 2047]] *= 2
        with np.testing.assert_raises_regex(ValueError, 'key scale mismatch position=512 '):
            check_key_scales(expected.tobytes(), scales[i])
        scales[i] = expected
        heads[i, 2047] = np.nan
        raw = values[i].astype('<f4').tobytes()
        ranked = order[i].astype('<u4').tobytes()
        with np.testing.assert_raises_regex(ValueError, 'invalid FP32 head scores'):
            check_device_scores(raw, ranked, values[i], head_scores=heads[i])
        heads[i, 2047] = values[i, 2047]
        check_device_scores(raw, ranked, values[i], head_scores=heads[i])
    print('PASS synthetic strided_corruption rejected=4 formats=2')

    def fail_last(block):
        if len(block) == 1:
            raise RuntimeError('projection failed on final row')
        return block * 8

    saved = storage.view('<u4').copy()
    with np.testing.assert_raises_regex(RuntimeError, 'projection failed on final row'):
        rank(keys, fail_last)
    np.testing.assert_array_equal(storage.view('<u4'), saved)
    # Reuse only the first 513 logical rows of both views. The score
    # view runs backwards, so its unused tail is at the start of storage.
    n = 513
    retry = keys[-n:] * 4
    replay, selected = rank_prefix(np.eye(4, 128), np.ones(4), retry, lambda b: b,
                                   key_scales=scales[:, :n], head_scores=heads[:, :n])
    np.testing.assert_array_equal(selected, [[n-1, *range(n-1)]] * 2)
    np.testing.assert_array_equal(replay, values[:, -n:] * 4)
    for i, fmt in enumerate((dynamic, page_keys)):
        np.testing.assert_array_equal(scales[i, :n], fmt(retry)[0])
        np.testing.assert_array_equal(heads[i, :n], replay[i].astype('<f4'))
    np.testing.assert_array_equal(storage.view('<u4')[:, n:, 1], saved[:, n:, 1])
    np.testing.assert_array_equal(storage.view('<u4')[:, :-n, 3], saved[:, :-n, 3])
    np.testing.assert_array_equal(storage.view('<u4')[:, :, ::2], saved[:, :, ::2])
    print('PASS synthetic projection_failure rows=2049 retry=513 preserved_tail=1536 formats=2')

    # A failed short pass must preserve both its prior capture and the
    # older long tail. Regrowing must then replace both regions together.
    saved = storage.view('<u4').copy()
    with np.testing.assert_raises_regex(RuntimeError, 'projection failed on final row'):
        rank_prefix(np.eye(4, 128), np.ones(4), retry, fail_last,
                    key_scales=scales[:, :n], head_scores=heads[:, :n])
    np.testing.assert_array_equal(storage.view('<u4'), saved)
    grown, selected = rank(keys, lambda block: block * 2)
    np.testing.assert_array_equal(grown, values * 2)
    np.testing.assert_array_equal(selected, order)
    for i, fmt in enumerate((dynamic, page_keys)):
        np.testing.assert_array_equal(scales[i], fmt(keys * 2)[0])
        np.testing.assert_array_equal(heads[i], grown[i].astype('<f4'))
    np.testing.assert_array_equal(storage.view('<u4')[:, :, ::2], saved[:, :, ::2])
    print('PASS synthetic projection_regrowth rows=513 retry=2049 formats=2')


def test_restored_score_range():
    # FP32 max rounds up to 256 * 2**120 in the dynamic format.
    # A direct page scale still restores the same key exactly.
    q = np.eye(4, 128, dtype=np.float32)
    k = np.zeros((2, 128), dtype=np.float32)
    scales = np.full(2, -1, dtype=np.float32)
    peak = np.finfo(np.float32).max
    for operand in (q, k):
        operand[-1, -1] = peak
        with np.testing.assert_raises_regex(ValueError, 'nonfinite restored score input'):
            scores(q, k, np.ones(4), key_scales=scales)
        np.testing.assert_array_equal(scales, -1)
        operand[-1, -1] = 0
    k[-1, 0] = peak
    actual = scores(q, k, np.ones(4), key_format=page_keys, key_scales=scales)
    np.testing.assert_array_equal(actual, [0, float(peak) / math.sqrt(512)])
    np.testing.assert_array_equal(scales, [1, peak / np.float32(448)])
    print('PASS synthetic score_restore_overflow rejected=2 preserved_scales=2 page_retry=1')


def test_group_projection():
    # One independent dot per output. A fixed peak pins the group
    # scale while the two endpoints exercise both halfway directions.
    x = np.zeros((3, 96, 32))
    w = np.zeros((512, 96, 32), dtype=np.float32)
    scales = np.ones((512, 96), dtype=np.float32)
    expected = np.zeros((3, 4, 128), dtype=np.float32)
    for g in range(96):
        scale = 2.**(g % 24 - 12)
        x[0, g, [0, 15, 31]] = [1.0625 * scale, 448 * scale, -1.1875 * scale]
        x[1, g] = -2 * x[0, g]
    for output in range(512):
        head, col = divmod(output, 128)
        g = (col + 23 * head) % 96
        s = 2.**(output % 11 - 5)
        scales[output, g] = s
        multiplier = head + 1 + col % 2
        w[output, g, [0, 31]] = [1.1875 * s, multiplier * s]
        # The first product rounds to 1 * 1.25 and the last to
        # -1.25 * multiplier. The second row reverses those signs.
        value = 1.25 * (1 - multiplier) * s * 2.**(g % 24 - 12)
        expected[:, head, col] = [value, -2 * value, 0]
    actual = queries(x.reshape(3, -1), w.reshape(512, -1), scales)
    np.testing.assert_array_equal(actual, expected)
    print('PASS synthetic query grouped_projection heads=4 groups=96 values=1536')


def test_projected_head_scales():
    # Pin four different head peaks through a real group-32 projection.
    # Both halfways are sums of representable terms, not rounded weights.
    x = np.zeros((1, 3072), dtype=np.float32)
    x[0, :3] = 1
    w = np.zeros((512, 3072), dtype=np.float32)
    scales = np.ones((512, 96), dtype=np.float32)
    gains = np.exp2(np.array([-24, -8, 8, 24], dtype=np.float32))
    for head, gain in enumerate(gains):
        start = head * 128
        scales[start:start + 128, 0] = gain
        w[start + 127, 0] = 448 * gain
        w[start + head, :3] = np.array([1, 1/16, 0 if head % 2 else 1/8]) * gain
    q = queries(x, w, scales)[0]
    expected = np.array([1.1875, 1.0625, 1.1875, 1.0625])
    np.testing.assert_array_equal(q[np.arange(4), np.arange(4)], expected * gains)
    keys = np.zeros((2049, 128), dtype=np.float32)
    keys[:-2, :4] = 1
    keys[-2, 0], keys[-1, 3] = 1, 1
    weights = 1 / gains
    values, order = rank_prefix(q, weights, keys, lambda block: block)
    # The two halves round to 1.25 and 1 respectively. Using one scale
    # for all four heads erases the first three and reverses the cutoff.
    for score, ranked in zip(values, order):
        np.testing.assert_array_equal(score, np.array([4.5] * 2047 + [1.25, 1.]) / math.sqrt(512))
        np.testing.assert_array_equal(ranked, np.arange(2048))
    pooled = dynamic(q.reshape(1, -1))[1].reshape(4, 128)
    _, wrong = rank_prefix(pooled, weights, keys, lambda block: block)
    np.testing.assert_array_equal(wrong[:, -1], [2048, 2048])
    print('PASS synthetic projected_head_scales heads=4 formats=2 pooled_cutoff_reversals=2')


def test_projection_range():
    x = np.zeros((2, 3072))
    w = np.zeros((512, 3072), dtype=np.float32)
    scales = np.ones((512, 96), dtype=np.float32)
    w[-1, -1] = scales[-1, -1] = 2.**80
    for power, label in ((128, 'input'), (48, 'projection')):
        x[-1, -1] = 2.**power
        with np.testing.assert_raises_regex(ValueError, f'nonfinite FP32 query {label}'):
            queries(x, w, scales)
    x[-1, -1] = 2.**47
    expected = np.zeros((2, 4, 128), dtype=np.float32)
    expected[-1, -1, -1] = 2.**127
    np.testing.assert_array_equal(queries(x, w, scales), expected)
    print('PASS synthetic query FP32 input_and_projection_overflow retry=1')


def test_selected_context_cutoff():
    # Replay one 256-wide attention head at the first real eviction.
    # Index ranking and attention use distinct keys. All dots have at
    # most one term, so the expected context has a closed form.
    index_keys = np.zeros((2049, 128), dtype='<f4')
    index_keys[:, 0] = 2
    index_keys[-3:, 0] = [4, 1, 1.05]
    k = np.zeros((2049, 256), dtype='<f4')
    v = np.zeros_like(k)
    k[-2:, 0] = [16, -16]
    v[-2:, -1] = [448, -448]
    _, keys = page_keys(k)
    _, values = page_keys(v)
    # A second head has a zero query and therefore uniform weights.
    # Its +1 survives only if the two large values cancel first.
    v.fill(0)
    v[[0, 1, 2046], 0] = [2**60, -(2**60), 1]
    _, cancellation = page_keys(v)

    def uniform_context(positions):
        # short_context accumulates sequentially in FP64. A dot product
        # or a pairwise reduction could silently change the test order.
        total = 0.
        for pos in positions:
            total += float(cancellation[pos, 0])
        return np.float32(total / len(positions))

    for visible in (2048, 2049):
        _, ranked = rank_prefix(np.eye(4, 128), np.ones(4), index_keys[:visible], lambda b: b)
        for fmt, ids in zip(('pow2', 'page'), ranked):
            # Peak/448 distinguishes 1.05 from 1. Pow2 retains the older tie.
            newer = visible == 2049 and fmt == 'page'
            last = 2048 if newer else 2047
            np.testing.assert_array_equal(ids, [2046, *range(2046), last])
            causal = np.sort(ids)
            np.testing.assert_array_equal(causal, [*range(2047), last])
            require(uniform_context(ids) == 0 and uniform_context(causal) == 1/2048,
                    'rank order must lose the FP64 residual before the cancellation')
            logits = keys[causal, 0].astype(np.float64) / 16
            weights = np.exp(logits - logits.max())
            context = (weights @ values[causal].astype(np.float64)) / weights.sum()
            sign = -1 if newer else 1
            expected = np.zeros(256, dtype='<f4')
            expected[-1] = sign * 448 * math.exp(sign) / (2047 + math.exp(sign))
            np.testing.assert_array_equal(context.astype('<f4'), expected)
    print('PASS synthetic selected_context_cutoff lengths=2048,2049 formats=2 components=1024')
    print('PASS synthetic selected_context_cancellation rank_order_reversals=4')


def test_selected_boundary_evictions():
    # Track individual values around a page and a projection tile boundary.
    # A uniform head must lose precisely one more component per new row.
    losers = [15, 16, 511, 512]
    index = np.zeros((2052, 128), dtype='<f4')
    index[:, 0] = 8
    index[losers, 0] = [1, 2, 3, 4]
    markers = losers + list(range(2048, 2052))
    v = np.zeros((2052, 256), dtype='<f4')
    v[markers, np.arange(8)] = 448
    _, values = page_keys(v)
    # The largest attention logit belongs to the lowest ranked index
    # key. Including it even in the max reduction zeroes every kept exp.
    k = np.zeros_like(v)
    k[losers[0], 0] = 16384
    k[2048, 0] = 16
    _, keys = page_keys(k)
    logits = keys[:, 0].astype(np.float64) / 16
    require(math.exp(1 - logits.max()) == 0, 'missing max reduction counterexample')
    for n in range(1, 5):
        visible = 2048 + n
        _, orders = rank_prefix(np.eye(4, 128), np.ones(4), index[:visible], lambda b: b)
        causal = np.delete(np.arange(visible), losers[:n])
        expected = np.zeros(256, dtype='<f4')
        expected[n:4+n] = 448 / 2048
        weighted = np.zeros(256, dtype='<f4')
        weighted[n:4+n] = 448 / (2047 + math.e)
        weighted[4] = 448 * math.e / (2047 + math.e)
        for order in orders:
            ids = np.sort(order)
            np.testing.assert_array_equal(ids, causal)
            np.testing.assert_array_equal(values[ids].mean(axis=0), expected)
            kept = logits[ids]
            weights = np.exp(kept - kept.max())
            context = (weights @ values[ids].astype(np.float64)) / weights.sum()
            np.testing.assert_array_equal(context.astype('<f4'), weighted)
    print('PASS synthetic selected_boundary_evictions lengths=2049..2052 formats=2 components=2048')
    print('PASS synthetic selected_softmax_max excluded_logit=1024 retained_max=1 components=2048')

    # Shorten the prompt and overwrite the suffix. The prior ranking still
    # has 2048 distinct, in-range IDs after regrowth, but all four former
    # losers must now return. A bounds-only check is insufficient.
    prior = orders.astype('<u4')
    index[2048:, 0] = np.nan
    _, shorter = rank_prefix(np.eye(4, 128), np.ones(4), index[:2048], lambda b: b)
    for old, kept in zip(prior, shorter):
        with np.testing.assert_raises_regex(ValueError, 'future position'):
            compare_order(old.tobytes(), kept, 2048)
    index[2048:, 0] = 0
    scores, retry = rank_prefix(np.eye(4, 128), np.ones(4), index, lambda b: b)
    for old, kept, actual, row in zip(prior, shorter, retry, scores):
        np.testing.assert_array_equal(actual, kept)
        np.testing.assert_array_equal(np.sort(actual), np.arange(2048))
        raw = row.astype('<f4').tobytes()
        with np.testing.assert_raises_regex(ValueError, 'order mismatch rank=2044 captured=2048 expected=512'):
            check_device_scores(raw, old.tobytes(), row)
        valid = actual.astype('<u4').tobytes()
        check_device_scores(raw, valid, row)
        # The attention reader sorts a copy into causal order. Accidentally
        # returning that copy as the rank trace leaves all context values intact.
        causal = np.sort(actual).astype('<u4').tobytes()
        with np.testing.assert_raises_regex(ValueError, 'order mismatch rank=15 captured=15 expected=17'):
            check_device_scores(raw, causal, row)
        # Preserve the exact ranking and change only the first excluded
        # row's score. The corresponding capture still has to be rejected.
        stale = row.astype('<f4')
        stale[2048] = stale[15] / 2
        np.testing.assert_array_equal(np.argsort(-stale, kind='stable')[:2048], actual)
        with np.testing.assert_raises_regex(ValueError, 'device score mismatch position=2048 '):
            check_device_scores(stale.tobytes(), valid, row)
    print('PASS synthetic selected_regrowth lengths=2052,2048,2052 stale_rejections=4 formats=2')
    print('PASS synthetic selected_capture causal_rank_rejections=2 unchanged_topk_rejections=2')


def test_subnormal_cutoff():
    # One FP32 step in a column invisible to Q changes how the smallest
    # E4M3 subnormal in the dot product is rounded. A doubled scale
    # rounds it to zero; peak/448 instead slightly increases its value.
    keys = np.zeros((2049, 128), dtype='<f4')
    keys[:, 0], keys[:, -1] = 1, 448
    keys[-2:, 0] = 1/512
    scales = np.empty((2, len(keys)), dtype='<f4')
    heads = np.empty_like(scales)
    step = np.nextafter(np.float32(1), np.float32(2))
    for changed, unchanged in ((2047, 2048), (2048, 2047)):
        keys[changed, -1] = np.nextafter(np.float32(448), np.float32(449))
        values, order = rank_prefix(np.eye(4, 128), np.ones(4), keys, lambda block: block,
                                    key_scales=scales, head_scores=heads)
        expected = np.ones_like(values)
        expected[:, -2:] = 1/512
        expected[:, changed] = [0, float(step)/512]
        expected /= math.sqrt(512)
        np.testing.assert_array_equal(values, expected)
        np.testing.assert_array_equal(heads, expected.astype('<f4'))
        np.testing.assert_array_equal(scales[:, changed], [2, step])
        for i, last in enumerate((unchanged, changed)):
            np.testing.assert_array_equal(order[i], [*range(2047), last])
        keys[changed, -1] = 448
    print('PASS synthetic subnormal_cutoff rows=2049 formats=2 winner_reversals=2')


def test_projected_cutoff():
    # The last two candidates straddle a page. Fix the peak independently
    # of the dot product so an early FP64 -> E4M3 conversion changes rank.
    keys = np.zeros((2049, 128))
    keys[:, 0], keys[:, -1] = 2., 448.
    q = np.zeros((4, 128))
    q[0, 0] = 1.
    weights = np.array([1., 0., 0., 0.])
    for tie, even, neighbor, direction in ((1.0625, 1., 1.125, np.inf),
                                           (1.1875, 1.25, 1.125, -np.inf)):
        near = np.nextafter(tie, direction)
        require(round_e4m3(np.array([near]))[0] == neighbor, 'weak double control')
        # The older candidate wins on ties. A full FP32 step must
        # instead promote the newer one for both rounding directions.
        candidate = -1 if direction > 0 else -2
        for value, winner in ((near, 2047),
                              (np.nextafter(np.float32(tie), np.float32(direction)), 2048)):
            keys[-2:, 0] = even
            keys[candidate, 0] = value
            values, order = rank_prefix(q, weights, keys, lambda block: block)
            expected = np.full(2, even)
            if winner == 2048:
                expected[candidate] = neighbor
            for scores_, positions in zip(values, order):
                np.testing.assert_array_equal(scores_[-2:], expected / math.sqrt(512))
                np.testing.assert_array_equal(positions, [*range(2047), winner])
    print('PASS synthetic projected_cutoff formats=2 ties=2 promotions=2')


def test_normalized_keys():
    # Equal WK outputs must reduce to the bias. A tiny, balanced
    # perturbation in another row distinguishes the two norm epsilons.
    wk = np.zeros((128, 3072), dtype=np.float32)
    wk[:, 0] = 1
    wk[:, -1] = np.tile([1, -1], 64)
    x = np.zeros((2, 3072), dtype=np.float32)
    x[:, 0] = [2, -2]
    step = 2**-10
    x[1, -1] = step
    gain = np.linspace(.5, 1.5, 128)
    bias = np.linspace(-1, 1, 128)
    # A scalar norm or a per-token (rows, 1) gain silently broadcasts
    # to a plausible 128-column key, even for a constant projection.
    for matrix, scale, offset in ((wk[:1], gain, bias), (wk, gain[:1], bias),
                                  (wk, gain[:2, None], bias), (wk, gain, bias[None, :])):
        with np.testing.assert_raises_regex(ValueError, 'invalid index key projection layout'):
            normalized_keys(x, matrix, scale, offset)
    print('PASS synthetic key_projection_layout rejected=4')
    keys = normalized_keys(x, wk, gain, bias)
    np.testing.assert_array_equal(keys[0], bias)
    expected = gain * (step / math.sqrt(step**2 + 1e-6)) * wk[:, -1] + bias
    np.testing.assert_allclose(keys[1], expected, rtol=0, atol=1e-14)
    zero = normalized_keys(x[:1], wk, gain, np.zeros_like(bias)).astype(np.float32)
    for fmt, scale in ((dynamic, 0), (page_keys, 1)):
        scales, restored = fmt(zero)
        np.testing.assert_array_equal(scales, [scale])
        np.testing.assert_array_equal(restored, np.zeros_like(zero))
    print('PASS synthetic WK K_norm zero_variance near_zero_variance formats=2')

    # Straddle the tile boundary. FP32 projection would lose every
    # perturbation against this common offset before centering.
    x = np.zeros((513, 3072), dtype=np.float32)
    x[:, -1] = step
    x[-1, -1] = 2 * step
    gain, bias = np.ones(128), np.zeros(128)
    q = np.zeros((4, 128))
    q[:, 0] = 1
    diff = x[:, -1:].astype(np.float64)
    expected = diff / np.sqrt(diff**2 + 1e-6) * wk[:, -1]
    for offset in (0, 65536):
        x[:, 0] = offset
        if offset:
            np.testing.assert_array_equal(x @ wk.T, offset)
        keys = normalized_keys(x, wk, gain, bias)
        np.testing.assert_allclose(keys, expected, rtol=0, atol=1e-14)
        scales = np.empty((2, len(x)), dtype='<f4')
        values, order = rank_prefix(q, np.ones(4), x,
                                    lambda b: normalized_keys(b, wk, gain, bias), key_scales=scales)
        for i, fmt in enumerate((dynamic, page_keys)):
            np.testing.assert_array_equal(scales[i], fmt(expected.astype('<f4'))[0])
            np.testing.assert_array_equal(values[i], scores(q, expected, np.ones(4), key_format=fmt))
            np.testing.assert_array_equal(order[i], [512, *range(512)])
    print('PASS synthetic WK offset_invariance rows=513 formats=2')


def self_test():
    test_projection_range()
    test_projected_cutoff()
    test_normalized_keys()
    # Distinguish the three source streams, output rows and both epsilons.
    trace = np.zeros((2, LOGITS_STRIDE), dtype='<f4')
    trace[:, 39*3072:42*3072] = np.array([1., -1.])[:, None] * np.repeat(
        [0.001, 0.002, 0.003], 3072)
    trace[:, 42*3072:45*3072] = 8
    norm = np.linspace(.5, 1.5, 3072)
    x = trace_input(trace, np.log([1., 3., 1/3]), norm)
    mixed = .001 * .5 + .002 * .75 + .003 * .25
    expected = mixed / math.sqrt(mixed**2 + 1e-5) * norm
    np.testing.assert_allclose(x, [expected, -expected], rtol=2e-7)
    require(reader_difference(x, x) == dict(max_abs=0, changed=0, bit_changes=0,
                                             first=None, peak=None), 'identical readers')
    ref = x.copy()
    ref[0, 17] = 0
    altered = ref.copy()
    altered[0, 17] = -0.0
    altered[-1, -1] = 1
    error = json.loads(json.dumps(reader_difference(altered, ref)))
    require(error['changed'] == 1 and error['bit_changes'] == 2 and
            error['first'] == dict(row=0, col=17, captured='0x80000000', reconstructed='0x0')
            and error['peak']['row'] == 1 and error['peak']['col'] == 3071 and
            error['max_abs'] == 1 - float(ref[-1, -1]), 'reader difference location')
    print('PASS synthetic reader_difference equal signed_zero first_and_peak')
    baseline = trace.copy()
    compare_capture(trace, baseline)
    baseline[1, -1] = -0.0
    try:
        compare_capture(trace, baseline)
    except ValueError as error:
        require(str(error) == f'capture changed stdout row=1 col={LOGITS_STRIDE-1}', error)
    else:
        raise AssertionError('missed capture stdout change')
    print('PASS synthetic capture_stdout bitwise signed_zero_control')
    trace[1, 39*3072] = np.nan
    for bad in (trace[:0], trace[:, :-1], trace):
        try:
            trace_input(bad, np.zeros(3), norm)
        except ValueError:
            continue
        raise AssertionError('invalid logits trace accepted')
    print(f'PASS synthetic logits_reader rows=2 values=6144 invalid=3 '
          f'max_abs={np.abs(x - [expected, -expected]).max():.9g}')

    q = np.zeros((4, 128))
    q[0, 0], q[1, 1], q[2, 0] = 2, 4, -8
    k = np.zeros((2049, 128))
    k[0, 0], k[1, 1], k[2, 0], k[-1, 0] = 2, 8, -1, 2
    weights = np.array([2., -1., 4., 0.])
    result = scores(q, k, weights)
    expected = np.zeros(len(k))
    expected[[0, 1, 2, -1]] = [8, -32, 32, 8]
    np.testing.assert_allclose(result, expected / math.sqrt(512))
    order = np.argsort(-result, kind='stable')[:2048]
    require(list(order[:3]) == [2, 0, 2048] and 1 not in order, 'ranking')
    k[0, 0] = np.nan
    for bad in (k, k[:, :-1], k[:0]):
        try:
            scores(q, bad, weights)
        except ValueError:
            continue
        raise AssertionError('invalid history accepted')
    print('PASS synthetic scores=2049 signed_weights causal_prefix_ties invalid_history=3')

    # Only change the stored key scale. At the 2048th cutoff, pow2
    # rounding ties 1 and 1.05. The page format resolves the larger key.
    k.fill(0)
    k[:, 0] = 2
    k[-2:, 0] = [1, 1.05]
    baseline = scores(q, k, weights)
    page = scores(q, k, weights, key_format=page_keys)
    require(baseline[-1] == baseline[-2] and page[-1] > page[-2], 'missed scale effect')
    for values, last in ((baseline, 2047), (page, 2048)):
        require(np.argsort(-values, kind='stable')[2047] == last, 'wrong boundary row')
    print('PASS synthetic key_scale_counterexample top2048_final_row pow2=2047 page=2048')

    for n in (2047, 2048, 2049):
        scales = np.empty((2, n), dtype=np.float32)
        values, order = rank_prefix(q, weights, k[:n], lambda block: block, key_scales=scales)
        np.testing.assert_array_equal(scales[0], dynamic(k[:n].astype('<f4'))[0])
        np.testing.assert_array_equal(scales[1], page_keys(k[:n].astype('<f4'))[0])
        delta = json.loads(json.dumps(key_difference(values, order, scales), allow_nan=False))
        if n < 2049:
            require(delta == dict(first_score=None, first_rank=None, positions=[]),
                    'unexpected key divergence')
        else:
            require(delta['first_rank'] == 2047 and delta['first_score']['position'] == 2048 and
                    [r['position'] for r in delta['positions']] == [2047, 2048] and
                    delta['positions'][1] == delta['first_score'], 'key divergence location')
            print('PASS synthetic key_difference', json.dumps(delta))
        for i, full in enumerate((baseline, page)):
            np.testing.assert_array_equal(values[i], full[:n])
            expected = np.argsort(-full[:n], kind='stable')[:2048]
            np.testing.assert_array_equal(order[i], expected)
            compare_order(expected.astype('<u4').tobytes(), order[i], n)
    print('PASS synthetic block_ranking lengths=2047,2048,2049 formats=2')
    for i, expected in enumerate(scales):
        raw = expected.astype('<f4').tobytes()
        check_key_scales(raw, expected)
        excluded, = np.setdiff1d(np.arange(2049), order[i])
        altered = expected.copy()
        altered.view(np.uint32)[excluded] ^= 1
        for bad, error in ((raw[:-1], 'invalid key scale length'),
                           (raw + b'x', 'invalid key scale length'),
                           (scales[1-i].astype('<f4').tobytes(), 'key scale mismatch position=0 '),
                           (altered.astype('<f4').tobytes(), f'key scale mismatch position={excluded} ')):
            with np.testing.assert_raises_regex(ValueError, error):
                check_key_scales(bad, expected)
    print('PASS synthetic device_key_scales formats=2 rows=2049 invalid=8')
    good = order[0].astype('<u4').tobytes()
    for raw, message in (
            (good[:-1], 'invalid rank length'), (good + b'x', 'invalid rank length'),
            (good[:-4] + good[:4], 'duplicate position'),
            (good[:-4] + (2049).to_bytes(4, 'little'), 'future position'),
            (good[4:8] + good[:4] + good[8:], 'order mismatch rank=0 '),
            (order[1].astype('<u4').tobytes(), 'order mismatch rank=2047 ')):
        try:
            compare_order(raw, order[0], len(k))
        except ValueError as error:
            require(str(error).startswith(message), error)
        else:
            raise AssertionError('invalid rank capture accepted')
    print('PASS synthetic order_replay controls=6 invalid=6')
    test_weight_drop()
    test_score_rounding()
    test_last_tile_failure()
    # A score difference alone does not imply any change to the order.
    one, single_rank = rank_prefix(q, weights, k[-1:], lambda block: block,
                                   key_scales=scales[:, -1:])
    delta = key_difference(one, single_rank, scales[:, -1:])
    require(delta['first_score']['position'] == 0 and delta['first_rank'] is None and
            not delta['positions'], 'score-only difference')

    # Three tied candidates across 512-row tiles compete for two slots.
    # Admit the earlier pair, even though neither is at the end of the prefix.
    k[:, 0] = 2
    k[[511, 512, 1536], 0] = 1
    _, ranked = rank_prefix(q, weights, k, lambda block: block)
    expected = [i for i in range(2049) if i not in (511, 512, 1536)] + [511, 512]
    for selected in ranked:
        np.testing.assert_array_equal(selected, expected)
    print('PASS synthetic cross_block_cutoff positions=2048 formats=2')

    # Equal scores, different heads and scales on opposite sides of each
    # page. Move the cutoff through all three pairs, then rewind the prefix.
    ties = [15, 16, 511, 512, 2047, 2048]
    keys = np.zeros((2053, 128), dtype=np.float32)
    keys[:, 0] = 2
    keys[ties[::2], 0] = 1
    keys[ties[1::2], :2] = [0, 2]
    for visible in (2049, 2051, 2053, 2049):
        values, rank = rank_prefix(np.eye(4, 128), np.array([1., .5, 0., 0.]),
                                   keys[:visible], lambda block: block)
        high = [i for i in range(visible) if i not in ties]
        keep = 2048 - len(high)
        for row, selected in zip(values, rank):
            np.testing.assert_array_equal(row[ties], 1 / math.sqrt(512))
            np.testing.assert_array_equal(selected, high + ties[:keep])
            # Preserve all scores but prefer the newer boundary lane.
            wrong = np.array([*selected[:-1], ties[keep]], dtype='<u4')
            with np.testing.assert_raises_regex(ValueError, 'order mismatch rank=2047 '):
                compare_order(wrong.tobytes(), selected, visible)
    print('PASS synthetic stable_page_ties boundaries=16,512,2048 formats=2 rejections=8')

    rng = np.random.default_rng(20261222)
    q, k, weights = rng.normal(size=(4, 128)), rng.normal(size=(8193, 128)), rng.normal(size=4)
    values, order = rank_prefix(q, weights, k, lambda block: block)
    for i, fmt in enumerate((dynamic, page_keys)):
        full = scores(q, k, weights, key_format=fmt)
        np.testing.assert_allclose(values[i], full, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(order[i], np.argsort(-full, kind='stable')[:2048])
    # Read every other history row backwards. Capture both formats in
    # reverse order too, interleaved with head scores and a guard lane.
    rows = k[::-2]
    storage = np.full((len(rows), 5), -0., dtype='<f4')
    scales = storage[::-1, 3::-2].T
    heads = storage[::-1, 2::-2].T
    replay, selected = rank_prefix(q, weights, rows, lambda block: block,
                                   key_scales=scales, head_scores=heads)
    for i, fmt in enumerate((dynamic, page_keys)):
        full = values[i, ::-2]
        np.testing.assert_allclose(replay[i], full, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(selected[i], np.argsort(-full, kind='stable')[:2048])
        np.testing.assert_array_equal(scales[i], fmt(k.astype('<f4'))[0][::-2])
        expected = scores(q, k, weights.astype('<f4'), key_format=fmt)
        np.testing.assert_array_equal(heads[i], expected[::-2].astype('<f4'))
    np.testing.assert_array_equal(storage[:, 4].view('<u4'), 0x80000000)
    print('PASS synthetic reverse_interleaved rows=4097 formats=2')

    k[512, 9] = np.nan
    for project in (lambda block: block, lambda block: block[:-1]):
        try:
            rank_prefix(q, weights, k, project)
        except ValueError:
            continue
        raise AssertionError('invalid projection block accepted')
    print('PASS synthetic block_ranking length=8193 formats=2 invalid_blocks=2')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--sample', type=Path)
    mode.add_argument('--checkpoint', type=Path, help='verified full official checkpoint only')
    mode.add_argument('--self-test', action='store_true')
    parser.add_argument('--history', type=Path,
                        help='with --checkpoint: layer 12 indexer input, raw little-endian '
                             'float32 rows of width 3072, last query vs visible prefix')
    parser.add_argument('--logits-trace', type=Path,
                        help='with --checkpoint: raw --logits stdout from one sequence '
                             'without reset; reconstruct from FP32 residuals for diagnostics. '
                             'With --history, compare the same capture and rank --history.')
    parser.add_argument('--logits-baseline', type=Path,
                        help='raw --logits stdout for the same tokens with capture disabled')
    parser.add_argument('--device-order', nargs=2, metavar=('FORMAT', 'FILE'),
                        help='with --history: pow2 or page and raw little-endian uint32 '
                             'absolute positions ranked for the same last query')
    parser.add_argument('--device-scores', type=Path,
                        help='with --device-order: little-endian FP32 scores in position order')
    parser.add_argument('--device-key-scales', type=Path,
                        help='with --device-order: little-endian FP32 key scales in position order')
    parser.add_argument('--device-keys', type=Path,
                        help='with --history: normalized layer 12 keys before quantization, '
                             'little-endian FP32 rows of width 128')
    parser.add_argument('--device-queries', type=Path,
                        help='with --history: little-endian FP32 rows of 512 projected query '
                             'values followed by four head weights')
    parser.add_argument('--device-scales', type=Path,
                        help='with --history, --device-keys and --device-queries: little-endian '
                             'FP32 rows of 96 Q input scales, K power-of-two and K page scale')
    parser.add_argument('--write-replay-heads', type=Path,
                        help='new file for the last four FP64 mixing weights after X/K/Q/S checks')
    args = parser.parse_args()
    if args.write_replay_heads and not args.device_scales:
        parser.error('--write-replay-heads requires --device-scales')
    if args.history and not args.checkpoint:
        parser.error('--history requires --checkpoint')
    if args.device_keys and not args.history:
        parser.error('--device-keys requires --history')
    if args.device_queries and not args.history:
        parser.error('--device-queries requires --history')
    if args.device_scales and not (args.history and args.device_keys and args.device_queries):
        parser.error('--device-scales requires --history, --device-keys and --device-queries')
    if args.logits_trace and not args.checkpoint:
        parser.error('--logits-trace requires --checkpoint')
    if args.logits_baseline and not (args.history and args.logits_trace):
        parser.error('--logits-baseline requires --history and --logits-trace')
    if args.device_order and (not args.history or args.device_order[0] not in ('pow2', 'page')):
        parser.error('--device-order requires --history and format pow2 or page')
    if args.device_scores and not args.device_order:
        parser.error('--device-scores requires --device-order')
    if args.device_key_scales and not args.device_order:
        parser.error('--device-key-scales requires --device-order')
    self_test()
    if args.self_test:
        test_restored_score_range()
        test_subnormal_cutoff()
        test_selected_context_cutoff()
        test_selected_boundary_evictions()
        test_group_projection()
        test_projected_head_scales()
        with tempfile.TemporaryDirectory() as tmp:
            test_capture_files(Path(tmp))
            test_device_queries(Path(tmp))
            test_replay_heads(Path(tmp))
            test_device_scales(Path(tmp))
            test_scale_boundaries(Path(tmp))
            test_device_keys(Path(tmp))
            test_index_slot_exchange(Path(tmp))
            test_query_slot_exchange(Path(tmp))
            test_evicted_capture(Path(tmp))
            test_device_files(Path(tmp))
            test_history_report(Path(tmp))
            test_first_eviction_widths()
            test_wide_key_cutoff()
            test_long_device_order()
            test_rank_aliases(Path(tmp))
            test_mapped_alias(Path(tmp))
            test_permuted_heads(Path(tmp))
            test_mixed_device_files(Path(tmp))
            test_stale_cutoff_scales(Path(tmp))
    if not args.self_test:
        root = args.checkpoint or args.sample
        params = (root/'params.json').read_bytes()
        require(hashlib.sha256(params).hexdigest() ==
                '71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297', 'params')
        dsa = json.loads(params)['dsa']
        require((dsa['n_heads'], dsa['head_dim'], dsa['topk'], dsa['norm_eps'],
                 dsa['fp8_indexer'], dsa['rope_head_dim']) == (4, 128, 2048, 1e-6, True, 0),
                'unexpected DSA configuration')
        if args.logits_trace or args.history:
            x = history_rows(args.history) if args.history else None
            reference(root, x, history=True, logits_trace=args.logits_trace,
                      logits_baseline=args.logits_baseline, device_order=args.device_order,
                      device_scores=args.device_scores, device_key_scales=args.device_key_scales,
                      device_keys=args.device_keys, device_queries=args.device_queries,
                      device_scales=args.device_scales, replay_heads=args.write_replay_heads)
        else:
            x = np.random.default_rng(12027).standard_normal((7, 3072)).astype(np.float32)
            x[0] = 0
            if args.sample:
                sample(root, x)
            else:
                reference(root, x.astype(np.float64))
