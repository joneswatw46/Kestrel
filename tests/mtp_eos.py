"""Replay the end of EVD-087 on the existing SM120 --image-policy entry."""
import argparse
import hashlib
import io
from itertools import combinations, permutations
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from recursive_paths import (PROMPT, capture_policy, check_interrupted, check_retry_scores,
                             clear_replay_traces)


def compare_bits(got, expected, request, phase, offset):
    """Keep extra comparison storage bounded to a single trace row."""
    if got.shape != expected.shape:
        raise AssertionError(('EOS shape', request, phase, got.shape, expected.shape))
    for i, (row, ref) in enumerate(zip(got, expected)):
        mismatch = row != ref
        if mismatch.any():
            col = int(mismatch.argmax())
            raise AssertionError(('EOS mismatch', request, phase, offset + i, col,
                                  hex(int(row[col])), hex(int(ref[col]))))


def check_trace(clean, actual, start, depth, writes, replay, keep):
    """Reconstruct physical rows for a discard, each interruption and the retry.

    start is the count before staging. replay is the first canonical row
    written after staging (the end of clean for a bonus EOS). An accepted
    terminal EOS is never a canonical input, so exclude it from common.
    """
    # The final replay length is derived from the clean capture. Losing
    # its last row together with both retries would preserve every count.
    if clean.ndim != 2 or len(clean) != 390 or not clean.shape[1] or clean.dtype != '<f4':
        raise AssertionError(('EOS reference layout', clean.shape, clean.dtype))
    assert 0 < start <= replay <= len(clean)
    assert 0 <= keep <= depth
    common = min(keep, len(clean) - start)
    prefix = [depth, *range(1, writes + 1)]
    trial = start + sum(prefix)
    size = trial + depth + len(clean) - replay
    if actual.size != 2 * size * clean.shape[1]:
        raise AssertionError(('EOS element count', actual.size, 2 * size * clean.shape[1]))
    # Matching poison in the ordinary capture, retries and reset is
    # bitwise identical. Validate the oracle before using its words.
    for i, reference in enumerate(clean):
        check_finite_row(reference, ('nonfinite EOS reference', i))
    rows = actual.reshape(2, size, clean.shape[1]).view('<u4')
    clean = clean.view('<u4')
    for request, row in enumerate(rows):
        compare_bits(row[:start], clean[:start], request, 'prefix', 0)
        # A damaged final trial must not implicate a correct earlier
        # attempt. Compare each accepted input with its canonical row.
        # Only off-history proposals need the final trial as reference.
        offset = start
        for n in prefix:
            staged = min(n, depth)
            known = min(common, staged)
            compare_bits(row[offset:offset+known], clean[start:start+known], request,
                         'accepted' if offset == start else 'retry', offset)
            # The first answer has no independent off-history reference.
            # Once verified, its trial is the oracle for the entire reset.
            # Using the reset's own final trial can blame a correct discard
            # or hide a stale proposal repeated on every reset attempt.
            if offset == start:
                for j in range(known, staged):
                    pos = start + j
                    check_finite_row(row[pos].view('<f4'), ('nonfinite EOS proposal', request, pos),
                                     (row[pos], rows[0, trial+j], request, 'retry', pos))
            else:
                compare_bits(row[offset+known:offset+staged], rows[0, trial+known:trial+staged],
                             request, 'retry', offset + known)
            if n > depth:
                # Compare each interrupted rewrite to the canonical rows.
                # A corrupt final replay must not implicate an earlier retry.
                compare_bits(row[offset+depth:offset+n], clean[replay:replay+n-depth],
                             request, 'retry', offset + depth)
            offset += n
        compare_bits(row[trial:trial+common], clean[start:start+common], request, 'accepted', trial)
        if request:
            compare_bits(row[trial+common:trial+depth], rows[0, trial+common:trial+depth],
                         request, 'reset', trial + common)
        compare_bits(row[trial + depth:], clean[replay:], request, 'replay', trial + depth)
    compare_bits(rows[1], rows[0], 1, 'reset', 0)
    return rows[0, trial:trial+depth].view('<f4')


def first_score_error(first, actual, reference, start):
    """Track the earliest (position, token) across vocabulary blocks."""
    if actual.shape != reference.shape:
        raise AssertionError(('draft score shape', start, actual.shape, reference.shape))
    # A finite FP64 oracle can be within tolerance of FLT_MAX yet
    # overflow when rounded for the native winner comparison.
    with np.errstate(over='ignore'):
        bad = ~np.isfinite(reference.astype('<f4', copy=False))
    bad |= ~np.isfinite(actual) | ~np.isclose(actual, reference, atol=2e-4, rtol=2e-4)
    if bad.any():
        row, col = divmod(int(bad.argmax()), bad.shape[1])
        if first is None or (row, start + col) < first[:2]:
            return (row, start + col, str(actual.dtype), float(actual[row, col]),
                    str(reference.dtype), float(reference[row, col]))
    return first


def check_draft_top1(actual, reference, *, first_error=None):
    """Check token selection before the first row with an invalid score."""
    if actual.shape != reference.shape:
        raise AssertionError(('draft top1 shape', actual.shape, reference.shape))
    stop = len(actual) if first_error is None else first_error[0]
    best, expected = actual[:stop].argmax(axis=1), reference[:stop].argmax(axis=1)
    return check_winners(best, expected, first_error)


def check_winners(best, expected, first_error):
    changed = best != expected
    if changed.any():
        row = int(changed.argmax())
        raise AssertionError(('draft top1', row, int(best[row]), int(expected[row])))
    if first_error is not None:
        raise AssertionError(('draft score mismatch', *first_error))
    return best


def check_draft_scores(actual, reference):
    """Compare FP64 oracle tiles; retain only two FP32 winners per row."""
    rows, width = actual.shape
    if not rows or not width:
        raise AssertionError(('empty draft scores', actual.shape))
    peaks = np.full((2, rows), -np.inf, dtype='<f4')
    ids = np.zeros((2, rows), dtype=np.intp)
    first = None
    maximum = 0.
    for start in range(0, width, 4096):
        block = slice(start, start + 4096)
        scores, ref = actual[:, block], reference(block)
        first = first_score_error(first, scores, ref, start)
        if first is None:
            maximum = max(maximum, np.abs(scores - ref).max())
        stop = rows if first is None else first[0]
        # Round before selecting the winning ID, as in the native trace.
        # Strict comparison retains the lower ID across equal tile peaks.
        for i, tile in enumerate((scores[:stop], ref[:stop].astype('<f4'))):
            local = tile.argmax(axis=1)
            values = tile[np.arange(stop), local]
            better = np.flatnonzero(values > peaks[i, :stop])
            peaks[i, better] = values[better]
            ids[i, better] = start + local[better]
    check_winners(ids[0, :stop], ids[1, :stop], first)
    # Recursion must feed back the CPU oracle's IDs, even after equality.
    return ids[1], maximum


def check_teacher_token(name, i, token):
    # The first generated prediction follows the 19-token prompt.
    if token >= 262144:
        raise AssertionError(('draft input vocabulary', name, i, token))
    if i >= 18 and (token == 2) != (i == 389):
        raise AssertionError(('draft input EOS', name, i, token))


def check_finite_row(values, label, comparison=None):
    """Compare words up to the first invalid value, in capture order."""
    invalid = ~np.isfinite(values)
    stop = int(invalid.argmax()) if invalid.any() else len(values)
    if comparison is not None:
        got, expected, request, phase, i = comparison
        compare_bits(got[None, :stop], expected[None, :stop], request, phase, i)
    if stop < len(values):
        raise AssertionError((*label, stop))


def check_long_inputs(payload, tokens, hidden):
    """Check all 390 serialized teacher rows against the target capture."""
    if (len(tokens) != 390 or hidden.shape != (390, 3072) or hidden.dtype != '<f4'
            or len(payload) != 390 * 3074 * 4):
        raise AssertionError(('long input layout', len(payload), len(tokens), hidden.shape, hidden.dtype))
    rows = np.frombuffer(payload, '<u4').reshape(390, 3074)
    for i, row in enumerate(rows):
        if row[0] != i or int(row[1]) != tokens[i]:
            raise AssertionError(('long input header', i, int(row[0]), int(row[1]), tokens[i]))
        # A repeatable error can contaminate both the target and payload.
        # The EOS-only run has no second image to cross-check against.
        check_teacher_token('initial', i, int(row[1]))
        check_finite_row(hidden[i], ('nonfinite draft input', 'initial', i),
                         (row[2:], hidden[i].view('<u4'), 0, 'long input', i))


def check_switch_inputs(first, second):
    """The A/B replay changes the image, not the 23 teacher-forced IDs."""
    width = 2 + 3072  # position, next token, target hidden words
    if len(first) != 390 * width * 4 or len(second) != 23 * width * 4:
        raise AssertionError(('draft input length', len(first), len(second)))
    a, b = (np.frombuffer(data, '<u4').reshape(-1, width) for data in (first, second))
    # Visit each capture in input order. A late token or position
    # mismatch must not hide an earlier hidden-state divergence.
    for name, rows in (('initial', a), ('new', b)):
        for i, row in enumerate(rows):
            if row[0] != i:
                raise AssertionError(('draft input position', name, i, int(row[0])))
            # Equal A/B token words alone cannot verify either capture.
            check_teacher_token(name, i, int(row[1]))
            if rows is b:
                compare_bits(b[i:i+1, 1:2], a[i:i+1, 1:2], 1, 'input token', i)
            hidden = row[2:].view('<f4')
            comparison = (row[2:], a[i, 2:], 1, 'input hidden', i) if rows is b and i < 14 else None
            check_finite_row(hidden, ('nonfinite draft input', name, i), comparison)
            # A sign change on zero alone cannot establish a different image.
            if rows is b and i == 14 and np.array_equal(hidden, a[i, 2:].view('<f4')):
                raise AssertionError('stale input image row')


def check_finite_scores(scores, name, start=0):
    """Check a possibly strided score history with one vocabulary mask."""
    finite = np.empty(scores.shape[1], dtype=bool)
    for i, row in enumerate(scores, start):
        np.isfinite(row, out=finite)
        if not finite.all():
            raise AssertionError(('nonfinite draft output', name, i, int(finite.argmin())))


def check_live_reference(scores, depth):
    """A matching byte count alone cannot validate a shortened reference."""
    if scores.shape != (depth, 262144) or scores.dtype != '<f4' or not 1 <= depth <= 3:
        raise AssertionError(('retry reference layout', scores.shape, scores.dtype, depth))
    check_finite_scores(scores, 'retry reference')


def check_live_reset_scores(payload, scores, depth):
    """A shorter live window must reproduce every score before and after reset."""
    check_live_reference(scores, depth)
    if len(payload) != 2 * scores.nbytes:
        raise AssertionError(('live reset score bytes', len(payload), 2 * scores.nbytes))
    rows = np.frombuffer(payload, '<u4').reshape(2, *scores.shape)
    for request, window in enumerate(rows):
        for step, (actual, ref) in enumerate(zip(window, scores.view('<u4'))):
            mismatch = actual != ref
            if mismatch.any():
                col = int(mismatch.argmax())
                raise AssertionError(('live reset score', request, step, col,
                                      hex(int(actual[col])), hex(int(ref[col]))))


def check_live_retry_scores(src, scores, depth, writes):
    check_live_reference(scores, depth)
    check_retry_scores(src, [row.tobytes() for row in scores], writes)


def check_live_switch_reference(ids, count, depth, reference, proposals=None):
    """Bind a live switch to the fixed image prompt before launching the trial."""
    anchor, keep, start, _, scores = reference
    if (not ids or len(ids) > count or (len(ids) < count and ids[-1] != 2)
            or 2 in ids[:-1] or any(not 0 <= token < 262144 for token in ids)):
        raise AssertionError(('switch target', len(ids), count))
    # The loop exits before asking for a draft if consuming the seed
    # immediately predicts EOS. A later EOS can still end a live window.
    if (not 0 <= anchor < len(ids) - 2 or start != PROMPT + anchor + 1
            or not 1 <= depth <= min(3, count - anchor - 2)
            or len(scores) > len(ids) - anchor - 2 + (ids[-1] == 2)):
        raise AssertionError(('switch anchor', anchor, start, depth, len(scores)))
    check_live_switch_scores(ids, anchor, keep, scores, depth, proposals)


def check_live_switch_scores(ids, anchor, keep, scores, depth, proposals=None):
    """Validate the live oracle even for the cancelled request with no policy report."""
    check_live_reference(scores, depth if proposals is None else len(proposals))
    winners = scores.argmax(axis=1).tolist()
    if (len(winners) > depth or 2 in winners[:-1]
            or (len(winners) < depth and winners[-1] != 2)
            or (proposals is not None and winners != proposals)):
        raise AssertionError(('switch proposals', anchor, depth, winners, proposals))
    target = ids[anchor+1:anchor+1+len(winners)]
    accepted = next((i for i, token in enumerate(target) if winners[i] != token), len(target))
    if accepted != keep:
        raise AssertionError(('switch accepted', anchor, accepted, keep))


def capture_draft_rows(exe, root, payload, count, record):
    """Read raw logits records. The replay checker validates in row order."""
    raw = subprocess.check_output([exe, '--mtp-logits', root], input=payload, timeout=180)
    if len(raw) != count * record.itemsize:
        raise AssertionError(('draft capture bytes', len(raw), count * record.itemsize))
    return np.frombuffer(raw, record)


def compare_draft_rows(rows, reference, *label, start=0):
    for i, expected in enumerate(reference):
        row = rows[i]
        # A single row includes 262144 scores. Compare all its bits,
        # then localize a failure without a second full history copy.
        if row.tobytes() == expected.tobytes():
            continue
        for field in (*reference.dtype['block'].names, 'output'):
            actual_fields = row if field == 'output' else row['block']
            expected_fields = expected if field == 'output' else expected['block']
            got = actual_fields[field].view('<u4')
            ref = expected_fields[field].view('<u4')
            mismatch = got != ref
            if mismatch.any():
                col = int(mismatch.argmax())
                raise AssertionError((*label, start + i, field, col, hex(int(got[col])), hex(int(ref[col]))))
        raise AssertionError((*label, start + i))


def check_draft_values(reference, name, offset, first=None):
    """Validate captured records from offset, including off-history proposals."""
    # Every floating-point stage must be finite, even if both reset
    # runs reproduce the same bits. Keep the native field order for ties.
    earliest = None
    for field in reference.dtype['block'].names:
        stop = earliest[0] if earliest is not None else len(reference)
        values = reference['block'][field][offset:stop]
        if field == 'ids':
            # Top-k selects distinct experts. Mark the repeated rank,
            # not its valid first occurrence, without reordering ties.
            invalid = (values < 0) | (values >= reference['block']['logits'].shape[1])
            for rank in range(1, values.shape[1]):
                invalid[:, rank] |= (values[:, :rank] == values[:, rank:rank+1]).any(axis=1)
        else:
            invalid = ~np.isfinite(values)
            if field == 'weights':
                # text::route normalizes nonnegative sigmoid scores.
                # A small negative can pass the dense allclose check.
                invalid |= values < 0
        if invalid.any():
            row, col = divmod(int(invalid.argmax()), values.shape[1])
            earliest = offset + row, field, col
        if field == 'weights':
            # Only sum complete, valid rows. text::route applies 3.16
            # after ranking, independently of the selected experts.
            stop = earliest[0] if earliest is not None else len(reference)
            totals = values[:stop-offset].sum(axis=1, dtype=np.float64)
            bad = ~np.isclose(totals, 3.16, atol=2e-4, rtol=2e-4)
            if bad.any():
                row = int(bad.argmax())
                earliest = offset + row, 'weight sum', float(totals[row])
        # Once the first image-dependent route is complete, check it
        # before shared or hidden failures on that very same row.
        # A sign change on zero alone does not establish a new route.
        if (field == 'routed' and first is not None and (earliest is None or earliest[0] > offset)
                and all(np.array_equal(first['block'][key][offset], reference['block'][key][offset])
                        for key in ('logits', 'ids', 'weights', 'routed'))):
            raise AssertionError('indistinguishable draft routes')
    # The output follows all route fields on each row. Bound the
    # temporary mask to one vocabulary, even on the 390-row trace.
    stop = earliest[0] if earliest is not None else len(reference)
    check_finite_scores(reference['output'][offset:stop], name, offset)
    if earliest is not None:
        if earliest[1] == 'ids':
            raise AssertionError(('invalid draft expert', name, *earliest))
        row, field, col = earliest
        if field == 'weight sum':
            raise AssertionError(('draft weight sum', name, row, col))
        if field == 'weights' and np.isfinite(reference['block']['weights'][row, col]):
            raise AssertionError(('negative draft weight', name, *earliest))
        raise AssertionError(('nonfinite draft route', name, *earliest))


def check_short_reference(actual, blocks, name):
    """Check each --mtp-logits block against --mtp-moe before its vocabulary."""
    if len(actual) != 23 or len(blocks) != 23:
        raise AssertionError(('short draft reference layout', name, len(actual), len(blocks)))
    for pos, (row, ref) in enumerate(zip(actual, blocks)):
        if row['block'].tobytes() != ref.tobytes():
            for field in blocks.dtype.names:
                got, want = row['block'][field].view('<u4'), ref[field].view('<u4')
                mismatch = got != want
                if mismatch.any():
                    col = int(mismatch.argmax())
                    raise AssertionError(('short draft block', name, pos, field, col,
                                          hex(int(got[col])), hex(int(want[col]))))
            raise AssertionError(('short draft block layout', name, pos))
        check_finite_row(row['output'], ('nonfinite draft output', name, pos))


def check_short_switch(actual, first, second):
    """Check the two 23-row image histories and return to A in capture order."""
    if (len(actual), len(first), len(second)) != (69, 23, 23):
        raise AssertionError(('short draft layout', len(actual), len(first), len(second)))
    for start, phase, ref in ((0, 'initial', first), (23, 'new', second), (46, 'reset', first)):
        compare_draft_rows(actual[start:start+23], ref, 'short draft replay', phase)


def check_image_repair(actual, first, second, *, local_width):
    """Verify the original history, stale suffix and repaired image independently."""
    if (len(actual), len(first), len(second)) != (40, 23, 23):
        raise AssertionError(('draft repair layout', len(actual), len(first), len(second)))
    compare_draft_rows(actual[:23], first, 'draft repair', 'prefix')
    stale, want = actual[23:31], second[15:]
    for pos, (row, expected) in enumerate(zip(stale, want), 15):
        # Fusion and Q/K/V see only this row. The stale image may change
        # context and WO, but neither may contain nonfinite values.
        attention = row['block']['attention']
        clean = expected['block']['attention']
        compare_bits(attention[None, :local_width].view('<u4'),
                     clean[None, :local_width].view('<u4'), 1, 'stale local', pos)
        check_finite_row(attention, ('nonfinite stale draft', pos, 'attention'))
        # Match the independent --mtp-attention history control. Only
        # row 15 is guaranteed to expose the retained image in context/WO.
        if pos == 15 and np.isclose(attention[local_width:], clean[local_width:],
                                    atol=2e-4, rtol=2e-4).all():
            raise AssertionError(('unchanged stale draft', pos, 'attention'))
        for field in ('logits', 'ids', 'weights', 'routed'):
            got = row['block'][field].view('<u4')
            ref = expected['block'][field].view('<u4')
            mismatch = got != ref
            if mismatch.any():
                col = int(mismatch.argmax())
                raise AssertionError(('stale route mismatch', pos, field, col,
                                      hex(int(got[col])), hex(int(ref[col]))))
        # Only the image was left stale. Each affected row must still
        # differ from the clean sequence in both states and output.
        for field in ('shared', 'hidden', 'output'):
            got = row[field] if field == 'output' else row['block'][field]
            ref = expected[field] if field == 'output' else expected['block'][field]
            check_finite_row(got, ('nonfinite stale draft', pos, field))
            check_finite_row(ref, ('nonfinite clean draft', pos, field))
            if np.isclose(got, ref, atol=2e-4, rtol=2e-4).all():
                raise AssertionError(('unchanged stale draft', pos, field))
    compare_draft_rows(actual[31:], second[14:], 'draft repair', 'repaired', start=14)
    return stale['output'], want['output']


def check_draft_switch(actual, first, second=None):
    """Compare A/A or A/A/B/B to independent captures, including expert order and bits."""
    other = 0 if second is None else len(second)
    if len(first) != 390 or (second is not None and other != 23):
        raise AssertionError(('draft references', len(first), other))
    if len(actual) != 2 * (len(first) + other):
        raise AssertionError(('draft replay length', len(actual), len(first), other))

    # Validate A before relying on it to check B's common prefix. A
    # later difference in B must not mask repeated nonfinite words in A.
    references = [('initial', 0, first)]
    if second is not None:
        references.append(('new', 14, second))
    start = 0
    for name, offset, reference in references:
        if offset:
            compare_draft_rows(reference[:offset], first[:offset], 'unexpected pre-image draft difference')
        check_draft_values(reference, name, offset, first if offset else None)
        # Finish both A comparisons before moving on to B's reference.
        for phase in (name, 'reset' if name == 'initial' else 'new-reset'):
            compare_draft_rows(actual[start:start+len(reference)], reference, 'draft replay', phase)
            start += len(reference)


def check_overwrite(replay, fresh, wrong, *, expected_rows):
    """Check each discarded proposal and its repair before the next pair."""
    # The injected and natural probes must retain their entire reference.
    # A matching cut in replay and fresh preserves their length difference.
    if expected_rows not in (23, 390) or len(fresh) != expected_rows:
        raise AssertionError(('draft overwrite reference length', len(fresh), expected_rows))
    if len(replay) != len(fresh) + len(wrong):
        raise AssertionError(('draft overwrite length', len(replay), len(fresh), len(wrong)))
    pos = 0
    for i, row in enumerate(replay):
        if pos >= len(fresh):
            raise AssertionError(('draft overwrite extra row', i))
        if i in wrong:
            if pos != wrong[i]:
                raise AssertionError(('draft overwrite position', i, pos, wrong[i]))
            # No canonical route exists for a rejected token. Apply the
            # same finite, expert and weight checks as to independent runs.
            check_draft_values(replay[:i+1], 'rejected', i)
            check_finite_scores(fresh['output'][pos:pos+1], 'overwrite reference', pos)
            if np.isclose(row['output'], fresh['output'][pos], atol=2e-4, rtol=2e-4).all():
                raise AssertionError(('unchanged draft proposal', i, pos))
        else:
            compare_draft_rows(replay[i:i+1], fresh[pos:pos+1], 'draft overwrite', i, start=pos)
            # A deterministic invalid route can be identical in both
            # captures, including the corrected row immediately after a miss.
            check_draft_values(replay[:i+1], 'capture', i)
            pos += 1
    if pos != len(fresh):
        raise AssertionError(('draft overwrite count', pos, len(fresh)))


def score_test():
    # The packed record preceding each vocabulary is not another
    # score. An earlier row wins even if the later token index is lower.
    records = np.zeros(3, dtype=[('other', '<f4'), ('output', '<f4', 262144)])
    records['other'][:] = np.nan
    logits = records['output']
    logits[0, -1], logits[1, 0], logits[1, 4095] = np.inf, -np.inf, np.nan
    for row, token in ((0, 262143), (1, 0), (1, 4095)):
        try:
            check_finite_scores(logits, 'capture', 389)
        except AssertionError as error:
            assert error.args[0] == ('nonfinite draft output', 'capture', 389 + row, token)
        else:
            raise AssertionError(('missed score', row, token))
        logits[row, token] = 0
    check_finite_scores(logits, 'capture')
    # Exercise all 64 tiles in the production comparator. The first tile
    # sees row 2 fail, then the last tile shortens the valid prefix to
    # row 0. Its one-ULP winner change must still precede both bad scores.
    baseline = np.zeros_like(logits, dtype='<f8')
    baseline[0, [0, -1]] = logits[0, [0, -1]] = 1.
    logits[0, -1] = np.nextafter(np.float32(1), np.float32(2))
    logits[1, -1], logits[2, 0] = -1., 2.
    for row, token, expected in (
            (0, 262143, ('draft top1', 0, 262143, 0)),
            (1, 262143, ('draft score mismatch', 1, 262143, 'float32', -1., 'float64', 0.)),
            (2, 0, ('draft score mismatch', 2, 0, 'float32', 2., 'float64', 0.))):
        try:
            check_draft_scores(logits, lambda block: baseline[:, block])
        except AssertionError as error:
            assert error.args[0] == expected, error.args[0]
        else:
            raise AssertionError(('accepted damaged tiled scores', expected))
        logits[row, token] = baseline[row, token]
    best, delta = check_draft_scores(logits, lambda block: baseline[:, block])
    np.testing.assert_array_equal(best, [0, 0, 0])
    assert delta == 0.
    logits.fill(0.)
    # The same bytes can describe one full vocabulary, two half rows,
    # or uint32 words. Validate the independent live oracle first.
    capture = logits[:1].tobytes() * 6
    check_live_retry_scores(io.BytesIO(capture), logits[:1], 1, 1)
    # Switched requests can have matching damaged score files, and
    # the cancelled one never reports its own accepted count.
    ids = [34, 1063, 2]
    live = np.zeros((2, 262144), dtype='<f4')
    live[0, 1063] = live[1, 2] = 1.
    check_live_switch_scores(ids, 0, 2, live, 3, [1063, 2])
    check_live_switch_scores(ids, 0, 1, live[:1], 1)
    # A shorter prompt and equally shortened capture used to agree on
    # every target byte. Keep the 19-token prompt independent of both.
    first = (0, 2, 20, None, live)
    check_live_switch_reference(ids, 5, 3, first, [1063, 2])
    check_live_switch_reference(ids, 3, 1, (0, 1, 20, None, live[:1]))
    # The extra output budget does not make the last seed reachable.
    # Check both a matching EOS and a different proposed continuation.
    for keep, scores in ((1, live[1:]), (0, live[:1])):
        try:
            check_live_switch_reference(ids, 4, 1, (1, keep, 21, None, scores))
        except AssertionError as error:
            assert error.args[0] == ('switch anchor', 1, 21, 1, 1)
        else:
            raise AssertionError(('accepted draft after terminal prediction', keep))
    for target, count, anchor, start in (
            (ids, 5, 0, 19), (ids, 5, 0, 21), (ids, 5, -1, 19),
            (ids, 5, 2, 22), (ids, 4, 0, 20), (ids[:-1], 5, 0, 20),
            ([34, 2, 2], 5, 0, 20), ([-1, 1063, 2], 5, 0, 20),
            ([262144, 1063, 2], 5, 0, 20), ([], 5, 0, 20)):
        try:
            check_live_switch_reference(target, count, 3, (anchor, 2, start, None, live), [1063, 2])
        except AssertionError as error:
            assert error.args[0][0] in ('switch target', 'switch anchor')
        else:
            raise AssertionError(('accepted invalid switch target', target, count, anchor, start))
    for scores, depth, proposals, keep, reason in (
            (live[:, :-1], 2, None, 2, 'retry reference layout'),
            (live[::-1], 2, None, 0, 'switch proposals'),
            (live[:1], 2, [1063], 1, 'switch proposals'),
            (live, 3, [1732, 2], 0, 'switch proposals'),
            (live, 2, None, 1, 'switch accepted')):
        try:
            check_live_switch_scores(ids, 0, keep, scores, depth, proposals)
        except AssertionError as error:
            assert error.args[0][0] == reason
        else:
            raise AssertionError(('accepted invalid switch reference', reason))
    for ref, depth in ((logits[:0], 0), (logits[:1], 2),
                       (logits[:1].reshape(2, -1), 2), (logits[:1].view('<u4'), 1)):
        try:
            check_live_retry_scores(io.BytesIO(capture), ref, depth, 1)
        except AssertionError as error:
            assert error.args[0] == ('retry reference layout', ref.shape, ref.dtype, depth)
        else:
            raise AssertionError(('bad retry reference accepted', ref.shape, ref.dtype, depth))
    logits[0, 4096] = np.nan
    try:
        check_live_retry_scores(io.BytesIO(logits[:1].tobytes() * 6), logits[:1], 1, 1)
    except AssertionError as error:
        assert error.args[0] == ('nonfinite draft output', 'retry reference', 0, 4096)
    else:
        raise AssertionError('matching NaN retry accepted')
    # A nonwinning score can change sign on either short trial without
    # affecting the accepted IDs or any of the target's hidden rows.
    window = np.zeros((3, 262144), dtype='<f4')
    window[:, 1] = [1., 2., 3.]
    for depth in (2, 3):
        pair = np.stack([window[:depth]] * 2)
        check_live_reset_scores(pair.tobytes(), window[:depth], depth)
        for request in range(2):
            for step in range(depth):
                pair[request, step, -1] = -0.
                try:
                    check_live_reset_scores(pair.tobytes(), window[:depth], depth)
                except AssertionError as error:
                    assert error.args[0] == ('live reset score', request, step, 262143, '0x80000000', '0x0')
                else:
                    raise AssertionError('changed live reset score accepted')
                pair[request, step, -1] = 0.
        for size in (pair.nbytes - 1, pair.nbytes + 1):
            try:
                check_live_reset_scores(bytes(size), window[:depth], depth)
            except AssertionError as error:
                assert error.args[0] == ('live reset score bytes', size, pair.nbytes)
            else:
                raise AssertionError('wrong live reset length accepted')
    # Corrupt a retry after a clean discard. Include damage on either
    # side of a vocabulary tile and a short final float on reset.
    scores = bytes(4 * 262144)
    for token in (0, 4095, 4096, 262143):
        for request in range(2):
            payload = bytearray(scores * 6)
            pos = (3 * request + 2) * len(scores) + token * 4
            payload[pos + 3] = 128
            try:
                check_retry_scores(io.BytesIO(payload[:-1] if token < 262143 else payload), [scores], 1)
            except AssertionError as error:
                assert error.args[0][:4] == ('draft mismatch', request, 2, 0)
                assert error.args[0][5:] == ('token', token, '00000080', '00000000')
            else:
                raise AssertionError(('retry score sign accepted', request, token))
    try:
        check_retry_scores(io.BytesIO((scores * 6)[:-1]), [scores], 1)
    except AssertionError as error:
        assert error.args[0] == ('draft mismatch', 1, 2, 0, len(scores) - 1,
                                 'token', 262143, '000000', '00000000')
    else:
        raise AssertionError('partial retry score accepted')
    actual = np.zeros((390, 4), dtype='<f4')
    ref = np.zeros_like(actual, dtype='<f8')
    # Broadcasting a single row or column of zeros would otherwise pass
    # both the tolerance and the top-token comparison.
    for got, expected in ((actual[:1], ref), (actual[:, :1], ref),
                          (actual, ref[:1]), (actual, ref[:, :1])):
        for check, args, label in (
                (first_score_error, (None, got, expected, 4096), ('draft score shape', 4096)),
                (check_draft_top1, (got, expected), ('draft top1 shape',))):
            try:
                check(*args)
            except AssertionError as error:
                assert error.args[0] == (*label, got.shape, expected.shape)
            else:
                raise AssertionError(('accepted broadcast', label, got.shape, expected.shape))
    # Bracket each tolerance edge with adjacent native scores. At 624
    # the combined allowance is exactly 1/8 and equality must pass.
    for value in (0., -1., 624.):
        allowance = (1 + abs(value)) / 5000
        for sign in (-1, 1):
            edge = np.float32(value + sign * allowance)
            if abs(float(edge) - value) > allowance:
                edge = np.nextafter(edge, np.float32(value))
            outside = np.nextafter(edge, np.float32(sign * np.inf))
            assert abs(float(edge) - value) <= allowance < abs(float(outside) - value)
            actual[389, -1], ref[389, -1] = edge, value
            assert first_score_error(None, actual, ref, 4096) is None
            actual[389, -1] = outside
            assert first_score_error(None, actual, ref, 4096) == (
                389, 4099, 'float32', float(outside), 'float64', value)
    actual[389, -1] = ref[389, -1] = 0
    actual[0, 0] = 1e-4
    assert first_score_error(None, actual, ref, 0) is None
    # A later vocabulary block contains the earlier history error.
    actual[389, 1] = 1.
    first = first_score_error(None, actual, ref, 0)
    assert first == (389, 1, 'float32', 1., 'float64', 0.)
    actual[14, 2:] = -1.
    first = first_score_error(first, actual, ref, 4096)
    assert first == (14, 4098, 'float32', -1., 'float64', 0.)
    assert first_score_error(first, actual, ref, 8192) == first
    actual[2, 0] = ref[2, 0] = np.inf
    assert first_score_error(first, actual, ref, 12288)[:2] == (2, 12288)
    ref[0, 1] = np.nan
    assert first_score_error(first, actual, ref, 16384)[:2] == (0, 16385)
    # Split the same history around token 4096 in different orders. The
    # earlier row beats a lower ID, then the lower ID breaks the row tie.
    actual = np.zeros((390, 9), dtype='<f4')
    ref = np.zeros_like(actual, dtype='<f8')
    actual[389, 0] = -2.
    actual[14, 3], ref[14, 3] = 1., -1.
    actual[14, 4] = np.nan
    ref[15, 8] = np.inf
    expected = (14, 4095, 'float32', 1., 'float64', -1.)
    for bounds in ((0, 4, 7, 9), (0, 3, 4, 9)):
        for blocks in permutations(zip(bounds, bounds[1:])):
            first = None
            for lo, hi in blocks:
                first = first_score_error(first, actual[:, lo:hi], ref[:, lo:hi], 4092 + lo)
            assert first == expected, (blocks, first)
    # Keep only three columns per block. Removing the earliest nonfinite
    # value must reveal the next one, even for matching infinities.
    actual.fill(0)
    ref.fill(0)
    actual[389, 0] = ref[389, 0] = np.inf
    ref[14, 5] = -np.inf
    actual[14, 6] = np.nan
    for row, col, token in ((14, 5, 4098), (14, 6, 8192), (389, 0, 0)):
        for order in permutations(range(3)):
            first = None
            for block in order:
                span = slice(3 * block, 3 * block + 3)
                first = first_score_error(first, actual[:, span], ref[:, span], 4096 * block)
            assert first[:2] == (row, token), (order, first)
            np.testing.assert_equal((first[3], first[5]), (actual[row, col], ref[row, col]))
        actual[row, col] = ref[row, col] = 0
    # Keep the last token of one vocabulary block and the first of
    # the next. B's earlier *local* position must not hide A's tail.
    # A finite native value cannot validate either damaged reference.
    initial = np.zeros((390, 2), dtype='<f8')
    following = np.zeros((23, 2), dtype='<f8')
    initial[389, 1], following[14, 0] = np.nan, -np.inf
    refs = np.vstack([initial, following])
    native = np.zeros_like(refs, dtype='<f4')
    for row, col in ((389, 1), (390 + 14, 0)):
        for order in ((0, 1), (1, 0)):
            first = None
            for index in order:
                part = slice(index, index + 1)
                first = first_score_error(first, native[:, part], refs[:, part], 4095 + index)
            assert first[:5] == (row, 4095 + col, 'float32', 0., 'float64'), first
            np.testing.assert_equal(first[5], refs[row, col])
        refs[row, col] = 0.
    assert first_score_error(None, native, refs, 4095) is None
    # Keep all three blocks exactly on the inclusive tolerance edge,
    # except for one extra ULP at each of three competing locations.
    # Repair in history/token order, independent of block traversal.
    for sign in (-1, 1):
        ref.fill(624.)
        edge = np.float32(624 + sign * .125)
        outside = np.nextafter(edge, np.float32(sign * np.inf))
        actual.fill(edge)
        locations = ((14, 3), (14, 4), (389, 8))
        for row, col in locations:
            actual[row, col] = outside
        for location in (*locations, None):
            expected = None if location is None else (
                location[0], 4092 + location[1], 'float32', float(outside), 'float64', 624.)
            for blocks in permutations(((0, 4), (4, 8), (8, 9))):
                first = None
                for lo, hi in blocks:
                    first = first_score_error(first, actual[:, lo:hi], ref[:, lo:hi], 4092 + lo)
                assert first == expected, (blocks, first)
            if location is not None:
                actual[location] = edge
    # Adjacent vocabulary blocks tie after conversion to the native dtype.
    # The lower ID wins, even when the next token differs by just one ULP.
    # Signed zero still ties. The smallest positive subnormal breaks it.
    for left, right in ((1., 1.), (-0., 0.), (0., -0.)):
        scores = np.full((3, 8192), -1., dtype='<f4')
        scores[:, 4095:4097] = left, right
        np.testing.assert_array_equal(check_draft_top1(scores, scores.copy()), [4095] * 3)
        changed = scores.copy()
        changed[1:, 4096] = np.nextafter(np.float32(right), np.float32(2))
        assert first_score_error(None, changed, scores, 0) is None
        try:
            check_draft_top1(changed, scores)
        except AssertionError as error:
            assert error.args[0] == ('draft top1', 1, 4096, 4095)
        else:
            raise AssertionError('accepted changed token across vocabulary blocks')
    # A within-tolerance flip in the image prefix can precede an
    # out-of-tolerance EOS score. The bad row itself has no valid winner.
    reference = np.zeros((390, 2), dtype='<f4')
    native = reference.copy()
    native[14, 1] = np.nextafter(np.float32(0), np.float32(1))
    for pos in (389, 14, 0):
        native[pos, 0] = -1.
        first = first_score_error(None, native, reference, 0)
        assert first[:2] == (pos, 0)
        try:
            check_draft_top1(native, reference, first_error=first)
        except AssertionError as error:
            expected = ('draft top1', 14, 1, 0) if pos > 14 else ('draft score mismatch', *first)
            assert error.args[0] == expected, error.args[0]
        else:
            raise AssertionError(('accepted damaged draft history', pos))
        native[pos, 0] = 0.
    # Retain only the first row of a fresh request and its reset, but
    # use the entire vocabulary. A last-block winner can become a tie
    # on reset while every score still passes the numerical threshold.
    fresh = np.zeros((1, 262144), dtype='<f4')
    fresh[0, [4095, -1]] = 1.
    winner = fresh.copy()
    winner[0, -1] = np.nextafter(np.float32(1), np.float32(2))
    for original, reset, expected, got in ((winner, fresh, 262143, 4095),
                                            (fresh, winner, 4095, 262143)):
        pair = np.vstack([original, reset])
        baseline = np.vstack([original, original])
        assert first_score_error(None, pair, baseline, 0) is None
        np.testing.assert_array_equal(check_draft_top1(pair, pair), [expected, got])
        try:
            check_draft_top1(pair, baseline)
        except AssertionError as error:
            assert error.args[0] == ('draft top1', 1, got, expected)
        else:
            raise AssertionError('accepted changed first prediction on reset')
    # Exchanging the outer vocabulary blocks can leave the winning
    # token intact. Check both traversal orders, then repair one block.
    target = np.zeros((1, 262144), dtype='<f4')
    target[0, [4095, 4096, -1]] = [-1., 2., -2.]
    swapped = target.copy()
    swapped[:, :4096], swapped[:, -4096:] = target[:, -4096:], target[:, :4096]
    np.testing.assert_array_equal(check_draft_top1(swapped, target), [4096])
    for token, observed, expected in ((4095, -2., -1.), (262143, -1., -2.)):
        for order in ((0, 258048), (258048, 0)):
            first = None
            for start in order:
                span = slice(start, start + 4096)
                first = first_score_error(first, swapped[:, span], target[:, span], start)
            assert first == (0, token, 'float32', observed, 'float32', expected), first
        swapped[0, token] = expected
    np.testing.assert_array_equal(swapped, target)
    # A transposed last tile moves an invalid reference from column
    # 63 to 4032. Clearing it on one side must expose the other side.
    ref = np.zeros((1, 4096), dtype='<f8')
    ref[0, 63] = np.inf
    actual = ref.reshape(64, 64).T.reshape(1, 4096).astype('<f4')
    for token, got, expected in ((258111, 0., np.inf), (262080, np.inf, 0.)):
        assert first_score_error(None, actual, ref, 258048) == (
            0, token, 'float32', got, 'float64', expected)
        ref[0, token - 258048] = actual[0, token - 258048] = 0.
    assert first_score_error(None, actual, ref, 258048) is None
    # Two short image histories share the long-run score checker. A's
    # final token beats a lower token number on the first row of B.
    short = np.zeros((46, 4097), dtype='<f4')
    short[:23, 4096] = 1.
    short[23:, 4095] = 1.
    short_ref = short.astype('<f8')
    short_ref[22, 4096] += 2.**-27
    ids, delta = check_draft_scores(short, lambda block: short_ref[:, block])
    np.testing.assert_array_equal(ids, [4096] * 23 + [4095] * 23)
    assert delta == 2.**-27
    short[22, 4096] = short[23, 0] = -1.
    for row, token in ((22, 4096), (23, 0)):
        try:
            check_draft_scores(short, lambda block: short_ref[:, block])
        except AssertionError as error:
            assert error.args[0][:3] == ('draft score mismatch', row, token)
        else:
            raise AssertionError(('missed short image mismatch', row, token))
        short[row, token] = short_ref[row, token]
    # The last FP64 value that rounds to max finite is legal. Its
    # successor rounds to infinity, even for a losing negative token.
    limit = 2.**128 - 2.**103
    for sign in (-1, 1):
        scores = np.zeros((2, 4097), dtype='<f4')
        scores[0, -1] = sign * np.finfo(np.float32).max
        ref = scores.astype('<f8')
        ref[0, -1] = sign * np.nextafter(limit, 0.)
        best, _ = check_draft_scores(scores, lambda block: ref[:, block])
        assert best[0] == (4096 if sign > 0 else 0)
        ref[0, -1] = sign * limit
        scores[1, 0] = 1.  # A later row fails in the earlier tile.
        try:
            check_draft_scores(scores, lambda block: ref[:, block])
        except AssertionError as error:
            assert error.args[0] == ('draft score mismatch', 0, 4096, 'float32',
                                     float(scores[0, -1]), 'float64', sign * limit)
        else:
            raise AssertionError(('accepted nonfinite rounded oracle', sign))
    # Exercise the production tile loop with strided rows, a short final
    # tile and FP64 differences that vanish when rounded to FP32.
    for shape in ((0, 4096), (390, 0)):
        try:
            check_draft_scores(np.empty(shape), None)
        except AssertionError as error:
            assert error.args[0] == ('empty draft scores', shape)
        else:
            raise AssertionError(('accepted empty history', shape))
    native = np.full((390, 8194), -2., dtype='<f4')[:, 1:]
    native[:, [4095, 4096, 8192]] = -1.
    native[1::3, 4096] = 0.
    native[2::3, 8192] = 1.
    oracle = native.astype('<f8')
    oracle[::3, 4096] += 2.**-27
    best, delta = check_draft_scores(native, lambda block: oracle[:, block])
    np.testing.assert_array_equal(best, [4095, 4096, 8192] * 130)
    assert delta == 2.**-27
    native[389, 0] = -3.
    native[14, 8192] = np.nextafter(np.float32(1), np.float32(0))
    native[14, 4096] = 1.
    oracle[14, 4096] = 1. - 2.**-24
    for expected in (('draft top1', 14, 4096, 8192),
                     ('draft score mismatch', 389, 0, 'float32', -3., 'float64', -2.)):
        try:
            check_draft_scores(native, lambda block: oracle[:, block])
        except AssertionError as error:
            assert error.args[0] == expected, error.args[0]
        else:
            raise AssertionError(('accepted damaged vocabulary tile', expected))
        native[14] = oracle[14]
    print('PASS synthetic draft score ordering and nonfinite rejection')


def switch_input_test():
    a = np.zeros((390, 3074), dtype='<u4')
    a[:, 0] = np.arange(len(a))
    a[:, 1] = np.arange(len(a)) + 100
    a[388, 1] = 262143
    a[389, 1] = 2
    b = a[:23].copy()
    b[14, -1] = 0x3f800000
    first, second = a.tobytes(), b.tobytes()
    check_switch_inputs(first, second)
    faults = 0
    # A valid but wrong token, or one bit in an otherwise stable
    # activation, can be common to both inputs or fall outside B.
    tokens, hidden = a[:, 1].tolist(), a[:, 2:].view('<f4')
    check_long_inputs(first, tokens, hidden)
    # An earlier changed sign must remain visible when the final word
    # in the same hidden row is nonfinite. Repair only the first word.
    for name, source, i, request, phase in (
            ('initial', a, 389, 0, 'long input'), ('new', b, 13, 1, 'input hidden')):
        damaged = source.copy()
        damaged[i, 2] = 0x80000000
        damaged[i, -1] = 0x7fc00000
        reference = damaged[:, 2:].view('<f4').copy()
        reference[i, 0] = 0.
        for expected in (('EOS mismatch', request, phase, i, 0, '0x80000000', '0x0'),
                         ('nonfinite draft input', name, i, 3071)):
            try:
                if request:
                    check_switch_inputs(first, damaged.tobytes())
                else:
                    check_long_inputs(damaged.tobytes(), tokens, reference)
            except AssertionError as error:
                assert error.args[0] == expected
            else:
                raise AssertionError(('missed mixed hidden errors', expected))
            damaged[i, 2] = 0
            faults += 1
    for i, word, value, expected in (
            (0, 1, 262144, 'draft input vocabulary'),
            (18, 1, 2, 'draft input EOS'),
            (388, 1, 2, 'draft input EOS'),
            (389, 1, 262143, 'draft input EOS'),
            (14, 2, 0x7fc00000, 'nonfinite draft input'),
            (389, 3073, 0xff800000, 'nonfinite draft input')):
        damaged = a.copy()
        damaged[i, word] = value
        try:
            check_long_inputs(damaged.tobytes(), damaged[:, 1].tolist(), damaged[:, 2:].view('<f4'))
        except AssertionError as error:
            assert error.args[0] == (expected, 'initial', i, value if word == 1 else word - 2)
        else:
            raise AssertionError(('accepted invalid teacher reference', i, word))
        faults += 1
    for i in (0, 14, 22, 23, 388, 389):
        damaged = a.copy()
        damaged[i, -1] = 0x80000000
        damaged[i, 1] ^= 1
        for label in (('long input header', i), ('EOS mismatch', 0, 'long input', i, 3071)):
            try:
                check_long_inputs(damaged.tobytes(), tokens, hidden)
            except AssertionError as error:
                assert error.args[0][:len(label)] == label
            else:
                raise AssertionError(('missed serialized input fault', i))
            damaged[i, 1] = a[i, 1]
            faults += 1
    for rows, i, j, bits, expected in (
        (a, 389, 0, 388, ('draft input position', 'initial', 389)),
        (b, 0, 0, 1, ('draft input position', 'new', 0)),
        (a, 23, 1, 262144, ('draft input vocabulary', 'initial', 23, 262144)),
        (b, 14, 1, 0xffffffff, ('draft input vocabulary', 'new', 14, 0xffffffff)),
        (a, 388, 1, 2, ('draft input EOS', 'initial', 388, 2)),
        (a, 389, 1, 262143, ('draft input EOS', 'initial', 389, 262143)),
        (b, 22, 1, 2, ('draft input EOS', 'new', 22, 2)),
        (b, 22, 1, 123, ('EOS mismatch', 1, 'input token', 22, 0)),
        (b, 13, -1, 1, ('EOS mismatch', 1, 'input hidden', 13, 3071)),
        (a, 389, -1, 0xff800000, ('nonfinite draft input', 'initial', 389, 3071)),
        (b, 14, -1, 0x7fc00000, ('nonfinite draft input', 'new', 14, 3071)),
        (b, 22, -1, 0x7f800000, ('nonfinite draft input', 'new', 22, 3071)),
    ):
        saved = rows[i, j]
        rows[i, j] = bits
        try:
            check_switch_inputs(a.tobytes(), b.tobytes())
        except AssertionError as error:
            assert error.args[0][:len(expected)] == expected
        else:
            raise AssertionError(('missed input fault', i, j))
        rows[i, j] = saved
        faults += 1
    for i, token, reason in ((0, 262144, 'draft input vocabulary'), (18, 2, 'draft input EOS')):
        saved = a[i, 1]
        a[i, 1] = b[i, 1] = token
        try:
            check_switch_inputs(a.tobytes(), b.tobytes())
        except AssertionError as error:
            assert error.args[0] == (reason, 'initial', i, token)
        else:
            raise AssertionError(('accepted shared invalid token', i, token))
        a[i, 1] = b[i, 1] = saved
        faults += 1
    for name, rows in (('initial', a), ('new', b)):
        damaged = rows.copy()
        damaged[-1, 0] -= 1
        damaged[-1, 2] = 0x7f800000
        damaged[0, -1] = 0x7fc00000
        for expected in (('nonfinite draft input', name, 0, 3071),
                         ('draft input position', name, len(rows) - 1, len(rows) - 2)):
            pair = (damaged.tobytes(), second) if name == 'initial' else (first, damaged.tobytes())
            try:
                check_switch_inputs(*pair)
            except AssertionError as error:
                assert error.args[0] == expected
            else:
                raise AssertionError(('missed mixed input faults', name))
            damaged[0] = rows[0]
            faults += 1
    signed_zero = a[:23].copy()
    signed_zero[14, -1] = 0x80000000
    # A producer can renumber swapped payloads correctly. Check the
    # token, shared prefix and image boundary independently of position.
    swapped_tokens, crossed_prefix, late_image = (b.copy() for _ in range(3))
    swapped_tokens[[14, 22], 1:] = b[[22, 14], 1:]
    crossed_prefix[[13, 14], 2:] = b[[14, 13], 2:]
    late_image[[14, 22], 2:] = b[[22, 14], 2:]
    mixed = b.copy()
    mixed[1, 2] = 0x3f800000
    mixed[22, 1] = 101
    stale_tail = a[:23].copy()
    stale_tail[22, 0] = 21
    for left, right, expected in (
        (first, mixed.tobytes(), ('EOS mismatch', 1, 'input hidden', 1, 0, '0x3f800000', '0x0')),
        (first, stale_tail.tobytes(), 'stale input image row'),
        (first[:-1], second, 'draft input length'),
        (first, second + b'x', 'draft input length'),
        (first, a[:23].tobytes(), 'stale input image row'),
        (first, signed_zero.tobytes(), 'stale input image row'),
        (first, swapped_tokens.tobytes(), ('EOS mismatch', 1, 'input token', 14, 0, '0x7a', '0x72')),
        (first, crossed_prefix.tobytes(), ('EOS mismatch', 1, 'input hidden', 13, 3071, '0x3f800000', '0x0')),
        (first, late_image.tobytes(), 'stale input image row'),
    ):
        try:
            check_switch_inputs(left, right)
        except AssertionError as error:
            assert error.args[0] == expected or error.args[0][0] == expected
        else:
            raise AssertionError(('missed input fault', expected))
        faults += 1
    print('PASS synthetic switch inputs rows', len(a), len(b), 'faults', faults)


def overwrite_test(first):
    # Test both the short injected probe and a full history with rejections
    # at adjacent positions and immediately before the final EOS.
    faults = 0
    for count, other, positions in ((23, 390, (19,)), (390, 23, (19, 20, 389))):
        fresh = first[:count]
        wrong = {pos + i: pos for i, pos in enumerate(positions)}
        rows = np.insert(fresh, positions, fresh[list(positions)])
        rows['output'][list(wrong), 1] = 2.
        check_overwrite(rows, fresh, wrong, expected_rows=count)
        # Both histories are valid in isolation. A matching reference,
        # replay and rejection map from the other probe must still fail.
        try:
            check_overwrite(rows, fresh, wrong, expected_rows=other)
        except AssertionError as error:
            assert error.args[0] == ('draft overwrite reference length', count, other)
        else:
            raise AssertionError(('accepted wrong overwrite probe', count, other))
        faults += 1

        # Truncate before the last teacher row (including any draft at
        # that cursor). Even a consistent rejection map cannot excuse it.
        for cut in (len(fresh) - 1, len(fresh) - 2):
            kept = {i: pos for i, pos in wrong.items() if pos < cut}
            stop = cut + len(kept)
            for actual, ref, expected in (
                    (rows[:stop], fresh, ('draft overwrite length', stop, len(fresh), len(kept))),
                    (rows, fresh[:cut], ('draft overwrite reference length', cut, count)),
                    (rows[:stop], fresh[:cut], ('draft overwrite reference length', cut, count))):
                try:
                    check_overwrite(actual, ref, kept, expected_rows=count)
                except AssertionError as error:
                    assert error.args[0] == expected, error.args[0]
                else:
                    raise AssertionError(('accepted truncated overwrite', cut))
                faults += 1

        def reject(expected):
            try:
                check_overwrite(rows, fresh, wrong, expected_rows=count)
            except AssertionError as error:
                assert error.args[0][:len(expected)] == expected, (error.args[0], expected)
            else:
                raise AssertionError(('missed draft overwrite error', expected))

        # A shared invalid value also passes a bitwise comparison.
        fresh['output'][0, 1] = rows['output'][0, 1] = np.inf
        reject(('nonfinite draft output', 'capture', 0, 1))
        fresh['output'][0, 1] = rows['output'][0, 1] = 0.
        faults += 1
        for i, pos in wrong.items():
            # Matching final predictions cannot excuse a damaged proposal
            # route. Its first invalid field precedes a bad output score.
            rows['output'][i, 1] = np.inf
            for field in fresh.dtype['block'].names:
                values = rows['block'][field][i]
                saved = values[-1]
                if field == 'ids':
                    values[-1] = values[0]
                    reason = 'invalid draft expert'
                else:
                    values[-1] = np.nan
                    reason = 'nonfinite draft route'
                reject((reason, 'rejected', i, field, len(values)-1))
                values[-1] = saved
                faults += 1
            reject(('nonfinite draft output', 'rejected', i, 1))
            rows['output'][i, 1] = fresh['output'][pos, 1]
            reject(('unchanged draft proposal', i, pos))
            rows['output'][i, 1] = 2.
            faults += 2
            # On the corrected row even a signed-zero change is a failure.
            # Preserve both physical capture row and canonical position.
            rows['output'][i+1, 0] = -0.
            for field in fresh.dtype['block'].names:
                values = rows['block'][field][i+1]
                saved = values[-1]
                values[-1] = 511 if field == 'ids' else -0.
                reject(('draft overwrite', i+1, pos, field, len(values)-1))
                values[-1] = saved
                faults += 1
            reject(('draft overwrite', i+1, pos, 'output', 0, '0x80000000', '0x0'))
            rows['output'][i+1, 0] = 0.
            faults += 1
            # Preserve every prediction and both bitwise copies of the
            # repair. The independent route invariants must still hold.
            for field in fresh.dtype['block'].names:
                actual = rows['block'][field][i+1]
                reference = fresh['block'][field][pos]
                saved = reference[-1]
                if field == 'ids':
                    actual[-1] = reference[-1] = reference[0]
                    reason = 'invalid draft expert'
                else:
                    actual[-1] = reference[-1] = np.nan
                    reason = 'nonfinite draft route'
                reject((reason, 'capture', i+1, field, len(actual)-1))
                actual[-1] = reference[-1] = saved
                faults += 1
        check_overwrite(rows, fresh, wrong, expected_rows=count)
    print('PASS synthetic draft overwrite rows 23 390 faults', faults)


def recursive_window(records, fresh, anchor):
    """The seed still uses the target state; only its two successors diverge."""
    if len(fresh) != 390 or len(records) != anchor + 3:
        raise AssertionError(('recursive EOS layout', anchor, len(records), len(fresh)))
    compare_draft_rows(records[:anchor+1], fresh[:anchor+1], 'recursive EOS prefix', anchor)
    return records[anchor:].copy()


def switch_test():
    # Keep all 512 experts, ten ordered IDs and the real request lengths.
    # Abbreviate state and output widths so the fixture needs no weights.
    block = np.dtype([('attention', '<f4', 2), ('logits', '<f4', 512), ('ids', '<i4', 10),
                      ('weights', '<f4', 10), ('routed', '<f4', 2),
                      ('shared', '<f4', 2), ('hidden', '<f4', 2)])
    first = np.zeros(390, dtype=[('block', block), ('output', '<f4', 2)])
    first['block']['ids'] = np.arange(10) + np.arange(390)[:, None]
    first['block']['logits'][14, 14:16] = 2.
    first['block']['weights'][:] = .316
    first['block']['weights'][14] = [.46] * 2 + [.32] * 7 + [0.]
    # The leading eight experts on row 22 have identical nonzero scores
    # and weights. The independent reference still fixes their rank order.
    first['block']['logits'][22, 22:30] = 1.
    first['block']['weights'][22] = [0.375] * 8 + [0.08] * 2
    overwrite_test(first)
    for anchor in (386, 387):
        records = first[:anchor+3].copy()
        records['output'][anchor+1:, 0] = 1.
        assert recursive_window(records, first, anchor).tobytes() == records[-3:].tobytes()
        for pos, field in ((0, 'output'), (14, 'hidden'), (anchor-1, 'output'), (anchor, 'ids')):
            broken = records.copy()
            target = broken if field == 'output' else broken['block']
            target[field].view('<u4')[pos, 1] ^= 1
            try:
                recursive_window(broken, first, anchor)
            except AssertionError as error:
                assert error.args[0][:5] == ('recursive EOS prefix', anchor, pos, field, 1)
            else:
                raise AssertionError(('accepted stale recursive prefix', anchor, pos, field))
    second = first[:23].copy()
    # Same experts, different ordering at the first image-dependent row.
    second['block']['ids'][14, :2] = second['block']['ids'][14, 1::-1].copy()
    # The short history also diverges at its last position, even though
    # both images select token zero there.
    second['block']['ids'][22, -2:] = first['block']['ids'][22, -2:][::-1]
    second['output'][22, 1] = -1.
    for name, expected in (('initial', first[:23]), ('new', second)):
        captured = expected.copy()
        check_short_reference(captured, expected['block'], name)
        captured['output'][22, 1] = np.inf
        for field in block.names:
            bits = captured['block'][field][14].view('<u4')
            bits[-1] ^= 1
            try:
                check_short_reference(captured, expected['block'], name)
            except AssertionError as error:
                assert error.args[0][:5] == ('short draft block', name, 14, field, len(bits)-1)
            else:
                raise AssertionError(('missed short reference mismatch', name, field))
            bits[-1] ^= 1
        try:
            check_short_reference(captured, expected['block'], name)
        except AssertionError as error:
            assert error.args[0] == ('nonfinite draft output', name, 22, 1)
        else:
            raise AssertionError(('accepted invalid short output', name))
    print('PASS short draft references rows 46 faults 16')
    short = np.concatenate([first[:23], second, first[:23]])
    check_short_switch(short, first[:23], second)
    # A late invalid score must not mask any earlier misplaced image,
    # including its return to A before the final vocabulary record.
    short['output'][-1, 1] = np.inf
    for start, phase, source in ((0, 'initial', second), (23, 'new', first), (46, 'reset', second)):
        saved = short[start+14].copy()
        short[start+14] = source[14]
        try:
            check_short_switch(short, first[:23], second)
        except AssertionError as error:
            assert error.args[0][:5] == ('short draft replay', phase, 14, 'ids', 0), error.args[0]
        else:
            raise AssertionError(('accepted crossed image', phase))
        short[start+14] = saved
    try:
        check_short_switch(short, first[:23], second)
    except AssertionError as error:
        assert error.args[0][:5] == ('short draft replay', 'reset', 22, 'output', 1)
    else:
        raise AssertionError('accepted nonfinite short reset')
    for source, target in ((first[:23], second), (second, first[:23])):
        repair = np.concatenate([source, target[15:], target[14:]])
        for field in ('shared', 'hidden'):
            repair['block'][field][23:31, 0] += 1.
        repair['output'][23:31, 0] += 1.
        repair['block']['attention'][23:31, 1] = 1.
        check_image_repair(repair, source, target, local_width=1)
        # Correct downstream differences cannot excuse a stale control
        # that changed only later rows, or just the sign bit of zero.
        history = repair['block']['attention'][23:31, 1]
        for value in (-0., 1e-4):
            history[0] = value
            try:
                check_image_repair(repair, source, target, local_width=1)
            except AssertionError as error:
                assert error.args[0] == ('unchanged stale draft', 15, 'attention')
            else:
                raise AssertionError(('accepted unchanged stale attention', value))
        history[0] = 1.
        history[1:] = 0.
        check_image_repair(repair, source, target, local_width=1)
        # The stale and repaired runs reuse the original cursor numbers.
        # Flip only the routed sign bit, leaving every output unchanged.
        # Physical capture order must win over the repeated positions.
        words = repair['block']['routed'].view('<u4')
        flips = ((22, ('draft repair', 'prefix', 22)),
                 (23, ('stale route mismatch', 15)),
                 (31, ('draft repair', 'repaired', 14)))
        for index, _ in flips:
            words[index, -1] ^= 0x80000000
        for index, label in flips:
            try:
                check_image_repair(repair, source, target, local_width=1)
            except AssertionError as error:
                assert error.args[0] == (*label, 'routed', 1, '0x80000000', '0x0'), error.args[0]
            else:
                raise AssertionError(('missed routed bit flip', label))
            words[index, -1] ^= 0x80000000
        check_image_repair(repair, source, target, local_width=1)
        for i in range(23, 31):
            attention = repair['block']['attention'][i]
            for col, fault, expected in (
                    (0, -0., ('EOS mismatch', 1, 'stale local', i-8, 0)),
                    (1, np.nan, ('nonfinite stale draft', i-8, 'attention', 1))):
                saved = attention[col]
                attention[col] = fault
                try:
                    check_image_repair(repair, source, target, local_width=1)
                except AssertionError as error:
                    assert error.args[0][:len(expected)] == expected, error.args[0]
                else:
                    raise AssertionError(('missed stale attention', i, col))
                attention[col] = saved
        # A clean repair cannot excuse an earlier prefix mismatch.
        for i in range(40):
            saved = repair['output'][i].copy()
            if i < 23:
                repair['output'][i, 0] = -0.
                expected = ('draft repair', 'prefix', i, 'output', 0)
            elif i < 31:
                repair['output'][i, 0] = 0.
                expected = ('unchanged stale draft', i-8, 'output')
            else:
                repair['output'][i, 0] = -0.
                expected = ('draft repair', 'repaired', i-17, 'output', 0)
            try:
                check_image_repair(repair, source, target, local_width=1)
            except AssertionError as error:
                assert error.args[0][:len(expected)] == expected, error.args[0]
            else:
                raise AssertionError(('missed draft repair fault', i))
            repair['output'][i] = saved
        # A damaged final score must not hide a stale route or state.
        repair['output'][-1, 0] = np.inf
        for field in ('logits', 'ids', 'weights', 'routed', 'shared', 'hidden', 'output'):
            values = repair['output'] if field == 'output' else repair['block'][field]
            bits = values[30].view('<u4')
            saved = bits.copy()
            # Insert the last fault first. When both are corrupt the
            # earlier column must supersede it in the same physical row.
            for col in (len(bits) - 1, 0):
                if field in ('shared', 'hidden', 'output'):
                    values[30, col] = np.nan
                    expected = ('nonfinite stale draft', 22, field, col)
                else:
                    bits[col] ^= 1
                    expected = ('stale route mismatch', 22, field, col,
                                hex(int(bits[col])), hex(int(saved[col])))
                try:
                    check_image_repair(repair, source, target, local_width=1)
                except AssertionError as error:
                    assert error.args[0] == expected, error.args[0]
                else:
                    raise AssertionError(('missed stale draft field', field, col))
            bits[:] = saved
    print('PASS synthetic image repair rows 40 directions 2 faults 150')
    rows = np.concatenate([first, first, second, second])
    check_draft_switch(rows, first, second)
    check_draft_switch(rows[:780], first)

    def expect_replay_error(mixed, phase, row, field, col):
        try:
            check_draft_switch(mixed, first, second)
        except AssertionError as error:
            assert error.args[0][:5] == ('draft replay', phase, row, field, col)
        else:
            raise AssertionError(('missed draft replay fault', phase, row, field, col))

    faults = 0
    # The actual CLI capture must not scan every score before comparing
    # the first route. Cover both the EOS-only and switched CLI layouts.
    from unittest.mock import patch
    for count, reference, phase, last in ((780, None, 'reset', 389), (826, second, 'new-reset', 22)):
        mixed = rows[:count].copy()
        mixed['block']['ids'][14, 0] = 15
        mixed['output'][-1, 1] = np.inf
        for expected in (('initial', 14, 'ids', 0), (phase, last, 'output', 1)):
            with patch.object(subprocess, 'check_output', return_value=mixed.tobytes()):
                capture = capture_draft_rows('prefix', 'root', b'', count, rows.dtype)
            try:
                check_draft_switch(capture, first, reference)
            except AssertionError as error:
                assert error.args[0][:5] == ('draft replay', *expected)
            else:
                raise AssertionError(('accepted damaged draft capture', expected))
            mixed[14] = first[14]
            faults += 1
        for raw in (mixed.tobytes()[:-1], mixed.tobytes() + b'x'):
            with patch.object(subprocess, 'check_output', return_value=raw):
                try:
                    capture_draft_rows('prefix', 'root', b'', count, rows.dtype)
                except AssertionError as error:
                    assert error.args[0] == ('draft capture bytes', len(raw), mixed.nbytes)
                else:
                    raise AssertionError('accepted incorrect draft capture size')
            faults += 1
    # The final two common routes can be interleaved while both reset
    # outputs still agree. Repair in capture order, including the sign
    # of a zero that changes only on reset and leaves top-1 unchanged.
    mixed = rows.copy()
    for start in (0, len(first), 2 * len(first), 2 * len(first) + len(second)):
        ids = mixed['block']['ids'][start:start+14]
        ids[[12, 13]] = ids[[13, 12]]
    for phase, start in (('initial', 0), ('reset', len(first)),
                         ('new', 2 * len(first)), ('new-reset', 2 * len(first) + len(second))):
        if phase in ('reset', 'new-reset'):
            mixed['output'][start + 12, 1] = -0.
        for pos in (12, 13):
            expect_replay_error(mixed, phase, pos, 'ids', 0)
            mixed['block']['ids'][start + pos] = rows['block']['ids'][start + pos]
            faults += 1
            if pos == 12 and phase in ('reset', 'new-reset'):
                expect_replay_error(mixed, phase, pos, 'output', 1)
                mixed['output'][start + pos] = rows['output'][start + pos]
                faults += 1
    check_draft_switch(mixed, first, second)
    # Cross-wire the two images' rankings at the switch. The scores,
    # weights and selected experts agree, but their tied order differs.
    # Restoring just A must expose B's error, including on reset.
    for a, phase_a in ((14, 'initial'), (len(first) + 14, 'reset')):
        for b, phase_b in ((2 * len(first) + 14, 'new'),
                           (2 * len(first) + len(second) + 14, 'new-reset')):
            mixed = rows.copy()
            mixed[[a, b]] = mixed[[b, a]]
            expect_replay_error(mixed, phase_a, 14, 'ids', 0)
            mixed[a] = rows[a]
            expect_replay_error(mixed, phase_b, 14, 'ids', 0)
            faults += 2
    # A stale output at the end of the original request precedes even
    # a damaged first row of its reset. Both corruptions keep token zero.
    for phase, start, count in (('initial', 0, len(first)), ('new', 2 * len(first), len(second))):
        for pos in (0, 14, count - 1):
            mixed = rows.copy()
            mixed['output'][start + count - 1, 1] = -2.
            mixed['output'][start + count + pos, 0] = -0.
            expect_replay_error(mixed, phase, count - 1, 'output', 1)
            faults += 1
    # The first row is shared by A and B. Reusing the same stale tail
    # in both slots would survive a comparison between those two rows.
    reset, new = len(first), 2 * len(first)
    for stale, field, col in ((first[-1], 'ids', 0), (second[-1], 'logits', 22)):
        mixed = rows.copy()
        mixed[[reset, new]] = stale
        expect_replay_error(mixed, 'reset', 0, field, col)
        mixed[reset] = rows[reset]
        expect_replay_error(mixed, 'new', 0, field, col)
        faults += 2
    # Exchange the tail of A's reset with the head of B's reset.
    # The last B route also swaps two (ID, weight) pairs intact.
    # Restoring only the ranking leaves the weight sum unchanged.
    mixed = rows.copy()
    a_tail, b_head = new - 1, new + len(second)
    mixed[[a_tail, b_head]] = rows[[b_head, a_tail]]
    for field in ('ids', 'weights'):
        pair = mixed['block'][field][-1, 7:9]
        pair[:] = pair[::-1].copy()
    for index, phase, pos in ((a_tail, 'reset', 389), (b_head, 'new-reset', 0)):
        expect_replay_error(mixed, phase, pos, 'ids', 0)
        mixed[index] = rows[index]
        faults += 1
    for field in ('ids', 'weights'):
        expect_replay_error(mixed, 'new-reset', 22, field, 7)
        mixed['block'][field][-1] = rows['block'][field][-1]
        faults += 1
    check_draft_switch(mixed, first, second)
    # Exchange the whole first and last rows of B, including all route
    # fields. A repeatable swap survives a comparison of B with its reset.
    # Restore each displaced row in order and require the next location.
    for runs in ((0,), (1,), (0, 1)):
        mixed = rows.copy()
        for run in runs:
            start = 2 * len(first) + run * len(second)
            end = start + len(second) - 1
            mixed[[start, end]] = rows[[end, start]]
        for run in runs:
            phase = 'new-reset' if run else 'new'
            start = 2 * len(first) + run * len(second)
            for pos in (0, len(second) - 1):
                expect_replay_error(mixed, phase, pos, 'logits', 22)
                mixed[start + pos] = rows[start + pos]
                faults += 1
        check_draft_switch(mixed, first, second)
    # Exchange the first image-dependent row and the tail within or
    # across B runs. The same two token predictions still win.
    for first_run in (0, 1):
        for last_run in (0, 1):
            a = 2 * len(first) + first_run * len(second) + 14
            b = 2 * len(first) + last_run * len(second) + 22
            phase = 'new-reset' if first_run and last_run else 'new'
            for field in ('ids', 'output'):
                mixed = rows.copy()
                data = mixed['block']['ids'] if field == 'ids' else mixed['output']
                data[[a, b]] = data[[b, a]]
                expect_replay_error(mixed, phase, 14 if a < b else 22, field, int(field == 'output'))
                faults += 1
    # Copy just the old image's last corresponding row, or only its
    # output. If both B runs are stale they still match each other.
    for tails, phase in (([802], 'new'), ([825], 'new-reset'), ([802, 825], 'new')):
        for field, column in (('ids', 8), ('output', 1)):
            mixed = rows.copy()
            if field == 'ids':
                mixed[tails] = first[22]
            else:
                mixed['output'][tails] = first['output'][22]
            expect_replay_error(mixed, phase, 22, field, column)
            faults += 1
    # Swap only tied IDs. When both tails differ, try both the same
    # corruption and a mirrored one that can start earlier on reset.
    for tails, phase, mirror in (([802], 'new', False), ([825], 'new-reset', False),
                                 ([802, 825], 'new', False), ([802, 825], 'new', True)):
        for left, right in combinations(range(8), 2):
            if mirror and left + right == 7:
                continue  # symmetric pair already covered
            mixed = rows.copy()
            ids = mixed['block']['ids']
            for tail in tails:
                i, j = (7 - right, 7 - left) if mirror and tail == 825 else (left, right)
                ids[tail, i], ids[tail, j] = ids[tail, j], ids[tail, i]
            try:
                check_draft_switch(mixed, first, second)
            except AssertionError as error:
                assert error.args[0] == ('draft replay', phase, 22, 'ids', left,
                                         hex(22 + right), hex(22 + left))
            else:
                raise AssertionError(('accepted swapped tied experts', tails, left, right))
            faults += 1
    # A damaged prefix can be reproduced in both B runs. Locate the
    # earliest differing bit against A, even if the top token agrees.
    bad_prefix = second.copy()
    bad_prefix['output'][12, 1] = -0.
    bad_prefix['block']['ids'][13, 9] = 21
    for stale, expected in (
            (first[:23], 'indistinguishable draft routes'),
            (first[1:24], ('unexpected pre-image draft difference', 0, 'ids', 0, '0x1', '0x0')),
            (bad_prefix, ('unexpected pre-image draft difference', 12, 'output', 1, '0x80000000', '0x0'))):
        try:
            check_draft_switch(np.concatenate([first, first, stale, stale]), first, stale)
        except AssertionError as error:
            assert error.args[0] == expected
        else:
            raise AssertionError('accepted stale draft reference')
        faults += 1
    # Repeat the same damage in both captures and their resets. A bitwise
    # replay alone cannot identify an invalid reference.
    for field in ('attention', 'logits', 'weights', 'routed', 'shared', 'hidden'):
        for phase, row, value in (
            ('new', 14, -0.), ('initial', 14, np.inf), ('new', 14, np.nan),
            ('initial', 13, np.nan), ('initial', 389, -np.inf), ('new', 22, np.inf),
        ):
            a = first.copy()
            b = a[:23].copy() if value == 0 else second.copy()
            target = a if phase == 'initial' else b
            values = target['block'][field][row]
            values[-1] = value
            if row < 14:
                b['block'][field][row, -1] = value
            expected = ('indistinguishable draft routes' if value == 0 else
                        ('nonfinite draft route', phase, row, field, len(values) - 1))
            try:
                check_draft_switch(np.concatenate([a, a, b, b]), a, b)
            except AssertionError as error:
                assert error.args[0] == expected
            else:
                raise AssertionError(('accepted invalid route', field, phase, value))
            faults += 1
    # Preserve the route sum while injecting a negative coefficient that
    # lies within the absolute comparison tolerance of zero. A later NaN
    # must not obscure the first invalid rank in the same row.
    for phase in ('initial', 'new'):
        a, b = first.copy(), second.copy()
        target = a if phase == 'initial' else b
        weights = target['block']['weights'][-1]
        weights[:] = [0., 0., .395, .395, .395, .395, .395, .395, .395, .395]
        check_draft_switch(np.concatenate([a, a, b, b]), a, b)
        weights[1] = -1e-5
        weights[2] += 1e-5
        if phase == 'initial':
            # A/A has no second image. Even identical reset rows and
            # an in-tolerance CPU comparison cannot excuse a negative weight.
            try:
                check_draft_switch(np.concatenate([a, a]), a)
            except AssertionError as error:
                assert error.args[0] == ('negative draft weight', 'initial', 389, 'weights', 1)
            else:
                raise AssertionError('accepted negative weight on EOS-only replay')
            faults += 1
        for tail in (weights[-1], np.nan):
            weights[-1] = tail
            try:
                check_draft_switch(np.concatenate([a, a, b, b]), a, b)
            except AssertionError as error:
                assert error.args[0] == ('negative draft weight', phase, len(target)-1, 'weights', 1)
            else:
                raise AssertionError(('accepted negative draft weight', phase))
            faults += 1
    # A zeroed or unnormalized row is invalid even when repeated in
    # both references and resets. Row sums precede downstream failures.
    for phase in ('initial', 'new'):
        a, b = first.copy(), second.copy()
        target = a if phase == 'initial' else b
        for pos, weight in ((14, .3161), (len(target)-1, 0.), (len(target)-1, .317)):
            saved = target[pos].copy()
            target['block']['weights'][pos] = weight
            target['block']['routed'][pos, 0] = np.nan
            try:
                check_draft_switch(np.concatenate([a, a, b, b]), a, b)
            except AssertionError as error:
                assert error.args[0] == ('draft weight sum', phase, pos, 10 * float(np.float32(weight)))
            else:
                raise AssertionError(('accepted invalid draft weight sum', phase, pos))
            target[pos] = saved
            faults += 1
    # A repeated expert can leave scores, weights and output unchanged.
    # Check both ends of the ID range and the last rank on each tail.
    for phase in ('initial', 'new'):
        a, b = first.copy(), second.copy()
        target = a if phase == 'initial' else b
        ids = target['block']['ids'][-1]
        ids[-1] = 511
        check_draft_switch(np.concatenate([a, a, b, b]), a, b)
        for rank, bad in ((0, -1), (9, 512), (1, ids[0]), (9, ids[1])):
            saved = ids[rank]
            ids[rank] = bad
            try:
                check_draft_switch(np.concatenate([a, a, b, b]), a, b)
            except AssertionError as error:
                assert error.args[0] == ('invalid draft expert', phase, len(target)-1, 'ids', rank)
            else:
                raise AssertionError(('accepted invalid expert', phase, rank, bad))
            ids[rank] = saved
            faults += 1
    # Identical output bits on both replays cannot validate a nonfinite
    # reference. A later route error must not hide an earlier output.
    for name, row, value in (('initial', 0, np.inf), ('initial', 389, -np.inf),
                             ('new', 14, -np.inf), ('new', 22, np.nan)):
        a, b = first.copy(), second.copy()
        target = a if name == 'initial' else b
        target['output'][row, 1] = value
        if row < 14:
            b['output'][row, 1] = value
        if row + 1 < len(target):
            target['block']['weights'][row + 1, 0] = np.nan
            if row + 1 < 14:
                b['block']['weights'][row + 1, 0] = np.nan
        try:
            check_draft_switch(np.concatenate([a, a, b, b]), a, b)
        except AssertionError as error:
            assert error.args[0] == ('nonfinite draft output', name, row, 1)
        else:
            raise AssertionError(('accepted invalid draft output', name, row))
        faults += 1
    # A shared nonfinite output precedes both a signed-zero mismatch in
    # the common prefix and a broken route where the image changes.
    a, b = first.copy(), second.copy()
    a['output'][12, 1] = b['output'][12, 1] = np.nan
    b['output'][13, 1] = -0.
    b['block']['logits'][14, 0] = np.inf
    for row, expected in (
            (12, ('nonfinite draft output', 'initial', 12, 1)),
            (13, ('unexpected pre-image draft difference', 13, 'output', 1, '0x80000000', '0x0')),
            (14, ('nonfinite draft route', 'new', 14, 'logits', 0))):
        try:
            check_draft_switch(np.concatenate([a, a, b, b]), a, b)
        except AssertionError as error:
            assert error.args[0] == expected
        else:
            raise AssertionError(('missed reference error', expected))
        a[row], b[row] = first[row], second[row]
        faults += 1
    check_draft_switch(np.concatenate([a, a, b, b]), a, b)
    # Both A runs precede the B rows in A/A/B/B replay order. A damaged
    # A tail must be reported before even the first invalid B route.
    for phase, tail in (('initial', 389), ('reset', 779)):
        b = second.copy()
        b['block']['logits'][14, 0] = np.inf
        mixed = np.concatenate([first, first, b, b])
        mixed['output'][tail, 1] = -0.
        for expected in (('draft replay', phase, 389, 'output', 1, '0x80000000', '0x0'),
                         ('nonfinite draft route', 'new', 14, 'logits', 0)):
            try:
                check_draft_switch(mixed, first, b)
            except AssertionError as error:
                assert error.args[0] == expected
            else:
                raise AssertionError(('missed mixed replay/reference errors', expected))
            mixed[tail] = first[-1]
            faults += 1
    # Replay both images with a stale route and downstream damage on
    # the same row. Clear each error in physical field order.
    b = second.copy()
    b[14] = first[14]
    b['block']['routed'][14, 0] = -0.
    b['output'][14, 1] = np.inf
    for field in ('attention', 'shared', 'hidden'):
        b['block'][field][14, 1] = np.nan
    for field, expected in (
            ('attention', ('nonfinite draft route', 'new', 14, 'attention', 1)),
            ('ids', 'indistinguishable draft routes'),
            ('shared', ('nonfinite draft route', 'new', 14, 'shared', 1)),
            ('hidden', ('nonfinite draft route', 'new', 14, 'hidden', 1)),
            ('output', ('nonfinite draft output', 'new', 14, 1))):
        try:
            check_draft_switch(np.concatenate([first, first, b, b]), first, b)
        except AssertionError as error:
            assert error.args[0] == expected, error.args[0]
        else:
            raise AssertionError(('missed simultaneous switch error', field))
        if field == 'output':
            b[field][14] = second[field][14]
        else:
            b['block'][field][14] = second['block'][field][14]
        faults += 1
    check_draft_switch(np.concatenate([first, first, b, b]), first, b)
    # A stale image-dependent route precedes either kind of poisoned
    # tail. Repair the switch alone to expose the original tail error.
    for field in ('logits', 'output'):
        b = second.copy()
        b[14] = first[14]
        b['block']['routed'][14, 0] = -0.
        values = b['block']['logits'] if field == 'logits' else b['output']
        values[-1, 1] = np.inf
        tail_error = (('nonfinite draft route', 'new', 22, 'logits', 1) if field == 'logits'
                      else ('nonfinite draft output', 'new', 22, 1))
        for expected in ('indistinguishable draft routes', tail_error):
            try:
                check_draft_switch(np.concatenate([first, first, b, b]), first, b)
            except AssertionError as error:
                assert error.args[0] == expected
            else:
                raise AssertionError(('missed stale switch or tail error', expected))
            b[14] = second[14]
            faults += 1
    # The last route of A precedes the first image-dependent route of B,
    # even if B fails at a lower row, field and column. Restore A
    # and verify that the independent B fault remains observable.
    a, b = first.copy(), second.copy()
    a['block']['routed'][389, 1] = -np.inf
    b['block']['logits'][14, 0] = np.nan
    for ref, location in ((a, ('initial', 389, 'routed', 1)), (first, ('new', 14, 'logits', 0))):
        try:
            check_draft_switch(np.concatenate([ref, ref, b, b]), ref, b)
        except AssertionError as error:
            assert error.args[0] == ('nonfinite draft route', *location)
        else:
            raise AssertionError(('missed invalid reference', location))
        faults += 1
    for phase in ('initial', 'new'):
        for tie in (False, True):
            a, b = first.copy(), second.copy()
            target = (a if phase == 'initial' else b)['block']
            target['logits'][-1, 0] = np.nan
            target['routed'][14, 1] = np.inf
            target['weights'][14 if tie else 15, 2:] = -np.inf
            location = ('weights', 2) if tie else ('routed', 1)
            try:
                check_draft_switch(np.concatenate([a, a, b, b]), a, b)
            except AssertionError as error:
                assert error.args[0] == ('nonfinite draft route', phase, 14, *location)
            else:
                raise AssertionError(('missed multiple route errors', phase, tie))
            faults += 1
    for phase, start, count in (('initial', 0, 390), ('reset', 390, 390),
                                ('new', 780, 23), ('new-reset', 803, 23)):
        # A tied expert swap preserves the scores. With simultaneous bit
        # errors the trace field order still precedes the column number.
        mixed = rows.copy()
        row = mixed[start + 22]
        row['block']['logits'][-1] = -0.
        row['block']['ids'][:2] = row['block']['ids'][1::-1].copy()
        row['output'][0] = -0.
        for field, col in (('logits', 511), ('ids', 0), ('output', 0)):
            expect_replay_error(mixed, phase, 22, field, col)
            if field != 'output':
                row['block'][field] = rows['block'][field][start + 22]
            faults += 1
        # A field-major scan would hide an earlier bad output behind a
        # later route error. At the same position the route comes first.
        for output_row, route_row in ((14, count - 1), (count - 1, 14), (14, 14)):
            mixed = rows.copy()
            mixed['output'][start + output_row, 1] = -2.
            ids = mixed['block']['ids'][start + route_row]
            ids[:2] = ids[1::-1].copy()
            location = (output_row, 'output', 1) if output_row < route_row else (route_row, 'ids', 0)
            expect_replay_error(mixed, phase, *location)
            faults += 1
        for field in (*block.names, 'output'):
            data = rows[field] if field == 'output' else rows['block'][field]
            row = 14 if field == 'ids' else count - 1
            bits = data[start + row].view('<u4')
            saved = bits.copy()
            if field == 'ids':
                bits[:2] = saved[1::-1]
            else:
                bits[-1] = 0x80000000
            try:
                check_draft_switch(rows, first, second)
            except AssertionError as error:
                detail = error.args[0]
                col = 0 if field == 'ids' else len(bits) - 1
                assert detail == ('draft replay', phase, row, field, col,
                                  hex(int(bits[col])), hex(int(saved[col])))
            else:
                raise AssertionError(('missed draft fault', phase, field))
            bits[:] = saved
            faults += 1
    for bad in (rows[:-1], np.concatenate([rows, rows[:1]])):
        try:
            check_draft_switch(bad, first, second)
        except AssertionError as error:
            assert error.args[0][0] == 'draft replay length'
        else:
            raise AssertionError('accepted wrong draft length')
        faults += 1
    print('PASS synthetic draft switch rows', len(rows), 'faults', faults)


def self_test():
    """Replay the EOS layouts without weights, CUDA or external trace files."""
    from unittest.mock import patch

    inherited = {'KESTREL_' + name: 'stale' for name in (
        'INTERRUPT_TRIALS', 'MIXER_TRACE', 'CONV_TRACE', 'DRAFT_TRACE', 'INDEXER12_TRACE',
        'INDEXER12_KEYS', 'INDEXER12_QUERIES', 'INDEXER12_SCALES', 'FP8_PROJECTION_TRACE')}
    with patch.dict(os.environ, inherited, KESTREL_FP8_KV='0'):
        clear_replay_traces()
        assert inherited.keys().isdisjoint(os.environ) and os.environ['KESTREL_FP8_KV'] == '0'

    # Row numbers distinguish causal histories. Negative IDs stand for
    # noncanonical staged rows. The second column exposes +0/-0 mismatches.
    def trace(ids):
        result = np.zeros((len(ids), 2), dtype='<f4')
        result[:, 0] = ids
        return result

    clean = trace(range(390))
    cases = (
        # A correction rewrites two rows. A bonus EOS writes neither.
        ('correction', 388, [388, 389, -1], 5, 388, 2),
        ('bonus', 388, [388, 389], 2, 390, 2),
        # A live draft can stop at EOS before its third proposal.
        ('first-reject', 388, [-1, -2], 3, 388, 0),
        ('first-reject', 388, [-1, -2, -3], 4, 388, 0),
        ('accepted', 389, [389, -1], 3, 389, 2),
    )
    faults = 0
    equal_length = {}
    for name, start, draft, writes, replay, keep in cases:
        retry = draft + list(range(replay, 390))
        history = list(range(start)) + draft  # initial discard
        attempts = [start]
        for stop in range(1, writes + 1):
            attempts.append(len(history))
            history.extend(retry[:stop])
        attempts.append(len(history))
        history.extend(retry)
        pair = np.stack([trace(history)] * 2)
        args = clean, pair.ravel(), start, len(draft), writes, replay, keep
        assert check_trace(*args).tobytes() == trace(draft).tobytes()
        # Poison the ordinary reference and every occurrence of that
        # row in both answers. Include the image, accepted and replay tails.
        for index, poison in ((14, np.nan), (388, np.inf), (389, -np.inf)):
            reference, damaged = clean.copy(), pair.copy()
            reference[index, 1] = poison
            damaged[:, np.asarray(history) == index, 1] = poison
            try:
                check_trace(reference, damaged.ravel(), *args[2:])
            except AssertionError as error:
                assert error.args[0] == ('nonfinite EOS reference', index, 1)
            else:
                raise AssertionError(('accepted nonfinite EOS reference', name, index))
            faults += 1
        if name == 'first-reject':
            # Change the last canonical row count in all three captures.
            # Interrupted trials only replay row 388, so they stay intact.
            for reference, both in ((clean[:-1], pair[:, :-1]),
                                    (trace(range(391)), np.stack([trace(history + [390])] * 2)),
                                    (clean[:, :0], pair[:, :, :0]),
                                    (clean.view('<u4'), pair.view('<u4'))):
                try:
                    check_trace(reference, both.ravel(), *args[2:])
                except AssertionError as error:
                    assert error.args[0] == ('EOS reference layout', reference.shape, reference.dtype)
                else:
                    raise AssertionError(('accepted malformed EOS reference', reference.shape))
                faults += 1
        if len(history) == 400:
            equal_length[name] = pair, args[2:]
        for incomplete in (pair.ravel()[:-1], pair.ravel()[:-clean.shape[1]]):
            try:
                check_trace(clean, incomplete, *args[2:])
            except AssertionError as error:
                assert error.args[0][0] == 'EOS element count'
            else:
                raise AssertionError('truncated trace accepted')
        # Only the second request changes, before any interrupted branch.
        pair[1, 7, 1] = -0.0
        try:
            check_trace(*args)
        except AssertionError as error:
            assert error.args[0] == ('EOS mismatch', 1, 'prefix', 7, 1, '0x80000000', '0x0')
        else:
            raise AssertionError('missing first prefix mismatch')
        pair[1, 7, 1] = 0.0

        def reject(request, row, phase=None):
            pair[request, row, 1] = -0.0
            try:
                check_trace(*args)
            except AssertionError as error:
                if phase:
                    assert error.args[0][:5] == ('EOS mismatch', 0, phase, start, 1)
            else:
                raise AssertionError(('missed EOS trace fault', name, len(draft), request, row))
            finally:
                pair[request, row, 1] = 0.0

        # Identical damage in both answers evades a reset-only comparison.
        for row in range(len(history)):
            for request in (0, 1, slice(None)):
                reject(request, row)
                faults += 1
        # Internally consistent retries, but a stale first row after reset.
        reject(1, attempts)
        faults += 1
        # Repeated off-history poison survives every equality check,
        # including the reset when both requests replay identical bits.
        if name == 'first-reject':
            # Both histories have a bad last replay row. Distinguish a
            # single final proposal error from a stale reset throughout.
            for repeated in (False, True):
                damaged = pair.copy()
                damaged[1, -1, 0] = -1.
                damaged[1, attempts if repeated else attempts[-1], 1] = -0.
                phase, pos = ('retry', start) if repeated else ('reset', attempts[-1])
                try:
                    check_trace(clean, damaged.ravel(), *args[2:])
                except AssertionError as error:
                    assert error.args[0] == ('EOS mismatch', 1, phase, pos, 1, '0x80000000', '0x0')
                else:
                    raise AssertionError(('missed stale reset proposal', repeated))
                faults += 1
            # A bad word on the first rejected row, repeated on every
            # attempt, must precede a retry difference on the next row.
            for request in (0, 1):
                damaged = pair.copy()
                repeated = np.asarray(history) == draft[0]
                damaged[request, repeated, 1] = np.inf
                damaged[request, start + 1, 1] = -0.
                for expected in (('nonfinite EOS proposal', request, start, 1),
                                 ('EOS mismatch', request, 'retry', start + 1, 1, '0x80000000', '0x0')):
                    try:
                        check_trace(clean, damaged.ravel(), *args[2:])
                    except AssertionError as error:
                        assert error.args[0] == expected
                    else:
                        raise AssertionError(('missed mixed discard errors', expected))
                    damaged[request, repeated, 1] = 0.
                    faults += 1
        for j, token in enumerate(draft):
            if token >= 0:
                continue
            for affected in ([0], [1], [0, 1]):
                for value in (np.nan, np.inf, -np.inf):
                    damaged = pair.copy()
                    for request in affected:
                        damaged[request, np.asarray(history) == token, 1] = value
                    try:
                        check_trace(clean, damaged.ravel(), *args[2:])
                    except AssertionError as error:
                        assert error.args[0] == ('nonfinite EOS proposal', affected[0], start + j, 1)
                    else:
                        raise AssertionError(('accepted nonfinite discard', name, token, affected))
                    faults += 1
        if keep:
            # Corrupt the same accepted row in every attempt in both runs.
            # Neither retry consistency nor reset consistency can detect it.
            reject(slice(None), attempts, 'accepted')
            faults += 1
            for j in range(min(keep, len(clean)-start)):
                final = attempts[-1] + j
                for affected in ([0], [1], [0, 1]):
                    damaged = pair.copy()
                    damaged[affected, final, 1] = -0.
                    try:
                        check_trace(clean, damaged.ravel(), *args[2:])
                    except AssertionError as error:
                        assert error.args[0] == ('EOS mismatch', affected[0], 'accepted', final,
                                                 1, '0x80000000', '0x0')
                    else:
                        raise AssertionError(('missed final accepted write', name, final, affected))
                    faults += 1

        # A new input can have identical IDs but different hidden states.
        # Its own pair is valid. Reusing the old second request is not.
        fresh, reference = pair.copy(), clean.copy()
        fresh[:, 14:, 1] = reference[14:, 1] = -0.0
        check_trace(reference, fresh.ravel(), *args[2:])
        fresh[1] = pair[1]
        try:
            check_trace(reference, fresh.ravel(), *args[2:])
        except AssertionError as error:
            assert error.args[0][:5] == ('EOS mismatch', 1, 'prefix', 14, 1)
        else:
            raise AssertionError(('stale EOS history accepted', name))
        faults += 1
        if replay < len(clean):
            # The first accepted writes, interrupted rewrites, and final
            # rewrites share IDs but occupy distinct physical trace rows.
            locations = [('accepted', start), ('accepted', start + 1)] if name == 'correction' else []
            # Exercise the rejected/accepted live paths with a stale draft
            # marker in the ID column, separate from the signed-zero sweep.
            col, stale_value = (1, -0.) if name == 'correction' else (0, -1.)
            for stop, offset in enumerate(attempts[1:-1], 1):
                locations.extend(('retry', offset + j) for j in range(len(draft), stop))
            locations.extend(('replay', attempts[-1] + j) for j in range(len(draft), len(retry)))
            for phase, row in locations:
                # A second fault in the reset request can be earlier in
                # its local history. Report the initial request first.
                probes = [(0, None), (1, None)]
                probes.extend((0, other) for _, other in locations if other != row)
                for request, reset_row in probes:
                    damaged = pair.copy()
                    damaged[request, row, col] = stale_value
                    if reset_row is not None:
                        damaged[1, reset_row, 1] = -0.0
                    actual_bits = hex(int(damaged.view('<u4')[request, row, col]))
                    expected_bits = hex(int(pair.view('<u4')[request, row, col]))
                    try:
                        check_trace(clean, damaged.ravel(), *args[2:])
                    except AssertionError as error:
                        assert error.args[0] == ('EOS mismatch', request, phase, row, col,
                                                 actual_bits, expected_bits)
                    else:
                        raise AssertionError(('missed EOS write', name, request, phase, row, reset_row))
                    faults += 1
                if phase == 'retry':
                    # The interrupted and final writes can agree with
                    # each other while both disagree with the clean row.
                    final = attempts[-1] + len(draft) + history[row] - replay
                    assert history[final] == history[row]
                    for affected in ([0], [1], [0, 1]):
                        damaged = pair.copy()
                        damaged[affected, row, col] = damaged[affected, final, col] = stale_value
                        try:
                            check_trace(clean, damaged.ravel(), *args[2:])
                        except AssertionError as error:
                            assert error.args[0][:5] == ('EOS mismatch', affected[0], 'retry', row, col)
                        else:
                            raise AssertionError(('matching stale EOS writes', name, affected, row, final))
                        faults += 1
        if name == 'correction':
            # Corrupt both corrected tokens in one request. Physical
            # write order wins even when row 389 is retried before 388
            # is rewritten in a later trial.
            rewrites = [(phase, row) for phase, row in locations if phase != 'accepted']
            for (phase, a), (_, b) in combinations(rewrites, 2):
                if history[a] == history[b]:
                    continue
                for request in (0, 1):
                    damaged = pair.copy()
                    damaged[request, a, 1] = -0.
                    damaged[request, b, 0] = -1.
                    try:
                        check_trace(clean, damaged.ravel(), *args[2:])
                    except AssertionError as error:
                        assert error.args[0] == ('EOS mismatch', request, phase, a, 1, '0x80000000', '0x0')
                    else:
                        raise AssertionError(('missed two corrupt correction writes', request, a, b))
                    faults += 1
                # Cross both faults into the reset, swapping the damaged
                # columns. Repair only the initial request and require the
                # reset's own first differing word to become visible.
                crossed = pair.copy()
                crossed[0, a, 1] = crossed[1, b, 1] = -0.
                crossed[0, b, 0] = crossed[1, a, 0] = -1.
                for request, column in ((0, 1), (1, 0)):
                    got = hex(int(crossed.view('<u4')[request, a, column]))
                    ref = hex(int(pair.view('<u4')[request, a, column]))
                    try:
                        check_trace(clean, crossed.ravel(), *args[2:])
                    except AssertionError as error:
                        assert error.args[0] == ('EOS mismatch', request, phase, a, column, got, ref)
                    else:
                        raise AssertionError(('missed crossed EOS rewrites', request, a, b))
                    crossed[request] = pair[request]
                    faults += 1
                check_trace(clean, crossed.ravel(), *args[2:])
            # Change only the last canonical input. All visual prefix
            # words still match, so a stale reset first differs in the
            # accepted span. Include every interrupted rewrite of row 389.
            tail = clean.copy()
            tail[389, 1] = 1.
            switched = pair.copy()
            switched[:, np.asarray(history) == 389, 1] = 1.
            check_trace(tail, switched.ravel(), *args[2:])
            for request in (0, 1):
                stale = switched.copy()
                stale[request] = pair[request]
                try:
                    check_trace(tail, stale.ravel(), *args[2:])
                except AssertionError as error:
                    assert error.args[0][:5] == ('EOS mismatch', request, 'accepted', 389, 1)
                else:
                    raise AssertionError(('stale correction accepted', request))
                faults += 1

    # The two live layouts have identical physical lengths and the same final
    # answer. Substituting either request must fail before the reset check.
    for name, other, phase in [('accepted', 'first-reject', 'prefix'),
                               ('first-reject', 'accepted', 'retry')]:
        pair, layout = equal_length[name]
        for request in (0, 1):
            mixed = pair.copy()
            mixed[request] = equal_length[other][0][request]
            try:
                check_trace(clean, mixed.ravel(), *layout)
            except AssertionError as error:
                assert error.args[0][:5] == ('EOS mismatch', request, phase, 388, 0)
            else:
                raise AssertionError(('mixed EOS traces accepted', name, request))
            faults += 1
    print('PASS EOS synthetic layouts', len(cases), 'trace faults', faults)
    score_test()
    switch_input_test()
    switch_test()


def gpu_reference(root, mode, **arrays):
    from text_recovery import drain
    from time import monotonic

    drain()
    start = monotonic()
    with tempfile.TemporaryDirectory(prefix='l4-') as tmp:
        for key, data in arrays.items():
            np.save(Path(tmp) / key, data, allow_pickle=False)
        subprocess.run([os.environ['KESTREL_L4_PYTHON'], '-B', '-s',
                        Path(__file__).with_name('l4_mtp.py'), mode, root, tmp], check=True)
    drain()
    print('PASS GPU reference including staging', mode, monotonic() - start, flush=True)


def draft_scores(exe, root, seq, ids, trace):
    from mtp_input import reader
    from mtp_moe import verify_long_draft
    from mtp_recursive import RECORD, check_reference, recursive_rows
    from text_recovery import drain

    tokens = seq[1:] + [ids[-1]]
    states = trace[:, 247*3072:248*3072]
    rows = [struct.pack('<II', i, token) + states[i].tobytes() for i, token in enumerate(tokens)]
    payload = b''.join(rows)
    identity = hashlib.sha256(payload).hexdigest()
    assert identity == '61373ad9a49773a5e8d1510b5f333a461bdc64535409d0cbad576345b10125e2', identity

    def run(data, count):
        drain()
        return capture_draft_rows(exe, root, data, count, RECORD)

    # EVD-087 predates the wider draft expert path in 021b8bd. Validate
    # every score independently before checking the exact 33eb81f trace.
    pin = '5d574323d1c44d50a1cc133f6b7c284a10bcc41a16a86e3b3bee719f527e5cc6'
    if 'KESTREL_L4_PYTHON' in os.environ:
        from vision_project import digest
        reader(root)  # retain the independent MTP metadata and layout checks
        check_long_inputs(payload, tokens, states)
        fresh = run(payload, len(tokens))
        check_draft_switch(run(payload * 2, len(tokens) * 2), fresh)
        assert digest(fresh['output']) == pin
    else:
        fresh = verify_long_draft(root, reader(root), tokens, states, payload, run,
                                  expected_digest=pin)
    single = fresh['output']
    # At 388 the target already predicts EOS, so the policy loop never
    # asks for a draft there. Rebuild both earlier windows recursively.
    assert single[385:389].argmax(1).tolist() == [1724, 1732, 1063, 2]
    windows = []
    anchors = [386, 387]
    for p in anchors:
        payload = b''.join(row + struct.pack('<I', 3 if i == p else 1)
                           for i, row in enumerate(rows[:p+1]))
        drain()
        windows.append(recursive_window(recursive_rows(exe, root, payload, p+3), fresh, p))
    drain()
    if 'KESTREL_L4_PYTHON' in os.environ:
        gpu_reference(root, 'draft', tokens=tokens, states=states, fresh=fresh,
                      windows=np.stack(windows))
    else:
        check_reference(root, tokens, states, np.stack(windows), anchors)
    scores, terminal = (w['output'] for w in windows)
    # LiveDraft stops proposing at the first EOS, even on a rejected path.
    proposed = scores.argmax(1).tolist()
    end = proposed.index(2)+1 if 2 in proposed else 3
    return terminal[:2], scores[:end], single[385:386].copy()


def audit(exe, pixels, root, tmp):
    from PIL import Image
    from mtp_recursive import switched_run
    from text_recovery import drain
    from vision_answer import run, verify
    from vision_history import COLORS, audit as histories
    from vision_history_rows import audit as projections
    from vision_project import digest

    picture = tmp / 'image.png'
    Image.new('RGB', (28, 28), COLORS['A']).save(picture)
    parts = ['text:aab', 'png:' + str(picture)]
    prompt = histories(root)['A', None][:19]
    clean = run(exe, root, tmp / 'answer', parts, prompt, 373)
    seq, ids, trace = clean
    assert len(seq) == 390 and len(ids) == 372 and ids[-4:] == [1724, 4360, 1063, 2]
    assert digest(trace) == 'cc08f3cc5b9a5d10f7e85a8d36cc7e002406ac49aafbd75972e627667c999356'
    np.testing.assert_array_equal(trace[18:, -262144:].argmax(1), ids)
    if 'KESTREL_L4_PYTHON' in os.environ:
        vectors = projections(pixels, root)
        gpu_reference(root, 'target', tokens=seq, ids=ids, trace=trace, image=vectors['A'])
        terminal, recursive, earlier = draft_scores(exe, root, seq, ids, trace)
    else:
        terminal, recursive, earlier = draft_scores(exe, root, seq, ids, trace)
        vectors = projections(pixels, root)
        verify(root, vectors, [(clean, 'A')])

    # Controlled proposals contain ordinary v15 IDs only. Never inject a
    # control token through the recorded-proposal CLI. The accepted EOS must
    # actually come from the live draft head.
    cases = [
        # name, anchor, requested depth, proposals, accepted, writes, replay, live scores
        ('correction', 368, 3, [4360, 1063, 1073], 2, 5, 388, None),
        ('bonus', 368, 2, [4360, 1063], 2, 2, 390, None),
        ('first-reject', 368, 3, recursive.argmax(1).tolist(), 0, len(recursive)+1, 388, recursive),
        ('accepted', 369, 2, [1063, 2], 2, 3, 389, terminal),
    ]
    references = {}
    for name, anchor, cap, draft, keep, writes, replay, scores in cases:
        policy = f'at={anchor}'
        if scores is not None:
            observed = scores.argmax(1).tolist()
            assert observed == draft, ('missing live branch', name, observed, draft)
        source = 'live' if scores is not None else ','.join(map(str, draft))
        start = len(prompt) + anchor + 1
        # Close each trace before the next case. The scratch requirement
        # stays bounded by the baseline and one pair of reset histories.
        with tempfile.TemporaryDirectory(dir=tmp) as directory:
            path, score = Path(directory)/'steps', Path(directory)/'scores'
            env = dict(os.environ, KESTREL_STEP_TRACE=str(path), KESTREL_INTERRUPT_TRIALS='indexed')
            if scores is not None:
                env['KESTREL_DRAFT_TRACE'] = str(score)
            cmd = [exe, '--image-policy', '373', root, policy, str(cap), source, *parts,
                   'reset', *parts]
            drain()
            result = capture_policy(cmd, env)
            drain()
            assert result.stdout == (' '.join(map(str, ids)) + '\n') * 2
            check_interrupted(result.stderr, anchor, len(draft), keep, writes,
                              live=scores is not None, trailing=int(name == 'first-reject'))
            if scores is not None:
                # Each discarded, interrupted and final trial proposes afresh.
                with score.open('rb') as src:
                    check_live_retry_scores(src, scores, len(draft), writes)
            actual = np.memmap(path, '<f4', 'r')
            staged = check_trace(trace, actual, start, len(draft), writes, replay, keep).copy()
            del actual
            assert np.isfinite(staged).all()
            common = min(keep, len(trace)-start)
            if common < len(draft):
                branch = np.vstack([trace[:start], staged])
                best = int(branch[-1, -262144:].argmax())
                if 'KESTREL_L4_PYTHON' in os.environ:
                    gpu_reference(root, 'target', tokens=seq[:start]+draft, ids=[best],
                                  trace=branch, image=vectors['A'])
                else:
                    verify(root, vectors, [((seq[:start]+draft, [best], branch), 'A')])
                del branch
            if scores is not None:
                # Use the verified branch, not the new retry, as the oracle.
                # All depths reject 1732 at 368. At 369 a single hit on
                # 1063 predicts a bonus EOS without a rewind. Accepting
                # [1063, EOS] instead rewinds and replays only 1063.
                assert len(scores) >= 2 and replay == start
                for depth in (1, 2, 3):
                    rows = trace
                    if not keep or depth >= 2:
                        rows = [*trace[:start], *staged[:depth], *trace[replay:]]
                    references[anchor, depth] = anchor, min(keep, depth), start, rows, scores[:depth]
            print('PASS EOS', name, 'draft', draft, 'interruptions', writes,
                  'reset=bitwise', 'staged', digest(staged), flush=True)

    # At 372, the last prediction fills the output budget. A two-step
    # window at 369 would incorrectly reserve that prediction as an input.
    # At 374 both anchors can request three steps. The independent draft
    # at 369 stops at [1063, EOS] for both limits. Check each source
    # request separately from its score rows, including the cancelled one.
    for count, depth in [(373, 1), (373, 2), (372, 1), (374, 2), (374, 3)]:
        command = [exe, '--image-policy', str(count), root]
        for a, b in [(368, 369), (369, 368)]:
            first, second = references[a, depth], references[b, depth]
            proposals = tuple(ref[4].argmax(1).tolist() for ref in (first, second))
            drain()
            offsets = switched_run(command, parts, parts, tmp, ids, first, second, depth=depth,
                                   proposals=proposals if depth == 3 else None)
            drain()
            print('PASS EOS switch', offsets, 'depth', depth, 'target and draft bitwise',
                  'limit', count, 'proposed', [len(p) for p in proposals], flush=True)

    # Stop one output before EOS. 1063 is now the unconsumed prediction,
    # so remove exactly its input row from both verified histories. At 367
    # the draft hits 1724 and the target adds 4360. At 368 it corrects 1732.
    anchor, keep, start, rows, scores = references[368, 1]
    hit = (367, 1, len(prompt) + 368, trace[:-1], earlier)
    miss = (anchor, keep, start, rows[:-1], scores)
    command = [exe, '--image-policy', '371', root]
    for first, second in [(hit, miss), (miss, hit)]:
        drain()
        offsets = switched_run(command, parts, parts, tmp, ids[:-1], first, second, depth=1)
        drain()
        print('PASS length switch', offsets, 'limit 371 final 1063 target and draft bitwise',
              flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
        sys.exit(0)
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix')
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('assertions are required')
    clear_replay_traces()
    with tempfile.TemporaryDirectory() as tmp:
        audit(args.prefix, args.pixels, args.checkpoint, Path(tmp))
