"""Short resident FP8 KV diagnostic. No long-context or quality sign-off."""
import argparse
import json
import math
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from resident import GREEDY, STEP, check, check_short_output, resident_environment


IDS = tuple(map(int, GREEDY.split()))
CAPACITY = 9  # pinned six-ID prompt and three feedback tokens
MARKER = b'resident_kv format=e4m3 scale=fp32 path=short capacity=9 pages=1 bytes=83712\n'
LAYOUT = b'resident_ready tensors=60861 bytes=63283852200 '
# The pinned Nano trace has three residual streams at embedding and after
# each of stages 0..4. Only stage 5 and later can observe the KV switch.
PRE_KV = 6 * 3 * 3072
# Baseline without the double KV history, one projection row per attention
# layer, ShortKvScratch, acceptance flag, one aligned data page and page table.
WORKSPACE = 69_648_416 + 32_768 + 16_448 + 4 + 83_456 + 256
# SelectedKvScratch keeps mapped rows disjoint from the ranking in ShortKvScratch.
SELECTED_WORKSPACE = WORKSPACE + 16_448 + 2048 * 4 + 4
PROJECTION_SLOT_BYTES = 3716 * 4
PROJECTION_ROW_BYTES = 8 * PROJECTION_SLOT_BYTES


def compare_index_row(left, right, row, words, *, before=None, embedding=None):
    expected_length = 4 * words
    if (len(left) != expected_length or len(right) != expected_length or
            (before is not None and len(before) != expected_length)):
        raise ValueError(f"incomplete index trace row {row}")
    identical = left == right
    reset_changed = before is not None and before != left
    # Both traces can embed the same wrong token. Compare that first
    # checkpoint divergence in word order with the trace and reset checks.
    shared = (embedding_difference(embedding, left, f'index embedding mismatch row={row}')
              if embedding is not None else None)
    for index, (value,) in enumerate(struct.iter_unpack("<f", left)):
        if not identical:
            offset = index * 4
            left_bits = struct.unpack_from("<I", left, offset)[0]
            right_bits = struct.unpack_from("<I", right, offset)[0]
            if left_bits != right_bits:
                raise ValueError(
                    f"index trace mismatch row={row} word={index} "
                    f"plain=0x{left_bits:08x} indexed=0x{right_bits:08x}"
                )
        # An identical NaN or infinity can precede a later bit mismatch.
        if not math.isfinite(value):
            bits = struct.unpack_from("<I", left, index * 4)[0]
            raise ValueError(f"nonfinite index trace row={row} word={index} bits=0x{bits:08x}")
        if reset_changed:
            previous = struct.unpack_from("<I", before, index * 4)[0]
            current = struct.unpack_from("<I", left, index * 4)[0]
            if previous != current:
                raise ValueError(f'index trace reset mismatch row {row} word={index} '
                                 f'before=0x{previous:08x} after=0x{current:08x}')
        if shared and index == shared[0]:
            raise ValueError(shared[1])
    return None


class IndexTraceSizeError(ValueError):
    def __init__(self, complete_rows):
        self.complete_rows = complete_rows
        super().__init__("trace file size mismatch")


def check_index_sources(plain, indexed, prompt, words, feedback):
    if any(type(value) is not int for value in (prompt, words, feedback)):
        raise ValueError("trace sizes must be integers")
    if prompt <= 0 or words <= 0 or feedback < 0:
        raise ValueError("invalid trace parameters")
    if prompt + feedback > 2048:
        raise ValueError("prompt and feedback exceed limit")

    try:
        plain_fd = plain.fileno()
        indexed_fd = indexed.fileno()
        if type(plain_fd) is not int or type(indexed_fd) is not int:
            raise ValueError("invalid file descriptor")
        if plain_fd < 0 or indexed_fd < 0:
            raise ValueError("invalid file descriptor")
        plain_stat = os.fstat(plain_fd)
        indexed_stat = os.fstat(indexed_fd)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("invalid trace files") from exc

    regular_type = 0o100000
    file_type_mask = 0o170000
    if plain_stat.st_mode & file_type_mask != regular_type:
        raise ValueError("plain trace is not a regular file")
    if indexed_stat.st_mode & file_type_mask != regular_type:
        raise ValueError("indexed trace is not a regular file")

    if plain_stat.st_dev == indexed_stat.st_dev and plain_stat.st_ino == indexed_stat.st_ino:
        raise ValueError("plain and indexed traces alias the same file")

    expected_size = (2 * prompt + feedback) * words * 4
    if plain_stat.st_size != expected_size or indexed_stat.st_size != expected_size:
        paired = min(plain_stat.st_size, indexed_stat.st_size, expected_size)
        raise IndexTraceSizeError(paired // (words * 4))

    return None


class ProjectionResetMismatch(ValueError):
    def __init__(self, token, slot, word):
        self.slot = slot
        super().__init__(f"projection reset mismatch token={token} slot={slot} word={word}")


class ProjectionSizeError(ValueError):
    def __init__(self, actual, expected):
        self.row, offset = divmod(actual, PROJECTION_ROW_BYTES)
        self.slot = offset // PROJECTION_SLOT_BYTES
        super().__init__(f"projection trace bytes={actual} expected={expected}")


class NonfiniteProjection(ValueError):
    def __init__(self, row, offset, bits):
        self.slot, within = divmod(offset, PROJECTION_SLOT_BYTES)
        super().__init__(f'nonfinite projection row={row} slot={self.slot} '
                         f'word={within // 4} bits=0x{bits:08x}')


def check_projection_finite(raw, row):
    # The writer accepts finite values only. Check complete slots in the
    # capture before a downstream discrepancy can abort the weight replay.
    start = row * PROJECTION_ROW_BYTES
    end = min(start + PROJECTION_ROW_BYTES, len(raw) - len(raw) % PROJECTION_SLOT_BYTES)
    for word, (value,) in enumerate(struct.iter_unpack('<f', memoryview(raw)[start:end])):
        if not math.isfinite(value):
            bits, = struct.unpack_from('<I', raw, start + 4 * word)
            raise NonfiniteProjection(row, 4 * word, bits)


def check_projection_reset(raw, lengths, *, token=None, defer_tail=False):
    if type(raw) is not bytes or type(lengths) is not tuple or len(lengths) != 2:
        raise ValueError
    l0, l1 = lengths
    if type(l0) is not int or type(l1) is not int or not (1 <= l0 <= 9 and 1 <= l1 <= 9):
        raise ValueError
    bytes_per_token = PROJECTION_ROW_BYTES
    second_start = l0 * bytes_per_token
    expected = (l0 + l1) * bytes_per_token
    start, end = 0, min(l0, l1) * bytes_per_token
    if token is not None:
        if type(token) is not int or not 0 <= token < min(l0, l1):
            raise ValueError
        start, end = token * bytes_per_token, (token + 1) * bytes_per_token
    # Compare whole slots in both copies, even if the final slot of
    # this token is incomplete. Never compare a partial slot.
    available = max(0, len(raw) - second_start)
    complete = available - available % PROJECTION_SLOT_BYTES
    end = min(end, complete)
    first = raw[start:end]
    second = raw[second_start + start:second_start + end]
    if first == second:
        if len(raw) != expected and (not defer_tail or token is None or
                                     (token + 1) * bytes_per_token > complete):
            raise ProjectionSizeError(len(raw), expected)
        return None
    for offset, (left_byte, right_byte) in enumerate(zip(first, second), start):
        if left_byte != right_byte:
            token, remainder = divmod(offset, bytes_per_token)
            slot, word_offset = divmod(remainder, PROJECTION_SLOT_BYTES)
            word = word_offset // 4
            raise ProjectionResetMismatch(token, slot, word)
    raise ValueError


def strip_selected_counts(stderr, rows):
    if type(stderr) is not bytes or type(rows) is not int or not (1 <= rows <= 4096):
        raise ValueError
    calls = rows * 8
    line = (
        b"resident_selected rows "
        + str(rows).encode("ascii")
        + b" calls "
        + str(calls).encode("ascii")
        + b"\n"
    )
    if not stderr.endswith(line):
        raise ValueError
    prefix = stderr[:-len(line)]
    if prefix and not prefix.endswith(b"\n"):
        raise ValueError
    if b"resident_selected" in prefix:
        raise ValueError
    return prefix


def rank_scores(lengths):
    if type(lengths) is not tuple or not lengths:
        raise ValueError("invalid argument")
    scores = 0
    for n in lengths:
        if type(n) is not int or n < 1 or n > 2048:
            raise ValueError("invalid argument")
        scores += 8 * (n * (n + 1) // 2)
    return scores


def strip_index_ranks(stderr, lengths):
    if type(stderr) is not bytes:
        raise ValueError("invalid argument")
    scores = rank_scores(lengths)
    line = ("resident_index_ranked rows %d scores %d\n" % (sum(lengths), scores)).encode("ascii")
    if not stderr.endswith(line):
        raise ValueError("invalid receipt")
    prefix = stderr[:-len(line)]
    if prefix and prefix[-1] != 10:
        raise ValueError("invalid receipt")
    if b"resident_index_ranked" in prefix:
        raise ValueError("invalid receipt")
    return prefix


def strip_index_counts(stderr, rows):
    if type(stderr) is not bytes or type(rows) is not int or rows <= 0:
        raise ValueError
    value = str(rows).encode("ascii")
    prefix, marker, data = stderr.rpartition(b"resident_index_keys rows ")
    if not marker or (prefix and not prefix.endswith(b"\n")):
        raise ValueError("missing resident_index_keys record")
    if b"resident_index_keys" in prefix:
        raise ValueError("duplicate resident_index_keys record")
    line, lf, tail = data.partition(b"\n")
    counts = line.split(b" ", 8)
    for slot in range(8):
        if slot >= len(counts) or counts[slot] != value:
            got = repr(counts[slot][:24]) if slot < len(counts) else "missing"
            raise ValueError(f"resident_index_keys slot={slot} expected={rows} got={got}")
    if len(counts) != 8 or not lf or tail:
        raise ValueError("extra data or missing LF after resident_index_keys")
    return prefix


def check_run(output, err, expected, fp8, *, selected=False, lengths=None, ranked=False):
    if not fp8:
        if not err.startswith(LAYOUT):
            raise ValueError(f'unpaired resident layout: {err!r}')
        check(output, err, expected)
        return
    if not err.startswith(MARKER + LAYOUT):
        raise ValueError(f'missing FP8 dispatch: {err!r}')
    workspace = SELECTED_WORKSPACE if selected else WORKSPACE
    tail = check_short_output(output, err[len(MARKER):], expected, workspace,
                              f'FP8 output mismatch: {output!r}')
    if lengths is not None:
        check_short_counters(tail, lengths, ranked=ranked, selected=selected)
    elif tail:
        raise ValueError('unexpected FP8 diagnostics')


def step_prediction(row, prompt, ids):
    """The cancelled prompt emits once, then the reset prompt and feedback emit again."""
    if row == prompt - 1:
        return ids[0]
    if row >= 2 * prompt - 1:
        return ids[row - (2 * prompt - 1)]
    return None


def reset_difference(before, after, label):
    if before == after:
        return
    if len(before) != len(after):
        raise ValueError(f'{label} incomplete row')
    # Compare FP32 bits, including signed zero, only on the failure path.
    for word, ((a,), (b,)) in enumerate(zip(struct.iter_unpack('<I', before),
                                            struct.iter_unpack('<I', after))):
        if a != b:
            return word, f'{label} word={word} before=0x{a:08x} after=0x{b:08x}'


def embedding_difference(vector, raw, label):
    # Both traces may have embedded the same wrong token. The three initial
    # residual streams must independently match its checkpoint vector.
    for stream in range(3):
        offset = stream * 3072 * 4
        error = reset_difference(vector, raw[offset:offset + 3072 * 4], f'{label} stream={stream}')
        if error:
            return stream * 3072 + error[0], error[1]


def compare(base, trial, prompt, *, hidden=248 * 3072, vocab=262144, ids=IDS,
            pre_kv=PRE_KV, emit=print, embeddings=None):
    """Rows are prompt before cancel, then prompt and feedback after reset."""
    rows = 2 * prompt + len(ids) - 1
    stride = 4 * (hidden + vocab)
    if embeddings is not None and (len(embeddings) != rows or not 3 * 3072 <= pre_kv <= hidden
                                   or any(len(e) != 3072 * 4 for e in embeddings)):
        raise ValueError('invalid base embedding geometry')
    mismatch = None

    def diagnostic(reason):
        return reason if mismatch is None else f'{mismatch}\n{reason}'

    hidden_changed = False
    # A damaged tail must not mask a prior divergence. Only compare complete
    # paired rows, then reject any missing or surplus bytes in either trace.
    for row in range(min(rows, len(base) // stride, len(trial) // stride)):
        start = row * stride
        # A later base change must not hide an earlier FP8 reset error.
        # On a tie keep the base diagnostic, including any prior failure.
        if prompt <= row < 2 * prompt:
            pos = start - prompt * stride
            earliest = None
            for mode, raw in (('base', base), ('fp8', trial)):
                error = reset_difference(raw[pos:pos + stride], raw[start:start + stride],
                                         f'{mode} reset mismatch at position {row - prompt}')
                if error and (earliest is None or error[0] < earliest[0]):
                    earliest = error
            if earliest:
                raise ValueError(diagnostic(earliest[1]))
        # A stale checkpoint embedding must not mask an earlier trial
        # divergence in the same row. On a tie keep the base diagnostic.
        embedding_error = None
        if embeddings is not None:
            embedding_error = embedding_difference(embeddings[row], base[start:start + 3 * 3072 * 4],
                                                   f'base embedding mismatch row={row}')
        off = struct.iter_unpack('<f', base[start:start + stride])
        on = struct.iter_unpack('<f', trial[start:start + stride])
        first = None
        peak = [0., 0.]
        peak_at = [None, None]
        top = [None, None]
        best = [-math.inf, -math.inf]
        for col, ((a,), (b,)) in enumerate(zip(off, on)):
            if embedding_error and col == embedding_error[0]:
                raise ValueError(diagnostic(embedding_error[1]))
            if not math.isfinite(a) or not math.isfinite(b):
                raise ValueError(diagnostic(f'nonfinite row={row} col={col} base={a} fp8={b}'))
            # Preserve a signed-zero change in the first divergence, including
            # the shared embedding and stages before the KV switch.
            if first is None and (a != b or (a == 0 and math.copysign(1., a) != math.copysign(1., b))):
                first = (col, a, b)
                if col < pre_kv and mismatch is None:
                    mismatch = f'pre-KV mismatch row={row} first_diff={first}'
            delta = abs(a - b)
            logits = col >= hidden
            if delta > peak[logits]:
                peak[logits], peak_at[logits] = delta, col
            if logits:
                for j, value in enumerate((a, b)):
                    if value > best[j]:
                        top[j], best[j] = col - hidden, value
        # Do not hide sub-Top-1 errors behind an arbitrary tolerance. Record
        # the first changed value and both maxima even on matching predictions.
        emit(f'row={row} first_diff={first} hidden_max_abs={peak[0]} col={peak_at[0]} '
             f'logits_max_abs={peak[1]} col={peak_at[1]} top1={top}')
        hidden_changed |= peak[0] > 0
        expected = step_prediction(row, prompt, ids)
        if mismatch is None and (top[0] != top[1] or (expected is not None and top[0] != expected)):
            mismatch = f'Top-1 mismatch row={row} top1={top} expected={expected}'
    for mode, raw in (('base', base), ('fp8', trial)):
        if len(raw) != rows * stride:
            raise ValueError(diagnostic(f'{mode} trace bytes={len(raw)} expected={rows * stride}'))
    if mismatch is not None:
        raise ValueError(mismatch)
    if not hidden_changed:
        raise ValueError('inconclusive: no observable KV effect in hidden trace')


def compare_index_traces(plain, indexed, prompt, *, words=248 * 3072 + 262144,
                         feedback=len(IDS) - 1, ids=IDS, vocab=262144, embeddings=None,
                         projections=None, pattern=None):
    stride = words * 4
    rows = 2 * prompt + feedback
    with plain.open('rb') as a, indexed.open('rb') as b:
        # Only size errors permit a prefix comparison. Invalid geometry,
        # non-regular or aliased inputs still fail before the first read.
        size_error = None
        try:
            check_index_sources(a, b, prompt, words, feedback)
        except IndexTraceSizeError as exc:
            size_error = exc
        if len(ids) != feedback + 1 or not 0 < vocab <= words:
            raise ValueError('invalid index prediction geometry')
        if embeddings is not None and (len(embeddings) != rows or words - vocab < 3 * 3072
                                       or any(len(e) != 3072 * 4 for e in embeddings)):
            raise ValueError('invalid index embedding geometry')
        projection_error = None
        expected_bytes = rows * PROJECTION_ROW_BYTES
        if projections is not None and len(projections) != expected_bytes:
            projection_error = ProjectionSizeError(len(projections), expected_bytes)
        for i in range(rows if size_error is None else size_error.complete_rows):
            left, right = a.read(stride), b.read(stride)
            before = None
            if prompt <= i < 2 * prompt:
                a.seek(-stride * (prompt + 1), os.SEEK_CUR)
                before = a.read(stride)
                a.seek(stride * prompt, os.SEEK_CUR)
            embedding = embeddings[i] if embeddings is not None else None
            # An attention projection precedes its stage's residual write,
            # as well as all later stages, the final norm and the logits.
            if projections is not None:
                try:
                    # Delay projection length errors until the first incomplete
                    # row, or until after all feedback for trailing data.
                    if before is not None:
                        # A bit-identical replay of a checked row is finite.
                        check_projection_reset(projections, (prompt, prompt + feedback),
                                               token=i - prompt, defer_tail=True)
                    else:
                        check_projection_finite(projections, i)
                        if projection_error is not None and i == projection_error.row:
                            raise projection_error
                except (ProjectionSizeError, ProjectionResetMismatch, NonfiniteProjection) as error:
                    prefix = words - vocab
                    if pattern is not None:
                        layers = [j for j, kind in enumerate(pattern) if kind == '*']
                        if len(layers) != 8:
                            raise ValueError('indexer layer count') from error
                        layer = layers[error.slot]
                        # Three embedding/residual streams, plus one shared
                        # expert vector per completed E stage (hybrid_forward).
                        prefix = (3 * (layer + 1) + pattern[:layer].count('E')) * 3072
                    end = 4 * prefix
                    compare_index_row(left[:end], right[:end], i, prefix,
                                      before=before[:end] if before is not None else None, embedding=embedding)
                    if pattern is not None and isinstance(error, NonfiniteProjection):
                        raise ValueError(f'{error} layer={layer}') from error
                    raise
            compare_index_row(left, right, i, words, before=before, embedding=embedding)
            expected = step_prediction(i, prompt, ids)
            if expected is not None:
                # Both traces are bit-identical. The producer's max_element
                # selects the lowest token ID on an FP32 tie.
                logits = struct.iter_unpack('<f', memoryview(left)[-4 * vocab:])
                top, _ = max(enumerate(logits), key=lambda item: item[1][0])
                if top != expected:
                    raise ValueError(f'index prediction mismatch row={i} top1={top} expected={expected}')
        if size_error is not None:
            raise size_error
        if projection_error is not None:
            raise projection_error
        if a.read(1) or b.read(1):
            raise ValueError('extra index trace bytes')


def checked_index_report(stderr, rows):
    if type(stderr) is not bytes or type(rows) is not int or rows <= 0:
        raise ValueError
    prefix, marker, rest = stderr.partition(b'resident_index_verified')
    if not marker or b'resident_index_keys' in prefix or (prefix and not prefix.endswith(b'\n')):
        raise ValueError('ambiguous resident index readback')
    line, lf, keys = rest.partition(b'\n')
    if line != f' rows {rows}'.encode('ascii') or not lf:
        raise ValueError(f'resident_index_verified expected rows={rows} got={line[:48]!r}')
    if strip_index_counts(keys, rows):
        raise ValueError('unexpected data before resident_index_keys')
    return prefix


def check_short_counters(tail, lengths, *, ranked, selected):
    # prefix.cu publishes counters in this order. A truncated key record
    # must not mask an earlier wrong attention count or reset score.
    rows = sum(lengths)
    if selected:
        line, lf, tail = tail.partition(b'\n')
        try:
            strip_selected_counts(line + lf, rows)
        except ValueError as exc:
            raise ValueError(f'resident_selected expected rows={rows} calls={8 * rows} '
                             f'got={line[:64]!r}') from exc
    if ranked:
        line, lf, tail = tail.partition(b'\n')
        try:
            strip_index_ranks(line + lf, lengths)
        except ValueError as exc:
            scores = rank_scores(lengths)
            raise ValueError(f'resident_index_ranked expected rows={rows} scores={scores} '
                             f'got={line[:64]!r}') from exc
    if checked_index_report(tail, rows):
        raise ValueError('unexpected data before resident_index_verified')


def gpu(exe, root, index_keys=False, index_rank=False, projections=None, *, selected=False):
    from prefix import unpack
    from text_logits import arguments, output_weights
    from text_recovery import fixture, drain

    prompt, _ = fixture(root)
    if len(prompt) + len(IDS) - 1 != CAPACITY:
        raise ValueError('unexpected prompt geometry')
    env = resident_environment(os.environ)

    def embeddings():
        table = output_weights(root)['tok_embeddings.weight']
        return [unpack(table[token]).astype('<f4').tobytes()
                for token in (*prompt, *prompt, *IDS[:-1])]

    def run(mode, settings, data=None):
        drain()
        cmd = [exe, mode, '4', root, *arguments([prompt, prompt])]
        return subprocess.run(cmd, env=settings, input=data, timeout=600, capture_output=True)

    for mode, flag, reason in [
        ('--resident-greedy', '2', b'KESTREL_FP8_KV must be 0 or 1\n'),
        ('--greedy', '1', b'KESTREL_FP8_KV requires --resident-greedy or --resident-step\n'),
    ]:
        bad = run(mode, dict(env, KESTREL_FP8_KV=flag))
        if bad.returncode != 1 or bad.stdout or bad.stderr != reason:
            raise ValueError(f'invalid switch not rejected: {bad!r}')

    if selected:
        index_rank = True
        for flag, reason in [('2', b'KESTREL_FP8_SELECTED must be 0 or 1\n'),
                             ('1', b'KESTREL_FP8_SELECTED requires KESTREL_FP8_INDEX_RANK=1\n')]:
            bad = run('--resident-step', dict(env, KESTREL_FP8_SELECTED=flag))
            if bad.returncode != 1 or bad.stdout or bad.stderr != reason:
                raise ValueError(f'invalid selected attention switch not rejected: {bad!r}')
    if index_rank:
        if projections:
            bad = run('--resident-step', dict(env, KESTREL_FP8_PROJECTION_TRACE=''))
            if (bad.returncode != 1 or bad.stdout or
                    bad.stderr != b'projection trace requires ranking and a separate new path\n'):
                raise ValueError(f'invalid projection switch not rejected: {bad!r}')
        for flag, reason in [('2', b'KESTREL_FP8_INDEX_RANK must be 0 or 1\n'),
                             ('1', b'KESTREL_FP8_INDEX_RANK requires KESTREL_FP8_INDEX_CHECK=1\n')]:
            bad = run('--resident-step', dict(env, KESTREL_FP8_INDEX_RANK=flag))
            if bad.returncode != 1 or bad.stdout or bad.stderr != reason:
                raise ValueError(f'invalid ranking not rejected: {bad!r}')
    if index_keys or index_rank:
        for kv, flag, reason in [
            ('1', '2', b'KESTREL_FP8_INDEX_KEYS must be 0 or 1\n'),
            ('0', '1', b'KESTREL_FP8_INDEX_KEYS requires KESTREL_FP8_KV=1\n'),
        ]:
            bad = run('--resident-step', dict(env, KESTREL_FP8_KV=kv, KESTREL_FP8_INDEX_KEYS=flag))
            if bad.returncode != 1 or bad.stdout or bad.stderr != reason:
                raise ValueError(f'invalid index dispatch not rejected: {bad!r}')
        settings = dict(env, KESTREL_FP8_KV='1')
        for flag, reason in [
            ('2', b'KESTREL_FP8_INDEX_CHECK must be 0 or 1\n'),
            ('1', b'KESTREL_FP8_INDEX_CHECK requires KESTREL_FP8_INDEX_KEYS=1\n'),
        ]:
            bad = run('--resident-step', dict(settings, KESTREL_FP8_INDEX_CHECK=flag))
            if bad.returncode != 1 or bad.stdout or bad.stderr != reason:
                raise ValueError(f'invalid readback not rejected: {bad!r}')
        with tempfile.TemporaryDirectory() as td:
            plain, indexed = (Path(td) / name for name in ('plain', 'indexed'))
            for flag, path in [('0', plain), ('1', indexed)]:
                trace = {'KESTREL_FP8_PROJECTION_TRACE': str(projections)} if projections and flag == '1' else {}
                result = run('--resident-step', dict(settings, KESTREL_FP8_INDEX_KEYS=flag,
                             KESTREL_FP8_INDEX_CHECK=flag,
                             KESTREL_FP8_INDEX_RANK=flag if index_rank else '0',
                             KESTREL_FP8_SELECTED=flag if selected else '0',
                             KESTREL_STEP_TRACE=str(path), **trace), b'cancel\nnext\nnext\nnext\n')
                print(path.name, result.stderr, result.stdout, flush=True)
                result.check_returncode()
                if flag == '1':
                    # Record the first differing word before a changed output
                    # ID ends the probe and the temporary traces disappear.
                    raw = projections.read_bytes() if projections else None
                    pattern = (json.loads((root / 'params.json').read_bytes())['hybrid_layer_pattern']
                               if projections else None)
                    compare_index_traces(plain, indexed, len(prompt), embeddings=embeddings(),
                                         projections=raw, pattern=pattern)
                check_run(result.stdout, result.stderr, STEP, True, selected=selected and flag == '1',
                          lengths=(len(prompt), CAPACITY) if flag == '1' else None, ranked=index_rank)
            if projections:
                from resident_projections import verify_projections
                if 'KESTREL_L4_PYTHON' in os.environ:
                    subprocess.run([os.environ['KESTREL_L4_PYTHON'], '-B', '-s',
                                    Path(__file__).with_name('l4_gpu.py'), 'projection',
                                    root, projections], check=True)
                    verify_projections(root, raw[:3 * 8 * 3716 * 4], 3)
                else:
                    verify_projections(root, raw, len(prompt) + CAPACITY)
        result = run('--resident-greedy', dict(settings, KESTREL_FP8_INDEX_KEYS='1',
                                                KESTREL_FP8_INDEX_CHECK='1',
                                                KESTREL_FP8_SELECTED='1' if selected else '0',
                                                KESTREL_FP8_INDEX_RANK='1' if index_rank else '0'))
        print('indexed greedy', result.stderr, result.stdout, flush=True)
        result.check_returncode()
        check_run(result.stdout, result.stderr, GREEDY * 2, True, selected=selected,
                  lengths=(CAPACITY, CAPACITY), ranked=index_rank)
        print('PASS eight resident index writers, page readback, identical FP8 traces and reset')
        if index_rank:
            print('PASS resident DSA ranking step=528 greedy=720')
        if selected:
            print('PASS resident selected attention step=120 greedy=144')
        return

    with tempfile.TemporaryDirectory() as td:
        paths = [Path(td) / name for name in ('base', 'fp8')]
        for fp8, path in enumerate(paths):
            settings = dict(env, KESTREL_FP8_KV=str(fp8), KESTREL_STEP_TRACE=str(path))
            result = run('--resident-step', settings, b'cancel\nnext\nnext\nnext\n')
            print(path.name, 'step', result.stderr.decode(errors='replace'), result.stdout, flush=True)
            result.check_returncode()
            if not fp8:
                check_run(result.stdout, result.stderr, STEP, False)
        # Preserve the first trace divergence even when the candidate emits
        # different IDs. After a feedback mismatch, histories can differ.
        with paths[0].open('rb') as a, paths[1].open('rb') as b:
            with mmap.mmap(a.fileno(), 0, access=mmap.ACCESS_READ) as base, \
                    mmap.mmap(b.fileno(), 0, access=mmap.ACCESS_READ) as trial:
                compare(base, trial, len(prompt), embeddings=embeddings())
        check_run(result.stdout, result.stderr, STEP, True)
    for fp8 in (False, True):
        result = run('--resident-greedy', dict(env, KESTREL_FP8_KV=str(int(fp8))))
        print('greedy', fp8, result.stderr.decode(errors='replace'), result.stdout, flush=True)
        result.check_returncode()
        check_run(result.stdout, result.stderr, GREEDY * 2, fp8)
    print('Short FP8 KV IDs, reset and Top-1 matched. Numerical review pending.')


def test_selected_trace_boundary():
    first_logit = 248 * 3072
    words = first_logit + 262144
    row = 14
    left = bytes(words * 4)
    right = bytearray(words * 4)
    zero_word = b"\x00\x00\x00\x00"
    negative_zero_word = struct.pack("<f", -0.0)

    assert compare_index_row(left, bytes(right), row, words) is None

    changed_cases = (
        (first_logit, words - 1),
        (first_logit - 1,),
        (words - 1,),
    )
    for changed in changed_cases:
        expected_word = min(changed)
        expected = f"index trace mismatch row={row} word={expected_word} plain=0x00000000 indexed=0x80000000"
        try:
            for index in changed:
                right[index * 4:index * 4 + 4] = negative_zero_word
            compare_index_row(left, bytes(right), row, words)
        except ValueError as error:
            assert str(error) == expected
        else:
            raise AssertionError(expected)
        finally:
            for index in changed:
                right[index * 4:index * 4 + 4] = zero_word


def test_selected_counts():
    def line(r):
        return b"resident_selected rows %d calls %d\n" % (r, r * 8)

    def bad(stderr, rows):
        try:
            strip_selected_counts(stderr, rows)
        except ValueError:
            return
        raise AssertionError("expected ValueError")

    prefixes = (b"", b"\n", b"\xff\x00\n", b"\x80\x81\n\n")
    for r in (1, 15, 18, 4096):
        expected_line = line(r)
        for prefix in prefixes:
            assert strip_selected_counts(prefix + expected_line, r) == prefix

    valid15 = line(15)
    bad(b"abc" + valid15, 15)
    bad(b"\xff" + valid15, 15)

    bad(valid15 + valid15, 15)
    bad(b"resident_selected\n" + valid15, 15)
    bad(b"xxresident_selectedyy\n" + valid15, 15)
    bad(b"resident_selected resident_selected rows 15 calls 120\n", 15)
    bad(b"resident_selected rows 15 calls 120 resident_selected\n", 15)

    bad(valid15[:-1], 15)
    bad(valid15[:-2], 15)
    bad(b"resident_selected rows 15 calls\n", 15)
    bad(b"resident_selected rows 15\n", 15)
    bad(b"resident_selected rows\n", 15)
    bad(b"", 15)

    bad(b"resident_selected rows 15 calls 119\n", 15)
    bad(b"resident_selected rows 15 calls 121\n", 15)
    bad(b"resident_selected rows 16 calls 120\n", 15)
    bad(b"resident_selected rows 15 calls 128\n", 15)
    bad(b"resident_selected rows 015 calls 120\n", 15)
    bad(b"resident_selected rows 15 calls 0120\n", 15)
    bad(b"resident_selected rows +15 calls +120\n", 15)
    bad(b"resident_selected rows 15 calls -120\n", 15)
    bad(b"resident_selected rows 15 calls 120\r\n", 15)
    bad(b"resident_selected rows 15 calls 120 \n", 15)
    bad(b" resident_selected rows 15 calls 120\n", 15)
    bad(b"resident_selected rows 15 calls 120 x\n", 15)

    line1 = line(1)
    bad(line1.decode(), 1)
    bad(bytearray(line1), 1)
    bad(None, 1)
    bad(123, 1)

    bad(line1, True)
    bad(line1, False)
    bad(line1, "1")
    bad(line1, 1.0)
    bad(line1, None)
    bad(line(0), 0)
    bad(line(4097), 4097)
    bad(valid15, "15")
    bad(valid15, 15.0)
    bad(valid15, -1)


def test_projection_reset():
    slot_bytes = 3716 * 4
    block_bytes = 8 * slot_bytes
    fixture = bytearray((6 + 9) * block_bytes)
    fixture[-1] = 0xFF
    raw = bytes(fixture)

    def raises(data, lengths, message=None):
        try:
            check_projection_reset(data, lengths)
        except ValueError as exc:
            if message is not None:
                assert str(exc) == message
        else:
            raise AssertionError("expected ValueError")

    assert check_projection_reset(raw, (6, 9)) is None
    raises(bytearray(raw), (6, 9))
    raises(raw[:-1], (6, 9), "projection trace bytes=1783679 expected=1783680")
    raises(raw + b"\x00", (6, 9), "projection trace bytes=1783681 expected=1783680")

    raises(bytes(10 * block_bytes), (True, 9))
    raises(bytes(9 * block_bytes), (0, 9))
    raises(bytes(16 * block_bytes), (6, 10))
    raises(raw, (6,))
    raises(raw, [6, 9])

    fixture[12 * block_bytes - 1] ^= 0x80
    raises(
        bytes(fixture),
        (6, 9),
        "projection reset mismatch token=5 slot=7 word=3715",
    )

    fixture[block_bytes + 2 * slot_bytes + 3200 * 4] ^= 0x01
    raises(
        bytes(fixture),
        (6, 9),
        "projection reset mismatch token=1 slot=2 word=3200",
    )


def test_projection_trace_order():
    # Five initial stages, then eight attention/expert pairs. The first
    # projection follows 18 vectors. Each subsequent pair adds 3 + 1 + 3.
    pattern = 'M-M-M' + '*E' * 8
    words = 75 * 3072 + 2
    with tempfile.TemporaryDirectory() as td:
        plain, indexed = Path(td) / 'plain', Path(td) / 'indexed'
        plain.write_bytes(bytes(2 * words * 4))
        for slot in range(8):
            projections = bytearray(2 * 8 * 3716 * 4)
            projections[(8 + slot) * 3716 * 4 + 3] = 0x80
            boundary = (18 + slot * 7) * 3072
            for col, expected in (
                (boundary - 1, f'index trace mismatch row=1 word={boundary - 1} '),
                (boundary, f'projection reset mismatch token=0 slot={slot} word=0'),
            ):
                raw = bytearray(2 * words * 4)
                raw[(words + col) * 4 + 3] = 0x80
                indexed.write_bytes(raw)
                try:
                    compare_index_traces(plain, indexed, 1, words=words, feedback=0,
                                         ids=(0,), vocab=2, projections=bytes(projections),
                                         pattern=pattern)
                except ValueError as exc:
                    assert str(exc).startswith(expected), str(exc)
                else:
                    raise AssertionError('missed projection and residual reset errors')
                # Truncate this slot in the initial prompt, before reset.
                # The same residual boundary determines the first failure.
                indexed.write_bytes(raw[words * 4:] + bytes(words * 4))
                length = (slot + 1) * 3716 * 4 - 1
                expected = (f'index trace mismatch row=0 word={col} ' if col < boundary
                            else f'projection trace bytes={length} expected={len(projections)}')
                try:
                    compare_index_traces(plain, indexed, 1, words=words, feedback=0,
                                         ids=(0,), vocab=2, projections=bytes(length), pattern=pattern)
                except ValueError as exc:
                    assert str(exc).startswith(expected), str(exc)
                else:
                    raise AssertionError('missed truncated projection or residual mismatch')


def test_index_ranks():
    def bad(stderr, lengths):
        try:
            strip_index_ranks(stderr, lengths)
        except ValueError:
            return
        assert False

    line69 = b"resident_index_ranked rows 15 scores 528\n"
    line99 = b"resident_index_ranked rows 18 scores 720\n"

    assert strip_index_ranks(line69, (6, 9)) == b""
    assert strip_index_ranks(b"\x00\xff\n" + line69, (6, 9)) == b"\x00\xff\n"
    assert strip_index_ranks(line99, (9, 9)) == b""
    assert strip_index_ranks(b"\x00\xff\r\n" + line99, (9, 9)) == b"\x00\xff\r\n"
    assert strip_index_ranks(b"\n" + line69, (6, 9)) == b"\n"

    bad(b"resident_index_ranked rows 15 scores 720\n", (6, 9))
    bad(b"resident_index_ranked rows 18 scores 528\n", (9, 9))
    bad(b"resident_index_ranked rows 15 scores 960\n", (6, 9))
    bad(b"resident_index_ranked rows 18 scores 1368\n", (9, 9))
    bad(b"resident_index_ranked rows 16 scores 528\n", (6, 9))
    bad(b"resident_index_ranked rows 18 scores 720", (9, 9))
    bad(line69 + b"unknown\n", (6, 9))
    bad(line69 + line99, (6, 9))
    bad(line69 + line69, (6, 9))
    bad(b"abc" + line69, (6, 9))
    bad(b"\x00abc" + line99, (9, 9))
    bad(line69 + b"\n", (6, 9))
    bad(b"resident_index_ranked rows 015 scores 528\n", (6, 9))
    bad(b"resident_index_ranked rows 15 scores 0528\n", (6, 9))

    bad(b"resident_index_ranked rows 1 scores 8\n", (True,))
    bad(b"resident_index_ranked rows 7 scores 176\n", (6, True))
    bad(b"resident_index_ranked rows 0 scores 0\n", (False,))
    bad(b"resident_index_ranked rows 0 scores 0\n", (0,))
    bad(b"resident_index_ranked rows 2049 scores 16801800\n", (2049,))
    bad(b"resident_index_ranked rows 2058 scores 16802160\n", (9, 2049))
    bad(b"resident_index_ranked rows 0 scores 0\n", ())


def test_index_counts():
    mark = b"resident_index_keys rows "
    pre = b"boot\nnoise line\n"

    def line(n, bad=None):
        vals = []
        for i in range(8):
            vals.append(str(n + 1 if bad == i else n).encode())
        return mark + b" ".join(vals) + b"\n"

    def rejects(stderr, rows):
        try:
            strip_index_counts(stderr, rows)
        except ValueError:
            return
        assert False

    for r in (15, 18):
        good = line(r)
        verified = f'resident_index_verified rows {r}\n'.encode('ascii')
        assert checked_index_report(pre + verified + good, r) == pre
        for invalid in (b'', verified * 2, verified[:-1], b'x' + verified,
                        verified.replace(str(r).encode(), b'8')):
            try:
                checked_index_report(pre + invalid + good, r)
            except ValueError:
                continue
            raise AssertionError('accepted invalid readback count')
        assert strip_index_counts(pre + good, r) == pre
        assert strip_index_counts(good, r) == b""
        for i in range(8):
            rejects(pre + line(r, i), r)
        # A lost write in one layer can cancel an extra write in another.
        # Keep the earliest slot even if the receipt is also truncated.
        for i in range(7):
            counts = [str(r)] * 8
            counts[i], counts[i + 1] = str(r - 1), str(r + 1)
            for suffix in (b"\n", b""):
                try:
                    checked_index_report(pre + verified + mark + " ".join(counts).encode() + suffix, r)
                except ValueError as exc:
                    assert str(exc) == f"resident_index_keys slot={i} expected={r} got=b'{r - 1}'"
                else:
                    raise AssertionError("missed shifted resident write counts")
        rejects(pre + mark + b" ".join([str(r).encode()] * 7) + b"\n", r)
        rejects(pre + mark + b" ".join([str(r).encode()] * 9) + b"\n", r)
        rejects(pre + good[:-1] + b"\r\n", r)
        rejects(pre + good[:-1], r)
        rejects(pre + good + good, r)
        rejects(pre + good + b"tail\n", r)
        rejects(pre + b"resident_index_key rows " + b" ".join([str(r).encode()] * 8) + b"\n", r)
        rejects(pre + line(r + 1), r)


def test_short_counter_order():
    for lengths, rows, calls, scores in (((6, 9), 15, 120, 528), ((9, 9), 18, 144, 720)):
        records = (f'resident_selected rows {rows} calls {calls}\n'.encode(),
                   f'resident_index_ranked rows {rows} scores {scores}\n'.encode(),
                   f'resident_index_verified rows {rows}\n'.encode())
        keys = b'resident_index_keys rows' + f' {rows}'.encode() * 8 + b'\n'
        wrong_keys = keys.replace(f' {rows}'.encode(), b' 0', 1)
        for start in range(3):
            settings = dict(ranked=start <= 1, selected=start == 0)
            check_short_counters(b''.join(records[start:]) + keys, lengths, **settings)
            for i in range(start, 3):
                head = b''.join(records[start:i])
                bad = records[i].rsplit(b' ', 1)[0] + b' 0\n'
                for later in (b'', b''.join(records[i+1:]) + wrong_keys):
                    try:
                        check_short_counters(head + bad + later, lengths, **settings)
                    except ValueError as exc:
                        assert str(exc).startswith(records[i].split()[0].decode() + ' expected '), str(exc)
                    else:
                        raise AssertionError('lost first short counter mismatch')


def test_trace_capacity():
    words = 2
    with tempfile.TemporaryFile() as plain, tempfile.TemporaryFile() as indexed:
        for prompt, feedback in ((2048, 0), (2047, 1), (2048, 1), (2047, 2)):
            size = (2 * prompt + feedback) * words * 4
            plain.truncate(size)
            indexed.truncate(size)
            plain.seek(7)
            indexed.seek(11)
            plain_pos = plain.tell()
            indexed_pos = indexed.tell()
            if prompt + feedback <= 2048:
                assert check_index_sources(plain, indexed, prompt, words, feedback) is None
            else:
                try:
                    check_index_sources(plain, indexed, prompt, words, feedback)
                except ValueError as exc:
                    assert str(exc) == "prompt and feedback exceed limit"
                else:
                    raise AssertionError("ValueError not raised")
            assert plain.tell() == plain_pos
            assert indexed.tell() == indexed_pos


def test_trace_nonfinite_boundary():
    words = 248 * 3072 + 262144
    buf = bytearray(words * 4)
    data = bytes(buf)
    assert compare_index_row(data, data, 14, words) is None

    for index in (248 * 3072 - 1, words - 1):
        pos = index * 4
        for bits in (0x7fc00001, 0xff800000, 0x7f800000):
            struct.pack_into("<I", buf, pos, bits)
            try:
                data = bytes(buf)
                compare_index_row(data, data, 14, words)
            except ValueError as exc:
                assert str(exc) == f"nonfinite index trace row=14 word={index} bits=0x{bits:08x}"
            else:
                assert False
            finally:
                buf[pos:pos + 4] = b"\x00\x00\x00\x00"

    left = struct.pack("<II", 0x7fc00001, 0)
    right = struct.pack("<II", 0x7fc00001, 0x80000000)
    try:
        compare_index_row(left, right, 14, 2)
    except ValueError as exc:
        assert str(exc) == "nonfinite index trace row=14 word=0 bits=0x7fc00001"
    else:
        raise AssertionError("lost common nonfinite value before a signed-zero mismatch")


def test_rank_three_sequences():
    def expected_score(sequence_lengths):
        score = 0
        for length in sequence_lengths:
            for position in range(1, length + 1):
                score += 8 * position
        return score

    prefix = b"opaque resident prefix\n"
    cases = ((2048, 1, 2048), (16, 2048, 17))

    for lengths in cases:
        rows = sum(lengths)
        scores = expected_score(lengths)
        receipt = (
            b"resident_index_ranked rows "
            + str(rows).encode()
            + b" scores "
            + str(scores).encode()
            + b"\n"
        )
        assert strip_index_ranks(prefix + receipt, lengths) == prefix

        for index in range(len(lengths) - 1):
            merged_lengths = list(lengths)
            merged_lengths[index : index + 2] = [
                merged_lengths[index] + merged_lengths[index + 1]
            ]
            wrong_scores = expected_score(merged_lengths)
            assert wrong_scores != scores

            bad_receipt = (
                b"resident_index_ranked rows "
                + str(rows).encode()
                + b" scores "
                + str(wrong_scores).encode()
                + b"\n"
            )
            try:
                strip_index_ranks(prefix + bad_receipt, lengths)
            except ValueError as exc:
                assert str(exc) == "invalid receipt"
            else:
                raise AssertionError("expected ValueError('invalid receipt')")


def test_rank_reset_limit():
    prefix = b"\x00opaque-prefix\n"
    for lengths in ((2048,2048),(2048,1),(1,2048),(2047,2)):
        n = sum(lengths)
        scores = 8 * sum(sum(range(length + 1)) for length in lengths)
        payload = prefix + f"resident_index_ranked rows {n} scores {scores}\n".encode()
        assert strip_index_ranks(payload, lengths) == prefix

        continuous_scores = 8 * sum(range(n + 1))
        bad_payload = prefix + f"resident_index_ranked rows {n} scores {continuous_scores}\n".encode()
        try:
            strip_index_ranks(bad_payload, lengths)
        except ValueError:
            pass
        else:
            raise AssertionError("continuous scores were accepted")


def test_projection_shorter_retry():
    slots_per_token = 8
    words_per_slot = 3716
    slot_size = words_per_slot * 4
    token_size = slots_per_token * slot_size

    first = bytearray()
    for token in range(9):
        for slot in range(slots_per_token):
            base = token * slots_per_token + slot
            first.extend((base + i) & 255 for i in range(slot_size))

    retry = bytearray(first[:6 * token_size])
    first[8 * token_size] ^= 255

    assert check_projection_reset(bytes(first + retry), (9, 6)) is None

    retry[5 * token_size] ^= 1
    try:
        check_projection_reset(bytes(first + retry), (9, 6))
    except ValueError as exc:
        assert str(exc) == 'projection reset mismatch token=5 slot=0 word=0'
    else:
        assert False


def test_feedback_first_error():
    v0 = struct.pack('<f', 0.25) * 3072
    v1 = struct.pack('<f', 1.25) * 3072
    v4 = struct.pack('<f', 4.25) * 3072
    v5 = struct.pack('<f', 5.25) * 3072
    vectors = [v0, v1, v0, v1, v4, v5]

    def make_payload(tops, trial_hidden_row5, corrupt_row5):
        rows = []
        for row, top1 in enumerate(tops):
            emb = vectors[row] * 3
            if corrupt_row5 and row == 5:
                off = 2 * len(vectors[row]) + 3071 * 4
                emb = emb[:off] + struct.pack('<f', -7.75) + emb[off + 4:]
            logit0, logit1 = (-2.0, 2.0) if top1 else (2.0, -2.0)
            hidden_delta = 1.0 if trial_hidden_row5 and row == 5 else 0.0
            rows.append(emb + struct.pack('<fff', hidden_delta, logit0, logit1))
        return b''.join(rows)

    base_tops = (0, 1, 0, 1, 0, 1)
    clean_base = make_payload(base_tops, False, False)
    clean_trial = make_payload(base_tops, True, False)

    compare(
        clean_base,
        clean_trial,
        2,
        hidden=3 * 3072 + 1,
        pre_kv=3 * 3072,
        vocab=2,
        ids=(1, 0, 1),
        embeddings=vectors,
        emit=lambda _: None,
    )

    bad_base = make_payload(base_tops, False, True)
    bad_trial_tops = (1, 1, 1, 1, 0, 1)
    bad_trial = make_payload(bad_trial_tops, True, True)

    try:
        compare(
            bad_base,
            bad_trial,
            2,
            hidden=3 * 3072 + 1,
            pre_kv=3 * 3072,
            vocab=2,
            ids=(1, 0, 1),
            embeddings=vectors,
            emit=lambda _: None,
        )
    except ValueError as exc:
        lines = str(exc).splitlines()
        assert len(lines) == 2
        assert lines[0] == 'Top-1 mismatch row=0 top1=[0, 1] expected=None'
        assert lines[1].startswith('base embedding mismatch row=5 stream=2 word=3071 ')
    else:
        raise AssertionError('compare did not raise ValueError')

    # Last feedback row, shared bad embedding in the final stream.
    # A divergent trial word before it must survive, a later one must not.
    stale = make_payload(base_tops, True, True)
    for word, first in ((0, 'pre-KV mismatch row=5 first_diff=(0, 5.25, -5.25)'),
                        (9215, None), (9216, None)):
        trial = bytearray(stale)
        trial[5 * (9216 + 3) * 4 + word * 4 + 3] ^= 0x80
        try:
            compare(bad_base, trial, 2, hidden=9217, pre_kv=9216, vocab=2,
                    ids=(1, 0, 1), embeddings=vectors, emit=lambda _: None)
        except ValueError as exc:
            lines = str(exc).splitlines()
            assert lines[:-1] == ([first] if first else []), str(exc)
            assert lines[-1].startswith('base embedding mismatch row=5 stream=2 word=3071 ')
        else:
            raise AssertionError('missed simultaneous trial and checkpoint errors')


def self_test():
    test_feedback_first_error()
    test_projection_shorter_retry()
    test_rank_reset_limit()
    test_rank_three_sequences()
    test_trace_nonfinite_boundary()
    test_trace_capacity()
    test_selected_trace_boundary()
    test_selected_counts()
    test_projection_reset()
    test_projection_trace_order()
    test_index_ranks()
    test_index_counts()
    test_short_counter_order()
    def rejects(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return
        raise AssertionError('accepted corrupt FP8 probe')

    valid = (b'resident_ready tensors=60861 bytes=63283852200 workspace=69781348 '
             b'reserve=268435456 free_after=268435456 load_ms=1.5\n'
             b'resident_first token=13125 elapsed_ms=2.0\n')
    base = valid.replace(b'69781348', b'69943328')
    check_run(STEP, base, STEP, False)
    rejects(check_run, STEP, base.replace(b'63283852200', b'63283851710'), STEP, False)
    check_run(STEP, MARKER + valid, STEP, True)
    selected = valid.replace(b'69781348', b'69805992')
    check_run(STEP, MARKER + selected, STEP, True, selected=True)
    for log, workspace, ranked in ((base, 69943328, False), (MARKER + valid, 69781348, False),
                                    (MARKER + selected, 69805992, True)):
        def probe(data):
            check_run(STEP, data, STEP, log.startswith(MARKER), selected=ranked)

        fp8 = log.startswith(MARKER)
        mismatch = 'FP8 output mismatch' if fp8 else 'stdout mismatch'
        stale = log.replace(b'token=13125', b'token=13124')
        for expected in (STEP, GREEDY * 2):
            for out, err, reason in (
                (expected[:-1], log.replace(b'free_after=268435456', b'free_after=1'),
                 'free_after below reserve'),
                (expected[:5], stale, mismatch),
                (expected[:6], stale, 'resident first token mismatch'),
                (expected[:-1], log + b'bad counters', mismatch),
            ):
                try:
                    check_run(out, err, expected, fp8, selected=ranked)
                except ValueError as exc:
                    assert str(exc).startswith(reason), str(exc)
                else:
                    raise AssertionError('lost first resident output failure')

        limit = (1 << 64) - 1 - 63283852200 - workspace
        probe(log.replace(b'free_after=268435456', f'free_after={limit}'.encode()))
        rejects(probe, log.replace(b'free_after=268435456', f'free_after={limit + 1}'.encode()))
        rejects(probe, log.replace(b'load_ms=1.5', b'load_ms=2.00000000000000001'))
        rejects(probe, log.replace(b'load_ms=1.5', b'load_ms=+2.'))
        rejects(probe, log + b'\n')
    rejects(check_run, STEP, MARKER + selected, STEP, True)
    rejects(lambda: check_run(STEP, MARKER + valid, STEP, True, selected=True))
    rejects(check_run, STEP, MARKER + valid, STEP, False)
    rejects(check_run, GREEDY, MARKER + valid, GREEDY * 2, True)
    for err in (base, valid, MARKER + base, MARKER * 2 + valid,
                MARKER.replace(b'fp32', b'fp16') + valid,
                MARKER + valid.replace(b'free_after=268435456', b'free_after=268435455'),
                MARKER + valid.replace(b'2.0', b'1e999')):
        rejects(check_run, STEP, err, STEP, True)

    def row(value, left, right, embedding=42):
        return struct.pack('<ffff', embedding, value, left, right)

    with tempfile.TemporaryDirectory() as td:
        plain, indexed = Path(td) / 'plain', Path(td) / 'indexed'
        def paired(a, b, projections=None):
            plain.write_bytes(a)
            indexed.write_bytes(b)
            compare_index_traces(plain, indexed, 2, words=4, feedback=1, ids=(1, 1),
                                 vocab=2, projections=projections)

        record = (row(1, 2, 3) + row(4, 5, 6)) * 2 + row(7, 8, 9)
        paired(record, record)
        # Replay row 3 has both an earlier shared reset error and a later
        # indexed logit change. Reversing their order must prefer the trace.
        stale = record[:48] + row(0, 5, 6) + record[64:]
        projections = bytearray(5 * 8 * 3716 * 4)
        paired(record, record, bytes(projections))
        projections[((3 * 8 + 7) * 3716 + 3715) * 4 + 3] = 0x80
        truncated = projections[:4 * 8 * 3716 * 4 - 1]
        truncated[((3 * 8 + 6) * 3716 + 3715) * 4 + 3] = 0x80
        bad_prompt = projections.copy()
        struct.pack_into('<I', bad_prompt, PROJECTION_SLOT_BYTES - 4, 0x7fc00001)
        bad_feedback = bytearray(len(projections) - 1)
        struct.pack_into('<f', bad_feedback, 4 * PROJECTION_ROW_BYTES, -math.inf)
        for left, right, raw, reason in (
            (record, record, bytes(bad_prompt),
             'nonfinite projection row=0 slot=0 word=3715 bits=0x7fc00001'),
            (record, record[:64] + row(7, 8, 10), bytes(bad_feedback),
             'nonfinite projection row=4 slot=0 word=0 bits=0xff800000'),
            (stale, stale[:48] + row(0, 5, 7) + stale[64:], None,
             'index trace reset mismatch row 3 word=1 '),
            (stale, stale[:48] + row(0, 5, 6, 41) + stale[64:], None,
             'index trace mismatch row=3 word=0 '),
            (record, record[:64] + row(7, 8, 10), bytes(projections),
             'projection reset mismatch token=1 slot=7 word=3715'),
            (record, record[:48] + row(4, 7, 6) + record[64:], bytes(projections),
             'projection reset mismatch token=1 slot=7 word=3715'),
            (record, record[:48] + row(4, 7, 6, 41) + record[64:], bytes(projections),
             'index trace mismatch row=3 word=0 '),
            (record, row(1, 2, 4) + record[16:], bytes(projections),
             'index trace mismatch row=0 word=3 '),
            (record[:-1], row(1, 2, 4) + record[16:], None,
             'index trace mismatch row=0 word=3 '),
            (record, row(1, 2, 4) + record[16:] + b'!', None,
             'index trace mismatch row=0 word=3 '),
            (stale, stale[:-1], None, 'index trace reset mismatch row 3 word=1 '),
            (record + b'!', record, bytes(projections),
             'projection reset mismatch token=1 slot=7 word=3715'),
            (record, record[:48] + row(4, 7, 6)[:15], None, 'trace file size mismatch'),
            (record, record, bytes(projections[:-1]),
             'projection reset mismatch token=1 slot=7 word=3715'),
            (record, record, bytes(projections) + b'!',
             'projection reset mismatch token=1 slot=7 word=3715'),
            (record, record, bytes(projections[:4 * 8 * 3716 * 4 - 1]),
             'projection trace bytes=475647 expected=594560'),
            (record, record, bytes(truncated),
             'projection reset mismatch token=1 slot=6 word=3715'),
            (record, record, bytes(len(projections) + 1),
             'projection trace bytes=594561 expected=594560'),
            (record, record[:48] + row(4, 7, 6) + record[64:], bytes(len(projections) - 1),
             'index trace mismatch row=3 word=2 '),
            (record, record[:64] + row(7, 8, 10), bytes(len(projections) + 1),
             'index trace mismatch row=4 word=3 '),
            (record, record[:64] + row(7, 8, 10), bytes(len(projections) - 1),
             'projection trace bytes=594559 expected=594560'),
        ):
            try:
                paired(left, right, raw)
            except ValueError as exc:
                assert str(exc).startswith(reason), str(exc)
            else:
                raise AssertionError('accepted simultaneous index and reset errors')
        # Both captures can carry the same stale reset, even if their
        # predictions agree. A changed prediction must not hide word 1.
        for left in (5, 7):
            changed = (record[:16] + row(0., 5, 6) + record[32:48] +
                       row(-0., left, 6) + record[64:])
            try:
                paired(changed, changed)
            except ValueError as exc:
                assert str(exc) == ('index trace reset mismatch row 3 word=1 '
                                    'before=0x00000000 after=0x80000000')
            else:
                raise AssertionError('missed shared reset corruption')
        # Matching traces and an exact reset still cannot certify an
        # unchanged stdout if both captures lost the same prediction.
        for pos, changed in ((1, (row(1, 2, 3) + row(4, 6, 5)) * 2 + record[-16:]),
                             (4, record[:-16] + row(7, 9, 9))):
            try:
                paired(changed, changed)
            except ValueError as exc:
                assert str(exc) == f'index prediction mismatch row={pos} top1=0 expected=1'
            else:
                raise AssertionError('accepted inconsistent index prediction')
        for alias in (plain, Path(td) / 'hard', Path(td) / 'soft'):
            if alias.name == 'hard':
                os.link(plain, alias)
            elif alias.name == 'soft':
                alias.symlink_to(plain)
            rejects(lambda: compare_index_traces(plain, alias, 2, words=4, feedback=1))
        for changed in (record[:-1], record + b'!', record[:32] + row(5, 4, 3) + record[48:],
                        record[:-16] + row(7, 8, math.nan)):
            rejects(paired, record, changed)
            rejects(paired, changed, changed)
        rejects(paired, record, record[:-16] + row(7, 8, 10))
        try:
            paired(record[:-16] + row(7, 0., 9), record[:-16] + row(7, -0., 9))
        except ValueError as exc:
            assert str(exc) == 'index trace mismatch row=4 word=2 plain=0x00000000 indexed=0x80000000'
        else:
            raise AssertionError('lost signed zero mismatch')

        # Two-token prompt, replay, then feed back IDs 1 and 0.
        vectors = [struct.pack('<f', n) * 3072 for n in (1, 2, 1, 2, 2, 1)]
        records = [e * 3 + struct.pack('<ff', i == 4, i != 4) for i, e in enumerate(vectors)]
        def shared(raw):
            plain.write_bytes(raw)
            indexed.write_bytes(raw)
            compare_index_traces(plain, indexed, 2, words=3 * 3072 + 2, feedback=2,
                                 ids=(1, 0, 1), vocab=2, embeddings=vectors)

        shared(b''.join(records))
        # A shared error in the second stream precedes a logit change,
        # but must not mask a change in the first stream.
        left = bytearray(records[0])
        left[3072 * 4 + 3] ^= 0x80
        for word, reason in ((9217, 'index embedding mismatch row=0 stream=1 word=0 '),
                             (3071, 'index trace mismatch row=0 word=3071 ')):
            right = left.copy()
            right[word * 4 + 3] ^= 0x80
            try:
                compare_index_row(left, right, 0, 9218, embedding=vectors[0])
            except ValueError as exc:
                assert str(exc).startswith(reason), str(exc)
            else:
                raise AssertionError('missed simultaneous trace and embedding errors')
        for pos in (0, 1, 4, 5):
            for stream in range(3):
                changed = bytearray(b''.join(records))
                for i in ((pos, pos + 2) if pos < 2 else (pos,)):
                    changed[i * len(records[0]) + (stream * 3072 + 3071) * 4] ^= 1
                try:
                    shared(changed)
                except ValueError as exc:
                    assert str(exc).startswith(
                        f'index embedding mismatch row={pos} stream={stream} word=3071 ')
                else:
                    raise AssertionError('accepted shared embedding corruption')

        # In the base/FP8 comparison a later hidden change is expected.
        # It must not certify the same stale feedback token in both traces.
        def compare_feedback(values):
            def trace(delta):
                return b''.join(e * 3 + struct.pack('<fff', delta if i == 5 else 0, i == 4, i != 4)
                                for i, e in enumerate(values))
            compare(trace(0), trace(1), 2, hidden=3 * 3072 + 1, pre_kv=3 * 3072,
                    ids=(1, 0, 1), vocab=2, embeddings=vectors, emit=lambda _: None)

        compare_feedback(vectors)
        try:
            compare_feedback(vectors[:-1] + [vectors[-2]])
        except ValueError as exc:
            assert str(exc).startswith('base embedding mismatch row=5 stream=0 word=0 ')
        else:
            raise AssertionError('accepted stale feedback in both resident traces')

    prompt = row(1, 2, 0) + row(2, 0, 3)
    history = prompt * 2
    reference = history + row(3, 4, 0)
    logs = []

    def replay(candidate, baseline=reference):
        compare(baseline, candidate, 2, hidden=2, pre_kv=1, vocab=2,
                ids=(1, 0), emit=logs.append)

    valid_trial = history + row(2, 5, 0)
    replay(valid_trial)
    assert len(logs) == 5 and 'first_diff=(1, 3.0, 2.0)' in logs[-1]
    assert 'hidden_max_abs=1.0' in logs[-1] and 'logits_max_abs=1.0' in logs[-1]
    # Simultaneous reset errors in different streams must be ordered by
    # FP32 word, even if the sole change in that word is the sign of zero.
    def flipped(word):
        data = bytearray((row(1, 2, 0, 0) + prompt[16:]) * 2 + reference[-16:])
        data[len(prompt) + 4 * word + 3] ^= 0x80
        return data

    for base_word, trial_word, mode in ((3, 0, 'fp8'), (0, 3, 'base'), (0, 0, 'base')):
        try:
            replay(flipped(trial_word), flipped(base_word))
        except ValueError as exc:
            assert str(exc) == (f'{mode} reset mismatch at position 0 word=0 '
                                'before=0x00000000 after=0x80000000'), str(exc)
        else:
            raise AssertionError('missed concurrent reset errors')
    # A later reset failure or nonfinite value must not erase the first
    # divergence. Report both diagnostics in trace order.
    for first_row, reason in (
        (row(1, 2, 0, 99), 'pre-KV mismatch row=0 first_diff=(0, 42.0, 99.0)'),
        (row(1, 0, 2), 'Top-1 mismatch row=0 top1=[0, 1] expected=None'),
    ):
        pair = first_row + prompt[16:]
        for sample, later in (
            (pair + first_row + row(7, 0, 3) + valid_trial[-16:],
             'fp8 reset mismatch at position 1 word=1 before=0x40000000 after=0x40e00000'),
            (pair * 2 + row(2, math.nan, 0), 'nonfinite row=4 col=2 base=4.0 fp8=nan'),
            (pair * 2 + valid_trial[-16:-1], 'fp8 trace bytes=79 expected=80'),
            (pair * 2 + valid_trial[-16:] + b'!', 'fp8 trace bytes=81 expected=80'),
        ):
            try:
                replay(sample)
            except ValueError as exc:
                assert str(exc).splitlines() == [reason, later], str(exc)
            else:
                raise AssertionError('accepted two trace failures')
        for damaged in (reference[:-1], reference + b'!'):
            try:
                replay(pair * 2 + valid_trial[-16:], damaged)
            except ValueError as exc:
                assert str(exc).splitlines() == [
                    reason, f'base trace bytes={len(damaged)} expected=80'], str(exc)
            else:
                raise AssertionError('accepted damaged base after first divergence')
    # The later hidden and logit changes must not mask a pre-KV sign flip.
    for a, b in ((0., -0.), (-0., 0.)):
        try:
            replay(history + row(2, 5, 0, b), history + row(3, 4, 0, a))
        except ValueError as exc:
            assert str(exc) == f'pre-KV mismatch row=4 first_diff=(0, {a}, {b})'
        else:
            raise AssertionError('lost signed zero before KV')
    for bad in (valid_trial[:-4], valid_trial + b'!', row(2, 2, 0) + valid_trial[16:],
                reference, history + row(3, 5, 0), history + row(2, 5, 0, embedding=99),
                history + row(2, 0, 4), history + row(math.inf, 4, 0),
                history + row(2, 4, math.nan)):
        rejects(replay, bad)
    rejects(replay, valid_trial, history + row(-math.inf, 4, 0))
    rejects(replay, valid_trial, history + row(3, math.nan, 0))
    rejects(replay, valid_trial, valid_trial[:-4])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions are required')
    if sys.argv[1:] == ['--self-test']:
        self_test()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument('exe')
        parser.add_argument('checkpoint', type=Path)
        parser.add_argument('--index-keys', action='store_true')
        parser.add_argument('--index-rank', action='store_true')
        parser.add_argument('--selected', action='store_true')
        parser.add_argument('--index-projections', type=Path, metavar='NEW_FILE')
        args = parser.parse_args()
        gpu(args.exe, args.checkpoint, args.index_keys, args.index_rank or args.index_projections is not None,
            args.index_projections, selected=args.selected)
