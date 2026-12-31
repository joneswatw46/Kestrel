"""Basalt 0.12 wire checks and equal-work text / image trials."""
from __future__ import annotations

import base64
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from text import muse_template, template
from text.engine import EngineError
from text.muse_tok import EOT, MESSAGE
from text.vision import MUSE_IMAGE_END, MUSE_IMAGE_START, MUSE_PATCH, NANO_IMAGE, expand_image_pads

TOKENS = 24
REQUESTS = 6
RESERVE = TOKENS + 2
MAX_BUDGET = 24
# Chosen-token logprob gap allowed when expert_cache differs from the baseline,
# and on every repeat of one setting. Official Nano / uncensored unpinned Nano
# keep BF16 projections and MXFP4 experts: on-card decode uses GPU q8_1,
# off-card experts use CPU Q8_0. Those paths are close but not bit-identical.
# MTP verify can also flip a greedy near-tie between rounds of the same
# setting. The CPU fixture measures that gap; a torn expert reload moves the
# fixture well past this bound.
LOGPROB_TOL = 1.0
TUNE_SAMPLING = {"temperature": 0, "seed": 42, "logprobs": 2}


class Rejected(EngineError):
    """A diagnostic safe to print without forwarding stderr or local paths."""


@dataclass(frozen=True)
class Workload:
    prompt_tokens: int
    timeout: int
    budget: int

    def validate(self, context):
        if (type(self.prompt_tokens) is not int or not 0 <= self.prompt_tokens <= context - RESERVE
                or type(self.timeout) is not int or not 1 <= self.timeout <= 86400
                or type(self.budget) is not int or not 2 <= self.budget <= MAX_BUDGET):
            raise Rejected("invalid --tune-prompt-tokens (reserve 26), --tune-timeout or --tune-budget")


class Trial:
    """Observe wire order independently of when Python consumers are scheduled."""
    def __init__(self, slots):
        self.slots = slots
        self.failed = False
        self.live = set()
        self.begin([])

    def begin(self, group):
        self.lengths = [len(ids) for ids, _ in group]
        self.remaining = len(group)
        self.peak = 0
        self.done = set()
        self.finished = set()
        self.admitting = 0 if self.slots == 1 else None

    def admit(self, slot):
        # Called with ProcessEngine's admission lock held.
        self.admitting = slot
        self.remaining -= 1
        return self.remaining > 0

    def observe(self, line):
        fields = line.split()
        if not fields:
            return
        try:
            if fields[0] == "ERR":
                self.failed = True
            elif fields[0] == "DONE":
                slot = self.admitting
                count = int(fields[1])
                valid_counts = (TOKENS,) if self.slots == 1 else (0, 1)
                if (slot in self.done or int(fields[2]) != self.lengths[slot] or fields[5] != "length"
                        or count not in valid_counts):
                    self.failed = True
                # Long trials need both 0.12 counters to prove a full prompt read.
                long_prompt = self.lengths[slot] >= 32768
                if len(fields) >= 15:
                    reused, fresh = int(fields[8]), int(fields[14])
                    if (min(reused, fresh) < 0 or reused + fresh != self.lengths[slot]
                            or (long_prompt and reused > 4096)):
                        self.failed = True
                elif long_prompt:
                    self.failed = True
                self.done.add(slot)
                if self.slots == 1:
                    self.finished.add(slot)
            elif fields[0] == "BADM":
                slot = int(fields[1])
                if slot != self.admitting or slot not in self.done or fields[2] not in ("1", "2"):
                    self.failed = True
                self.live.add(slot)
                self.peak = max(self.peak, len(self.live))
            elif fields[0] == "BDONE":
                slot = int(fields[1])
                self.live.remove(slot)
                self.finished.add(slot)
                if fields[2:4] != [str(TOKENS), "length"]:
                    self.failed = True
        except (IndexError, KeyError, TypeError, ValueError):
            self.failed = True

    def verify(self):
        if (self.failed or self.live or self.finished != set(range(len(self.lengths)))
                or (self.slots > 1 and self.peak != len(self.lengths))):
            raise Rejected("failed, incomplete or serialized generation")


def test_image(index):
    """Small deterministic RGB PNG, no external files or image library."""
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    header = struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0)
    pixels = b"".join(b"\0" + bytes([40 * index, 3 * row, 128]) * 64 for row in range(64))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
           chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def prompt(tokenizer, family, index, repeat, target, url=None, rows=None):
    # Change the first user tokens across rounds so long prefill cannot be
    # replaced by replay of the warmup. Compare identical rounds across engines.
    label = f"Record {repeat * REQUESTS + index}. "
    question = f"Count from {1 + 10 * index} to 200, separating the numbers with commas. Do not skip any."
    parts = [{"type": "text", "text": question}]
    if url:
        parts.insert(0, {"type": "image_url", "image_url": {"url": url}})
    messages = [{"role": "user", "content": parts}]
    if family == "muse":
        ids = muse_template.encode_chat(tokenizer, messages, when="2026-01-01", allow_images=bool(url))
        if url:
            ids = expand_image_pads(ids, tokenizer.special_id(MUSE_PATCH), rows,
                                    tokenizer.special_id(MUSE_IMAGE_START), tokenizer.special_id(MUSE_IMAGE_END))
        start = ids.index(tokenizer.special_id(MESSAGE), ids.index(tokenizer.special_id(EOT)) + 1) + 1
    else:
        ids = template.encode_chat(tokenizer, messages, allow_images=bool(url))
        if url:
            ids = expand_image_pads(ids, tokenizer.special_id(NANO_IMAGE), rows)
        start = ids.index(tokenizer.special_id(template.INST)) + 1
    if target:
        prefix = tokenizer.encode_text(label)
        block = tokenizer.encode_text("The archive lists rivers, forests, cities and mountains in order.\n")
        needed = target - len(ids) - len(prefix)
        if needed < 0 or not block:
            raise Rejected("prompt length cannot fit template, image rows and question")
        copies, tail = divmod(needed, len(block))
        ids[start:start] = prefix + block * copies + block[:tail]
    return ids


def request(engine, slot, ids, embeddings, gate, timeout):
    gate.wait(timeout=timeout)
    started = time.perf_counter()
    tokens = []
    for token in engine.generate(ids, TOKENS, threading.Event(), slot=slot, embeddings=embeddings,
                                 sampling=TUNE_SAMPLING):
        if not tokens:
            first = time.perf_counter()
        tokens.append(token)
        if len(tokens) > TOKENS:
            raise Rejected("excess generation")
    end = time.perf_counter()
    finish = engine.last_finish if engine.slots == 1 else engine.slot_finish[slot]
    if len(tokens) != TOKENS or finish != "length":
        raise Rejected("incomplete generation")
    logprobs = list(engine.last_logprobs if engine.slots == 1 else engine.slot_logprobs[slot])
    tops = list(engine.last_logprob_tops if engine.slots == 1 else engine.slot_logprob_tops[slot])
    if len(logprobs) != TOKENS:
        raise Rejected("missing logprobs")
    return tokens, first - started, end - first, logprobs, tops


def wave(engine, pool, group, timeout):
    engine.trial.begin(group)
    gate = threading.Barrier(len(group) + 1)
    jobs = [pool.submit(request, engine, slot, ids, emb, gate, timeout)
            for slot, (ids, emb) in enumerate(group)]
    started = time.perf_counter()
    gate.wait(timeout=timeout)
    try:
        results = [job.result(timeout=timeout) for job in jobs]
    except BaseException:
        engine.abort_trial()
        raise
    elapsed = time.perf_counter() - started
    engine.trial.verify()
    return elapsed, results


def same_inputs(got, expected):
    if len(got) != len(expected):
        return False
    return all(a[0] == b[0] and a[1] == b[1] for a, b in zip(got, expected))


def logprob_gap(got, expected):
    gap = 0.0
    for left, right in zip(got, expected):
        if len(left) < 4 or len(right) < 4 or len(left[3]) != len(right[3]):
            raise Rejected("missing logprobs")
        for a, b in zip(left[3], right[3]):
            gap = max(gap, abs(a - b))
    return gap


def _tops(row):
    return row[4] if len(row) > 4 else None


def top2_gap(tops, pos):
    if not tops or pos >= len(tops) or len(tops[pos]) < 2:
        return None
    return abs(tops[pos][0][1] - tops[pos][1][1])


def first_mismatch(outputs, expected):
    for req, (left, right) in enumerate(zip(outputs, expected)):
        if left[0] != right[0] or left[1] != right[1]:
            return req, -1, left, right
        for pos, (a, b) in enumerate(zip(left[2], right[2])):
            if a != b:
                return req, pos, left, right
        if len(left[2]) != len(right[2]):
            return req, min(len(left[2]), len(right[2])), left, right
    if len(outputs) != len(expected):
        return min(len(outputs), len(expected)), -1, None, None
    return None


def log_mismatch(log, outputs, expected, label):
    found = first_mismatch(outputs, expected)
    if not found or not log:
        return
    req, pos, left, right = found
    if left is None or pos < 0:
        log(f"{label} input mismatch request={req}")
        return
    left_lp = left[3][pos] if pos < len(left[3]) else None
    right_lp = right[3][pos] if pos < len(right[3]) else None
    left_gap = top2_gap(_tops(left), pos)
    right_gap = top2_gap(_tops(right), pos)
    log(f"{label} request={req} pos={pos} tokens={left[2][pos]},{right[2][pos]} "
        f"logprobs={left_lp},{right_lp} top2_gap={left_gap},{right_gap}")


def near_tie_tokens(outputs, expected):
    """Accept a token flip only when every differing position is a near-tie."""
    if logprob_gap(outputs, expected) > LOGPROB_TOL:
        return False
    for left, right in zip(outputs, expected):
        for pos, (a, b) in enumerate(zip(left[2], right[2])):
            if a == b:
                continue
            gaps = [gap for gap in (top2_gap(_tops(left), pos), top2_gap(_tops(right), pos)) if gap is not None]
            if gaps and max(gaps) > LOGPROB_TOL:
                return False
            if abs(left[3][pos] - right[3][pos]) > LOGPROB_TOL:
                return False
    return True


def check_reference(outputs, expected, token_identity=True, log=None, label="reference"):
    if not same_inputs(outputs, expected):
        log_mismatch(log, outputs, expected, label)
        raise Rejected("input or token mismatch")
    tokens_match = all(a[2] == b[2] for a, b in zip(outputs, expected))
    if tokens_match:
        if not token_identity and logprob_gap(outputs, expected) > LOGPROB_TOL:
            raise Rejected("logprob distance exceeds baseline bound")
        return
    log_mismatch(log, outputs, expected, label)
    if token_identity or not near_tie_tokens(outputs, expected):
        if not token_identity and logprob_gap(outputs, expected) > LOGPROB_TOL:
            raise Rejected("logprob distance exceeds baseline bound")
        raise Rejected("input or token mismatch")


def measure(engine, workload, tokenizer, reference, log, token_identity=True):
    width = min(engine.slots, REQUESTS)
    totals, ttfts, decodes, enc_times = [], [], [], []
    stop = getattr(tokenizer, "stop_ids", None) or {tokenizer.eos}
    rounds = []
    with ThreadPoolExecutor(max_workers=width) as pool:
        for repeat in range(3):  # warmup, then two timed rounds
            outputs = []
            elapsed = encoded = 0
            for i in range(0, REQUESTS, width):
                group, costs, counts = [], [], []
                # Finish ENC before any BGEN in the wave. No encode can wait
                # behind a generation which itself is waiting for admission.
                for j in range(i, min(REQUESTS, i + width)):
                    url, rows, emb, cost = None, None, None, 0
                    if engine.vision and j % 2:
                        url = test_image(j)
                        started = time.perf_counter()
                        rows, emb = engine.encode_images([url])
                        cost = time.perf_counter() - started
                        if (not emb or not Path(emb).stat().st_size or len(rows) != 1
                                or not 0 < rows[0] <= engine.max_context - RESERVE):
                            raise Rejected("invalid image embeddings")
                    ids = prompt(tokenizer, engine.family, j, repeat, workload.prompt_tokens, url, rows)
                    if len(ids) + RESERVE > engine.max_context:
                        raise Rejected("insufficient context")
                    group.append((ids, emb))
                    costs.append(cost)
                    counts.append(rows[0] if rows else 0)
                duration, results = wave(engine, pool, group, workload.timeout)
                # On any exception ProcessEngine.close reaps the child before
                # removing outstanding embeddings. Success releases per wave.
                for _, emb in group:
                    engine.release_embeddings(emb)
                elapsed += duration
                encoded += sum(costs)
                for slot, (tokens, ttft, decode, logprobs, tops) in enumerate(results):
                    pieces = [tokenizer.token_bytes(t) for t in tokens]
                    if (stop.intersection(tokens) or not b"".join(pieces).strip()
                            or any(not p and t not in tokenizer.special_text
                                   for t, p in zip(tokens, pieces))):
                        raise Rejected("invalid token output")
                    outputs.append((len(group[slot][0]), counts[slot], tokens, logprobs, tops))
                    if repeat:
                        ttfts.append(ttft + costs[slot])
                        decodes.append(decode)
            if reference is not None:
                check_reference(outputs, reference[repeat], token_identity, log, "baseline")
            if not workload.prompt_tokens and rounds:
                # Repeats of one setting always use the near-tie rule. The
                # trial's token_identity flag is for the baseline compare:
                # same-cache trials still need exact tokens against the
                # baseline. MTP verify and the CPU expert path can flip a
                # greedy near-tie between rounds of the baseline or of a
                # same-cache trial. A torn reload still moves logprobs past
                # LOGPROB_TOL.
                check_reference(outputs, rounds[0], token_identity=False, log=log, label="repeat")
                if logprob_gap(outputs, rounds[0]) > LOGPROB_TOL:
                    raise Rejected("unstable greedy output")
            rounds.append(outputs)
            if repeat:
                totals.append(elapsed + encoded)
                enc_times.append(encoded)
    wall = mean(totals)
    ttft = mean(ttfts)
    if engine.pool_workers and engine.active_workers not in (None, engine.pool_workers):
        raise Rejected("active CPU worker count changed")
    log(f"concurrency={width} prompt_tokens={[x[0] for x in outputs]} image_rows={[x[1] for x in outputs]} "
        f"enc_ms={mean(enc_times)*1000:.3f} wall_ms={wall*1000:.3f} ttft_ms={ttft*1000:.3f} "
        f"decode_tok_s={(TOKENS-1)/mean(decodes):.2f} throughput_tok_s={REQUESTS*TOKENS/wall:.2f}")
    return rounds, (wall, ttft)
