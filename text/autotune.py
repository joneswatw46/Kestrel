"""Opt-in single-card experiments after the startup plan and kernel gates."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean

from text import muse_template, template
from text.engine import MAX_SERVE_SLOTS, EngineError, ProcessEngine, validate_kv
from text.plan import PLAN_FILES, _publish, digest, encode, hash_file, unique_fields
from text.spec import resolve_spec


class Rejected(EngineError):
    """A diagnostic safe to print without forwarding stderr or local paths."""


def reason(exc):
    return str(exc) if isinstance(exc, Rejected) else type(exc).__name__


VERSION = 1
READY_SECONDS = 300
WORK_SECONDS = 60
TOKENS = 24
PROMPTS = (1, 11, 21, 31)


def log(message):
    print(f"kestrel autotune: {message}", file=sys.stderr, flush=True)


@dataclass(frozen=True)
class Settings:
    max_context: int
    slots: int
    spec: int
    kv: str | None
    kv_resident: str | None


def candidates(base, manual, family):
    """One axis at a time from the resolved baseline, at most eleven loads."""
    muse = family == "muse"
    base = replace(base, kv=base.kv or ("fp16" if muse else "fp8"),
                   kv_resident=base.kv_resident or "0")
    yield base
    axes = {
        "kv": ("fp8", "int8", "nvfp4") if muse else (),
        "kv_resident": ("host", "auto") if muse else ("host",),
        # An unpinned nonzero default proves MTP or verified DFlash2.
        "spec": ((0, 4, 8) if muse else (0, 3, 4)) if base.spec else (),
        "slots": (2, 4),
    }
    for field, values in axes.items():
        if field not in manual:
            for value in values:
                yield replace(base, **{field: value})


def recipe_path(cache, family, model, assistant):
    roots = [model.resolve()]
    if assistant:
        roots.append(Path(assistant).resolve())
    directories = []
    if cache:
        directories.append(Path(cache))
    directories.append(Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "kestrel" / family)
    for directory in directories:
        directory = directory.resolve()
        if not any(directory.is_relative_to(root) for root in roots):
            path = directory / "autotune.json"
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise Rejected("unsafe cache file")
            return path
    raise Rejected("cache inside model directory")


def pci_id(value):
    if not re.fullmatch(r"[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", value):
        raise Rejected("invalid GPU bus")
    return value.lower().lstrip("0")


def hardware():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=pci.bus_id,uuid,memory.total,driver_version",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Rejected("GPU query unavailable") from exc
    rows = result.stdout.strip().splitlines()
    if len(rows) != 1:
        raise Rejected("need exactly one GPU")
    row = rows[0]
    bus, uuid, memory, driver = (v.strip() for v in row.split(","))
    if (not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid)
            or int(memory) <= 0 or not re.fullmatch(r"\d+(?:\.\d+)+", driver)):
        raise Rejected("incomplete GPU identity")
    host = [os.uname().machine, os.cpu_count(), os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")]
    return pci_id(bus), digest(encode([uuid, memory, driver, host]))


def identity(args, family, plan_dir, plan, sampling):
    binary = shutil.which(args.engine_bin)
    if not binary:
        raise Rejected("missing engine")
    bus, gpu = hardware()
    lock, kir, execution = ((plan_dir / name).read_bytes() for name in PLAN_FILES)
    files = [digest(lock), digest(kir), digest(execution)]
    # The verified lock includes the target and, for dual Muse, the assistant hashes.
    if (files[0] != plan["lock_sha256"] or files[1] != json.loads(lock)["ir_sha256"]
            or plan != json.loads(execution)):
        raise Rejected("plan changed")
    key = digest(encode([files, family, bool(args.assistant), hash_file(Path(binary)), bus, gpu,
                         args.vision, args.max_tokens, sampling]))
    return key, bus


def document(key, settings):
    fields = asdict(settings)
    return {"version": VERSION, "identity": key, "settings": fields,
            "checksum": digest(encode([VERSION, key, fields]))}


def load(path, key, family, model, plan):
    with path.open("rb") as f:
        raw = f.read(4097)
    if len(raw) > 4096:
        raise Rejected("oversized recipe")
    data = json.loads(raw, object_pairs_hook=unique_fields)
    if not isinstance(data, dict) or type(data.get("settings")) is not dict:
        raise Rejected("invalid recipe")
    settings = Settings(**data["settings"])
    # Canonical bytes distinguish bool/float from int and reject extra fields.
    if encode(data) != encode(document(key, settings)):
        raise Rejected("stale recipe or identity mismatch")
    if (type(settings.max_context) is not int or not 1024 <= settings.max_context <= 1048576
            or type(settings.slots) is not int or not 1 <= settings.slots <= MAX_SERVE_SLOTS
            or type(settings.spec) is not int or type(settings.kv) is not str
            or type(settings.kv_resident) is not str):
        raise Rejected("invalid settings")
    validate_kv(family, settings.kv, settings.kv_resident)
    if resolve_spec(family, model, settings.spec, plan=plan) != settings.spec:
        raise Rejected("invalid speculative depth")
    return settings


def check_ready(engine, line, bus):
    info = engine.info
    if (info.get("engine") != "0.12.0" or pci_id(info.get("gpus", "")) != bus
            or info.get("spec") != str(engine.spec)
            or info.get("context") != str(engine.max_context)
            or line.split()[1:2] != [str(engine.max_context)]
            or info.get("batch_slots", "1") != str(engine.asked_slots)
            or engine.resident_fallback or engine.proc.poll() is not None):
        raise Rejected("unconfirmed Basalt version, GPU, context, spec, slots or residency")


class Trial:
    """Observe wire order, independent of when Python consumers are scheduled."""
    def __init__(self, slots):
        self.slots = slots
        self.live = set()
        self.prompt_lengths = []
        self.peak = 0
        self.failed = False

    def observe(self, line):
        fields = line.split()
        if not fields:
            return
        try:
            if fields[0] == "ERR":
                self.failed = True
            elif fields[0] == "BADM" and fields[2] in ("1", "2"):
                self.live.add(fields[1])
                self.peak = max(self.peak, len(self.live))
            elif fields[0] == "BDONE":
                self.live.remove(fields[1])
                if fields[2:4] != [str(TOKENS), "length"]:
                    self.failed = True
            elif fields[0] == "DONE":
                self.prompt_lengths.append(int(fields[2]))
                if fields[5] != "length" or (self.slots == 1 and fields[1] != str(TOKENS)):
                    self.failed = True
        except (IndexError, KeyError, ValueError):
            self.failed = True


def prompts(tokenizer, family):
    for n in PROMPTS:
        text = f"Count from {n} to 200, separating the numbers with commas. Do not skip any."
        if family == "muse":
            yield muse_template.encode_single_user(tokenizer, text, when="2026-01-01")
        else:
            yield template.encode_single_user(tokenizer, text)


def request(engine, slot, ids, gate):
    gate.wait(timeout=WORK_SECONDS)
    started = time.perf_counter()
    tokens = []
    for token in engine.generate(ids, TOKENS, threading.Event(), slot=slot,
                                 sampling={"temperature": 0, "seed": 42}):
        if not tokens:
            first = time.perf_counter()
        tokens.append(token)
        if len(tokens) > TOKENS:
            raise Rejected("excess generation")
    end = time.perf_counter()
    finish = engine.last_finish if engine.slots == 1 else engine.slot_finish[slot]
    if len(tokens) != TOKENS or finish != "length":
        raise Rejected("incomplete generation")
    return tokens, first - started, end - first


def measure(engine, inputs, tokenizer, reference):
    width = min(engine.slots, len(inputs))
    totals, ttfts, decodes = [], [], []
    stop = getattr(tokenizer, "stop_ids", None) or {tokenizer.eos}
    with ThreadPoolExecutor(max_workers=width) as pool:
        for repeat in range(3):  # warmup then two timed rounds
            outputs = []
            elapsed = 0
            for i in range(0, len(inputs), width):
                group = inputs[i:i + width]
                engine.trial.peak = 0
                engine.trial.prompt_lengths.clear()
                gate = threading.Barrier(len(group) + 1)
                jobs = [pool.submit(request, engine, slot, ids, gate)
                        for slot, ids in enumerate(group)]
                started = time.perf_counter()
                gate.wait(timeout=WORK_SECONDS)
                try:
                    results = [job.result(timeout=WORK_SECONDS) for job in jobs]
                except BaseException:
                    engine.abort_trial()
                    raise
                elapsed += time.perf_counter() - started
                if (engine.trial.failed or engine.trial.live
                        or sorted(engine.trial.prompt_lengths) != sorted(map(len, group))
                        or (len(group) > 1 and engine.trial.peak < len(group))):
                    raise Rejected("failed, incomplete or serialized generation")
                for tokens, ttft, decode in results:
                    pieces = [tokenizer.token_bytes(t) for t in tokens]
                    if (stop.intersection(tokens) or not b"".join(pieces).strip()
                            or any(not p and t not in tokenizer.special_text
                                   for t, p in zip(tokens, pieces))):
                        raise Rejected("invalid token output")
                    outputs.append(tokens)
                    if repeat:
                        ttfts.append(ttft)
                        decodes.append(decode)
            if reference is None:
                reference = outputs
            if outputs != reference:
                raise Rejected("token mismatch")
            if repeat:
                totals.append(elapsed)
    wall = mean(totals)
    ttft = mean(ttfts)
    log(f"wall_ms={wall*1000:.3f} ttft_ms={ttft*1000:.3f} "
        f"decode_tok_s={(TOKENS-1)/mean(decodes):.2f} throughput_tok_s={len(inputs)*TOKENS/wall:.2f}")
    return reference, (wall, ttft)


def tune(configs, options, inputs, tokenizer):
    reference = None
    scores = []
    for index, config in enumerate(configs):
        log(f"trial={index} {config}")
        trial = Trial(config.slots)
        try:
            engine = ProcessEngine(**options, **asdict(config), trial=trial)
            deadline = time.monotonic() + WORK_SECONDS
            timer = threading.Timer(WORK_SECONDS, engine.abort_trial)
            try:
                timer.start()
                output, score = measure(engine, inputs, tokenizer, reference)
                if time.monotonic() >= deadline or engine.proc.poll() is not None:
                    raise Rejected("engine exited or timed out")
            finally:
                timer.cancel()
                engine.close()
            if engine.resident_fallback or trial.failed:
                raise Rejected("engine fallback or error")
        except (ValueError, OSError, RuntimeError, IndexError, ArithmeticError) as exc:
            log(f"trial={index} rejected ({reason(exc)})")
            if index == 0:
                raise Rejected("no reliable baseline") from exc
            continue
        reference = output
        scores.append((score, index, config))
    if len(configs) > 1 and len(scores) == 1:
        raise Rejected("no valid challenger")
    score, index, winner = min(scores)
    log(f"winner={index} mean wall, then TTFT, then trial order; "
        f"baseline_ms={scores[0][0][0]*1000:.3f} winner_ms={score[0]*1000:.3f}")
    return winner


def start(args, model, cache, plan_dir, plan, family, tokenizer, sampling, spec):
    """Return the live engine and effective HTTP settings, preserving CLI provenance."""
    base = Settings(args.max_context if args.max_context is not None else 8192,
                    args.slots if args.slots is not None else 1, spec, args.kv, args.kv_resident)
    manual = {name: value for name, value in asdict(base).items() if getattr(args, name) is not None}
    options = dict(engine_bin=args.engine_bin, model_dir=str(model), family=family,
                   cache_dir=str(cache) if cache else None, vision=args.vision,
                   assistant_dir=str(Path(args.assistant).resolve()) if args.assistant else None,
                   encode_timeout=args.encode_timeout)

    def original():
        return ProcessEngine(**options, **asdict(base)), base

    try:
        path = recipe_path(cache or os.getenv("KESTREL_CACHE"), family, model, args.assistant)
        missing = not args.auto_tune and not path.exists()
    except (OSError, ValueError, RuntimeError) as exc:
        log(f"cache unavailable ({reason(exc)}); using original settings")
        return original()
    if missing:
        log("miss")
        return original()

    stage = "identity"
    try:
        key, bus = identity(args, family, plan_dir, plan, sampling)

        def ready(engine, line):
            check_ready(engine, line, bus)
            if engine.trial is None:
                try:
                    current = identity(args, family, plan_dir, plan, sampling)
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    raise Rejected("cannot revalidate startup identity") from exc
                if current != (key, bus):
                    raise Rejected("startup identity changed")

        checked = dict(options, ready_check=ready, ready_timeout=READY_SECONDS)
        if args.auto_tune:
            stage = "measurement"
            configs = list(candidates(base, manual, family))
            selected = tune(configs, checked, list(prompts(tokenizer, family)), tokenizer)
        else:
            stage = "recipe"
            stored = load(path, key, family, model, plan)
            selected = replace(stored, **manual)
            if selected.max_context < base.max_context:
                raise Rejected("recipe would lower context")
            log(f"hit; manual overrides={','.join(manual) or 'none'}")
        stage = "apply"
        log(f"applying {selected}")
        engine = ProcessEngine(**checked, **asdict(selected))
    except subprocess.TimeoutExpired as exc:
        # A failed wait after KILL must never overlap the next engine.
        raise EngineError("cannot confirm engine cleanup") from exc
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        log(f"{stage} rejected ({reason(exc)}); using original settings")
        return original()

    if args.auto_tune:
        try:
            _publish(path, encode(document(key, selected)))
            log("saved autotune.json")
        except OSError as exc:
            log(f"save failed ({reason(exc)}); winner active for this start only")
    return engine, selected
