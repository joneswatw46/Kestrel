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
from dataclasses import asdict, dataclass, replace
from itertools import combinations, islice, product
from pathlib import Path

from text.engine import (MAX_SERVE_SLOTS, EngineCleanupError, EngineError, ProcessEngine,
                         expert_cache_sizes, expert_shape, validate_kv, validate_resources)
from text.plan import PLAN_FILES, _publish, digest, encode, hash_file, unique_fields
from text.spec import resolve_spec
from text.tune_workload import (LOGPROB_TOL, MAX_BUDGET, REQUESTS, Rejected, Trial, Workload,
                                measure)


def reason(exc):
    return str(exc) if isinstance(exc, Rejected) else type(exc).__name__


VERSION = 2
READY_SECONDS = 300
WORK_SECONDS = 60


def log(message):
    print(f"kestrel autotune: {message}", file=sys.stderr, flush=True)


@dataclass(frozen=True)
class Settings:
    max_context: int
    slots: int
    spec: int
    kv: str | None
    kv_resident: str | None
    expert_cache: str | None = None
    pool_workers: int | None = None


def workload_for(args):
    length = args.tune_prompt_tokens or 0
    # Six prompts per round, three rounds. Give long prefill a bounded,
    # length-dependent allowance, configurable independently of READY.
    seconds = min(86400, WORK_SECONDS + (120 if args.vision else 0) + length // 32)
    return Workload(length, args.tune_timeout if args.tune_timeout is not None else seconds,
                    args.tune_budget if args.tune_budget is not None else MAX_BUDGET)


def validate_options(args, family, model, spec, context):
    validate_resources(family, model, spec, args.expert_cache, args.pool_workers)
    workload_for(args).validate(context if args.auto_tune or args.max_context is not None else 1048576)


def cpu_resources():
    # Restrict automatic picks to the current process's allowed CPUs and the
    # tightest visible cgroup v2 quota. Never rewrite a manual worker count.
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    topology = []
    for cpu in cpus:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            pair = [int((root / name).read_text()) for name in ("physical_package_id", "core_id")]
        except OSError:
            pair = [-1, cpu]
        topology.append([cpu, *pair])
    physical = len({tuple(row[1:]) for row in topology})
    limit = len(cpus)
    limits = []
    base = Path("/sys/fs/cgroup")
    if (base / "cgroup.controllers").is_file():
        paths = Path("/proc/self/cgroup").read_text().splitlines()
        relative, = [line[3:] for line in paths if line.startswith("0::")]
        directory = (base / relative.lstrip("/")).resolve()
        if not directory.is_relative_to(base) or not directory.is_dir():
            raise Rejected("unknown CPU quota")
        while True:
            for file in ("cpu.max", "memory.max"):
                path = directory / file
                if path.is_file():
                    value = path.read_text().strip()
                    limits.append([file, value])
                    if file == "cpu.max":
                        quota, period = value.split()
                        if quota != "max":
                            if int(period) <= 0:
                                raise Rejected("unknown CPU quota period")
                            limit = min(limit, int(quota) // int(period))
            if directory == base:
                break
            directory = directory.parent
    high = min(1024, max(1, min(physical, limit) - 1))
    return high, digest(encode([topology, limits]))


def candidates(base, manual, family, model):
    """Generate singles and independent crosses, never pruning on a slow axis."""
    muse = family == "muse"
    base = replace(base, kv=base.kv or ("fp16" if muse else "fp8"),
                   kv_resident=base.kv_resident or "0")
    axes = {"slots": (6, 2, 4), "kv_resident": ("host", "auto") if muse else ("host",)}
    if base.spec:
        axes["spec"] = (0, 4, 8) if muse else (0, 3, 4)
    if muse:
        axes["kv"] = ("fp8", "int8", "nvfp4")
    else:
        base = replace(base, expert_cache=base.expert_cache or "auto",
                       pool_workers=base.pool_workers if base.pool_workers is not None else 0)
        layers, experts, routed = expert_shape(model, base.spec)
        high, _ = cpu_resources()
        axes["expert_cache"] = expert_cache_sizes(model, layers, experts, routed)
        axes["pool_workers"] = (max(1, high // 2), high)
    axes = {k: v for k, v in axes.items() if k not in manual}

    def changes():
        yield {}
        if "slots" in axes:
            yield {"slots": 6}
        if "expert_cache" in axes and "pool_workers" in axes:
            for experts, workers in product(axes["expert_cache"], axes["pool_workers"]):
                yield {"expert_cache": experts, "pool_workers": workers}
        if axes:
            yield {k: v[0] for k, v in axes.items()}
        for k, values in axes.items():
            for value in values:
                yield {k: value}
        for a, b in combinations(axes, 2):
            yield {a: axes[a][0], b: axes[b][0]}

    seen = set()
    for change in changes():
        config = replace(base, **change)
        if config in seen:
            continue
        seen.add(config)
        try:
            validate_resources(family, model, config.spec, config.expert_cache, config.pool_workers)
        except EngineError:
            log(f"skip incompatible expert placement {config}")
            continue
        yield config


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
    host = [os.uname().machine, os.cpu_count(), os.sysconf("SC_PHYS_PAGES"),
            os.sysconf("SC_PAGE_SIZE"), cpu_resources()]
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
    extra = []
    model_dir = Path(getattr(args, "model_dir", "") or "")
    pack_id = None
    if model_dir.is_dir():
        from text import nano_exl3
        from text.kestrel_pack import is_kestrel_dir, pack_identity
        if is_kestrel_dir(model_dir) and (model_dir / "kestrel.manifest").is_file():
            pack_id = pack_identity(model_dir)
        elif nano_exl3.looks_like_nano_exl3_dir(model_dir):
            extra = nano_exl3.autotune_format_key(model_dir)
    elif plan_dir.is_dir():
        from text.kestrel_pack import is_kestrel_dir, pack_identity
        if is_kestrel_dir(plan_dir) and (plan_dir / "kestrel.manifest").is_file():
            pack_id = pack_identity(plan_dir)
    lock_obj = json.loads(lock)
    unpinned = bool(getattr(args, "unpinned_weights", False) or lock_obj.get("unpinned") is True)
    plan_hashes = lock_obj.get("sha256") or lock_obj.get("files")
    key = digest(encode([files, family, bool(args.assistant), hash_file(Path(binary)), bus, gpu,
                         args.vision, args.max_tokens, args.encode_timeout, sampling, extra,
                         unpinned, plan_hashes, pack_id]))
    return key, bus


def document(key, settings, workload):
    fields = asdict(settings)
    profile = asdict(workload)
    return {"version": VERSION, "identity": key, "settings": fields, "workload": profile,
            "checksum": digest(encode([VERSION, key, fields, profile]))}


def load(path, key, family, model, plan, args):
    with path.open("rb") as f:
        raw = f.read(4097)
    if len(raw) > 4096:
        raise Rejected("oversized recipe")
    data = json.loads(raw, object_pairs_hook=unique_fields)
    if not isinstance(data, dict) or type(data.get("settings")) is not dict:
        raise Rejected("invalid recipe")
    settings = Settings(**data["settings"])
    workload = Workload(**data["workload"])
    # Canonical bytes distinguish bool/float from int and reject extra fields.
    if encode(data) != encode(document(key, settings, workload)):
        raise Rejected("stale recipe or identity mismatch")
    if (type(settings.max_context) is not int or not 1024 <= settings.max_context <= 1048576
            or type(settings.slots) is not int or not 1 <= settings.slots <= MAX_SERVE_SLOTS
            or type(settings.spec) is not int or type(settings.kv) is not str
            or type(settings.kv_resident) is not str):
        raise Rejected("invalid settings")
    workload.validate(settings.max_context)
    for field, actual in asdict(workload).items():
        expected = getattr(args, "tune_" + field)
        if expected is not None and expected != actual:
            raise Rejected("workload or search limits changed")
    if family == "nano" and (type(settings.expert_cache) is not str or type(settings.pool_workers) is not int):
        raise Rejected("missing Nano settings")
    validate_resources(family, model, settings.spec, settings.expert_cache, settings.pool_workers)
    validate_kv(family, settings.kv, settings.kv_resident)
    if resolve_spec(family, model, settings.spec, plan=plan) != settings.spec:
        raise Rejected("invalid speculative depth")
    return settings, workload


def check_ready(engine, line, bus):
    info = engine.info
    if (info.get("engine") != "0.12.0" or pci_id(info.get("gpus", "")) != bus
            or info.get("spec") != str(engine.spec)
            or info.get("context") != str(engine.max_context)
            or line.split()[1:2] != [str(engine.max_context)]
            or info.get("batch_slots", "1") != str(engine.asked_slots)
            or engine.resident_fallback or engine.proc.poll() is not None):
        raise Rejected("unconfirmed Basalt version, GPU, context, spec, slots or residency")


def tune(configs, options, workload, tokenizer):
    log(f"trials={len(configs)} requests={REQUESTS} vision={options['vision']} {workload}")
    reference = None
    baseline_cache = None
    scores = []
    for index, config in enumerate(configs):
        log(f"trial={index} {config}")
        trial = Trial(config.slots)
        try:
            engine = ProcessEngine(**options, **asdict(config), trial=trial, ready_timeout=READY_SECONDS)
            deadline = time.monotonic() + workload.timeout
            timer = threading.Timer(workload.timeout, engine.abort_trial)
            try:
                timer.start()
                # Official Nano and uncensored unpinned Nano are BF16 projections
                # with MXFP4 experts, not EXL3. Explicit --expert-cache disables
                # automatic VRAM placement and decode copies, so off-card experts
                # run the CPU MXFP4 path (Q8_0 activations, ggml/AVX dots).
                # On-card decode uses GPU q8_1 activations and CUDA MXFP4 kernels.
                # Those paths are close but not bit-identical, so greedy tokens
                # can differ from an auto-placed baseline without a cache bug.
                # Same-cache trials still need exact tokens against the
                # baseline. Repeats of any setting, including the baseline,
                # accept a greedy near-tie. A different cache must stay
                # self-consistent across repeats and keep chosen-token
                # logprobs within LOGPROB_TOL of the baseline.
                token_identity = baseline_cache is None or config.expert_cache == baseline_cache
                if not token_identity:
                    log(f"trial={index} expert_cache={config.expert_cache} differs from "
                        f"baseline {baseline_cache}; requiring stable greedy tokens "
                        f"and logprob gap <= {LOGPROB_TOL}")
                output, score = measure(engine, workload, tokenizer, reference, log,
                                        token_identity=token_identity)
                if time.monotonic() >= deadline or engine.proc.poll() is not None:
                    raise Rejected("engine exited or timed out")
            finally:
                timer.cancel()
                engine.close()
            if engine.resident_fallback or trial.failed:
                raise Rejected("engine fallback or error")
        except EngineCleanupError:
            raise
        except (ValueError, OSError, RuntimeError, IndexError, ArithmeticError) as exc:
            log(f"trial={index} rejected ({reason(exc)})")
            if index == 0:
                raise Rejected("no reliable baseline") from exc
            continue
        if reference is None:
            reference = output
            baseline_cache = config.expert_cache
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
                    args.slots if args.slots is not None else 1, spec, args.kv, args.kv_resident,
                    args.expert_cache, args.pool_workers)
    manual = {name: value for name, value in asdict(base).items() if getattr(args, name) is not None}
    options = dict(engine_bin=args.engine_bin, model_dir=str(model), family=family,
                   cache_dir=str(cache) if cache else None, vision=args.vision,
                   assistant_dir=str(Path(args.assistant).resolve()) if args.assistant else None,
                   encode_timeout=args.encode_timeout,
                   unpinned_weights=bool(getattr(args, "unpinned_weights", False)))

    def capacity(engine, line):
        if args.slots is not None and engine.info.get("batch_slots", "1") != str(base.slots):
            raise Rejected("fallback cannot grant manual --slots")
        if args.max_context is not None and line.split()[1:2] != [str(base.max_context)]:
            raise Rejected("fallback cannot grant manual --max-context")

    def original(*, fallback=False):
        check = capacity if fallback or args.auto_tune else None
        return ProcessEngine(**options, **asdict(base), ready_check=check), base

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

        checked = dict(options, ready_check=ready)
        if args.auto_tune:
            stage = "measurement"
            workload = workload_for(args)
            configs = list(islice(candidates(base, manual, family, model), workload.budget))
            selected = tune(configs, checked, workload, tokenizer)
        else:
            stage = "recipe"
            stored, workload = load(path, key, family, model, plan, args)
            selected = replace(stored, **manual)
            workload.validate(selected.max_context)
            if selected.max_context < base.max_context:
                raise Rejected("recipe would lower context")
            log(f"hit; manual overrides={','.join(manual) or 'none'} {workload}")
        stage = "apply"
        log(f"applying {selected}")
        engine = ProcessEngine(**checked, **asdict(selected))
    except (subprocess.TimeoutExpired, EngineCleanupError) as exc:
        # A failed wait after KILL must never overlap the next engine.
        raise EngineError("cannot confirm engine cleanup") from exc
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
        log(f"{stage} rejected ({reason(exc)}); using original settings")
        return original(fallback=True)

    if args.auto_tune:
        try:
            _publish(path, encode(document(key, selected, workload)))
            log("saved autotune.json")
        except OSError as exc:
            log(f"save failed ({reason(exc)}); winner active for this start only")
    return engine, selected
