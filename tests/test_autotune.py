#!/usr/bin/env python3
"""CPU-only startup, real pipes and timing, synthetic plans and devices."""
import contextlib
import inspect
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test_muse_http import write_muse_http, write_muse_http_dflash
from test_text_service import write_official
from text import autotune as tune, plan, server
from text.engine import CLOSE_QUIT_SECONDS, ProcessEngine, expert_cache_sizes, expert_shape
from text.tune_workload import LOGPROB_TOL, Rejected, check_reference

LAUNCH = Path(sys.argv[1]).resolve()
PARAMS = json.dumps({"mtp": {"n_layers": 1}, "hybrid_layer_pattern": "ME" * 28,
                     "moe": {"num_experts": 512, "num_experts_per_tok": 10}})
GPU = "00000000:01:00.0, GPU-12345678-1234-1234-1234-123456789012, 32768, 580.01"


def fixture_gate(model, cache, *, pin_official, assistant_dir, unpinned=False):
    # Keep the full KIR, lock, KPlan, tensor and assistant checks for synthetic files.
    return plan.ensure_startup_plan(model, cache, pin_official=False, assistant_dir=assistant_dir,
                                    unpinned=unpinned)


def option(argv, key, default=None):
    return argv[argv.index(key)+1] if key in argv else default


def done_evidence():
    def accepted(length, summary):
        trial = tune.Trial(1)
        trial.begin([(range(length), None)])
        trial.observe(f"DONE 24 {length} 1 1 length{summary}")
        return not trial.failed

    assert accepted(32767, "")  # short legacy DONE
    assert not accepted(32768, ""), "missing reused and fresh counts"
    assert not accepted(131072, " 0 0 0 0 0 0 0 0.0"), "missing fresh count"
    assert accepted(32768, " 0 0 4096 0 0 0 0 0.0 28672 0 0 0.0")
    assert not accepted(32768, " 0 0 4096 0 0 0 0 0.0 28671 0 0 0.0")
    assert not accepted(32768, " 0 0 32768 0 0 0 0 0.0 0 0 0 0.0")


def verifier_and_cache():
    baseline = [(4, 0, [10, 11, 12], [-0.2, -0.3, -0.4]),
                (5, 1, [20, 21, 22], [-0.1, -0.2, -0.3])]
    check_reference(baseline, baseline)
    # Same tokens may keep different logprobs when slots, spec, or KV change.
    check_reference([(4, 0, [10, 11, 12], [-0.25, -0.35, -0.45]),
                     (5, 1, [20, 21, 22], [-0.15, -0.25, -0.35])], baseline)
    try:
        check_reference([(4, 0, [10, 11, 12], [-0.2, -0.3, -0.4]),
                         (5, 1, [20, 21, 99], [-0.1, -0.2, -0.3])], baseline)
    except Rejected as exc:
        assert str(exc) == "input or token mismatch"
    else:
        raise AssertionError("same-cache token drift must stay rejected")
    close = [(4, 0, [10, 11, 12], [-0.2, -0.3, -0.45]),
             (5, 1, [20, 21, 99], [-0.1, -0.2, -0.35])]
    check_reference(close, baseline, token_identity=False)
    try:
        check_reference([(4, 0, [10, 11, 12], [-0.2, -0.3, -0.4]),
                         (5, 1, [20, 21, 22], [-0.1, -0.2, -0.3 - LOGPROB_TOL - 0.01])],
                        baseline, token_identity=False)
    except Rejected as exc:
        assert str(exc) == "logprob distance exceeds baseline bound"
    else:
        raise AssertionError("a large logprob gap must still be rejected")
    try:
        check_reference([(9, 0, [10, 11, 12], [-0.2, -0.3, -0.4]),
                         (5, 1, [20, 21, 22], [-0.1, -0.2, -0.3])], baseline, token_identity=False)
    except Rejected as exc:
        assert str(exc) == "input or token mismatch"
    else:
        raise AssertionError("prompt length must still match")

    blobs = [bytes([i, i + 1, 255 - i]) for i in range(8)]

    class Cache:
        def __init__(self, slots):
            self.slots = slots
            self.live = {}
            self.order = []

        def get(self, expert):
            if expert not in self.live:
                if len(self.live) >= self.slots:
                    victim = self.order.pop(0)
                    del self.live[victim]
                self.live[expert] = bytes(blobs[expert])
            else:
                self.order.remove(expert)
            self.order.append(expert)
            return self.live[expert]

    def expert(blob, token):
        return (blob[0] * 3 + blob[1] * 5 + blob[2] + token) % 97

    def run(slots, route):
        cache = Cache(slots)
        return [sum(expert(cache.get(e), token) for e in step) % 97 for token, step in enumerate(route)]

    route = [(0, 3), (1, 4), (2, 5), (0, 6), (7, 1), (3, 4), (2, 0), (5, 7)]
    full = run(8, route)
    assert run(2, route) == full and run(3, route) == full
    # A torn reload changes the expert bytes and must not match the resident path.
    blobs[3] = bytes([9, 9, 9])
    assert run(2, route) != full


def mxfp4_scale(code):
    bits = (0x00200000 << code) if code < 2 else (code - 1) << 23
    return struct.unpack("<f", struct.pack("<I", bits))[0]


MXFP4_K = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
           0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0)


def mxfp4_row(codes, scale_code):
    raw = bytearray([scale_code])
    for i in range(0, 32, 2):
        raw.append((codes[i] & 15) | ((codes[i + 1] & 15) << 4))
    return bytes(raw)


def dequant_mxfp4(row):
    scale = mxfp4_scale(row[0])
    out = []
    for packed in row[1:]:
        out.append(scale * MXFP4_K[packed & 15])
        out.append(scale * MXFP4_K[packed >> 4])
    return out


def quant_q8_1_gpu(values):
    # Nano on-card decode: q8_1, round-to-nearest, scale amax/127.
    amax = max(abs(v) for v in values)
    scale = 0.0 if amax == 0 else amax / 127.0
    codes = [0 if scale == 0 else max(-127, min(127, int(round(v / scale)))) for v in values]
    return scale, codes


def quant_q8_0_cpu(values):
    # Off-card CPU MXFP4 dots use ggml Q8_0: fp16 scale, round away from zero.
    amax = max(abs(v) for v in values)
    scale = 0.0 if amax == 0 else amax / 127.0
    scale = struct.unpack("<e", struct.pack("<e", scale))[0]
    codes = []
    for v in values:
        if scale == 0:
            codes.append(0)
            continue
        q = v / scale
        codes.append(max(-127, min(127, int(q + 0.5) if q >= 0 else int(q - 0.5))))
    return scale, codes


def gemv_quant(weights, values, quant):
    out = []
    for row in weights:
        acc = 0.0
        for block in range(0, len(values), 32):
            scale, codes = quant(values[block:block + 32])
            decoded = dequant_mxfp4(row[block // 32])
            acc += scale * sum(w * q for w, q in zip(decoded, codes))
        out.append(acc)
    return out


def top1(logits):
    return max(range(len(logits)), key=lambda i: (logits[i], -i))


def mxfp4_cpu_gpu_gap():
    # Official Nano and uncensored unpinned Nano: BF16 projections, MXFP4 experts.
    # GPU decode quantizes activations to q8_1; the CPU off-card path uses Q8_0.
    cols, rows = 64, 8
    weights = []
    for r in range(rows):
        blocks = []
        for b in range(cols // 32):
            codes = [((r + b + i) % 15) for i in range(32)]
            blocks.append(mxfp4_row(codes, 126 + ((r + b) & 3)))
        weights.append(blocks)
    activations = [0.15 * ((i % 7) - 3) for i in range(cols)]
    gpu = gemv_quant(weights, activations, quant_q8_1_gpu)
    cpu = gemv_quant(weights, activations, quant_q8_0_cpu)
    gap = max(abs(a - b) for a, b in zip(gpu, cpu))
    agree = top1(gpu) == top1(cpu)
    assert agree, (gpu, cpu)
    assert gap < 0.05, gap
    torn = [list(row) for row in weights]
    torn[top1(gpu)] = [mxfp4_row([1] * 32, 130) for _ in torn[0]]
    torn_cpu = gemv_quant(torn, activations, quant_q8_0_cpu)
    torn_gap = max(abs(a - b) for a, b in zip(gpu, torn_cpu))
    assert torn_gap > max(gap * 8, 0.2), (gap, torn_gap)
    assert torn_gap > LOGPROB_TOL or top1(gpu) != top1(torn_cpu)
    print(f"mxfp4 q8_1 vs Q8_0 max_abs={gap:.6f} top1_agree={agree} torn_max_abs={torn_gap:.6f}")


def exl3_geometry_and_repeats():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "config.json").write_text(json.dumps({
            "text_config": {
                "hybrid_layer_pattern": "ME" * 28,
                "moe_num_experts": 512,
                "moe_num_experts_per_tok": 10,
                "moe_expert_latent_dim": 768,
                "moe_expert_hidden_dim": 4096,
            }
        }))
        (root / "quantization_config.json").write_text(json.dumps({
            "quant_method": "exl3", "bits": 3.12, "codebook": "mul1",
        }))
        assert not (root / "params.json").exists()
        layers, experts, routed = expert_shape(root, 2)
        assert (layers, experts, routed) == (29, 512, 10)
        sizes = expert_cache_sizes(root, layers, experts, routed)
        official = tuple(str(layers * max(routed, experts // d)) for d in (4, 2))
        assert sizes != official
        assert all(int(size) > int(base) for size, base in zip(sizes, official))
        assert all(int(size) <= layers * experts for size in sizes)
        configs = list(tune.candidates(
            tune.Settings(8192, 1, 2, "fp8", "0", "auto", 0), set(), "nano", root))
        assert configs and all(cfg.expert_cache for cfg in configs)

    tops = [[(10, -0.20), (11, -0.24)], [(11, -0.30), (12, -0.90)], [(12, -0.40), (13, -1.10)]]
    baseline = [(4, 0, [10, 11, 12], [-0.20, -0.30, -0.40], tops)]
    flipped = [(4, 0, [10, 99, 12], [-0.20, -0.34, -0.40],
                [[(10, -0.20), (11, -0.24)], [(99, -0.34), (11, -0.36)], [(12, -0.40), (13, -1.10)]])]
    lines = []
    check_reference(flipped, baseline, token_identity=False, log=lines.append, label="repeat")
    assert lines and "pos=1" in lines[0] and "tokens=99,11" in lines[0] and "top2_gap=" in lines[0]
    torn = [(4, 0, [10, 99, 12], [-0.20, -0.30 - LOGPROB_TOL - 0.2, -0.40],
             [[(10, -0.20), (11, -0.24)], [(99, -1.70), (11, -0.10)], [(12, -0.40), (13, -1.10)]])]
    try:
        check_reference(torn, baseline, token_identity=False)
    except Rejected as exc:
        assert str(exc) in ("input or token mismatch", "logprob distance exceeds baseline bound")
    else:
        raise AssertionError("a torn repeat must stay rejected")
    try:
        check_reference(flipped, baseline, token_identity=True)
    except Rejected as exc:
        assert str(exc) == "input or token mismatch"
    else:
        raise AssertionError("same-cache baseline comparison must still reject a flip")
    # Repeats of the baseline or of a same-cache trial still use the near-tie
    # rule, even though those trials keep token_identity against the baseline.
    check_reference(flipped, baseline, token_identity=False, log=lines.append, label="repeat")


class Fixture:
    def __init__(self, root):
        self.root = root
        self.cache = root / "cache"
        self.recipe = self.cache / "autotune.json"
        self.nano = root / "nano"
        self.muse = root / "muse"
        self.dual = root / "dual"
        self.assistant = root / "assistant"
        self.bin = root / "fake"
        shutil.copyfile(ROOT / "tests/fake_autotune_engine.py", self.bin)
        self.bin.chmod(0o755)
        smi = root / "nvidia-smi"
        smi.write_text('#!/bin/sh\necho "$GPU_ROW"\n')
        smi.chmod(0o755)
        write_official(self.nano)
        (self.nano / "params.json").write_text(PARAMS)
        plan.write_fixture_plan(self.nano)
        write_muse_http(self.muse)
        write_muse_http_dflash(self.dual, self.assistant)

    def run(self, *args, model=None, fault="", result=0, restart=False, change_bus=False):
        argv = ["--model-dir", str(model or self.nano), "--cache", str(self.cache),
                "--engine-bin", str(self.bin), *args]
        if model == self.dual:
            argv += ["--assistant", str(self.assistant)]
        self.work = self.root / "work"
        calls = self.root / "calls"
        self.dirs = self.root / "dirs"
        self.dirs.write_text("")
        calls.write_text("")
        self.work.write_text("")
        err = io.StringIO()
        with (patch.dict(os.environ, FAULT=fault), patch.object(server, "TextServer") as http,
              patch.object(server, "ensure_startup_plan", fixture_gate),
              contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO())):
            if restart or change_bus:
                def exercise_restart():
                    engine = http.call_args.args[1].engine
                    engine._restart_engine()
                    if not change_bus:
                        return
                    with patch.dict(os.environ, FAULT="bus"):
                        try:
                            engine._restart_engine()
                        except tune.EngineError:
                            assert engine.proc is None
                        else:
                            raise AssertionError("accepted different GPU on restart")
                http.return_value.serve_forever.side_effect = exercise_restart
            code = server.main(argv)
            self.log = err.getvalue()
            assert code == result, self.log
            self.service = http.call_args.args[1] if http.called else None
        rows = [json.loads(line) for line in calls.read_text().splitlines()]
        for pid, _ in rows:
            assert not Path(f"/proc/{pid}").exists(), f"child {pid} not reaped"
        assert all(not Path(d).exists() for d in self.dirs.read_text().splitlines())
        self.argv = [argv for _, argv in rows]
        if "--auto-tune" not in args:
            assert not self.work.read_text()
        return self.argv

    def launcher(self, *flags):
        capture = self.root / "capture.py"
        capture.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n")
        cmd = [LAUNCH, "--model-dir", self.nano, "--mock-engine", *flags]
        env = dict(os.environ, KESTREL_TEXT_SERVICE=str(capture))
        out = subprocess.run(cmd, check=True, text=True, capture_output=True, env=env)
        argv = json.loads(out.stdout)
        assert argv[:2] == ["--model-dir", str(self.nano)]
        argv.remove("--mock-engine")
        return argv[2:]

    def ready_deadlines(self):
        default = inspect.signature(tune.ProcessEngine).parameters["ready_timeout"].default
        start = tune.ProcessEngine._start
        events = []

        def record(engine):
            events.append((engine.trial is not None, engine.ready_timeout))
            return start(engine)

        with patch.object(tune.ProcessEngine, "_start", record):
            self.run(restart=True)
            self.run("--auto-tune", "--tune-budget", "2", change_bus=True)
            assert "saved autotune.json" in self.log, self.log
            self.run(change_bus=True)
            assert "hit" in self.log, self.log
            self.run(fault="bus", restart=True)
            assert "apply rejected" in self.log, self.log

        service = (False, default)
        benchmark = (True, tune.READY_SECONDS)
        assert events == [
            service, service,                  # original and restart
            benchmark, benchmark,              # baseline and challenger
            service, service, service,         # winner, restart, changed GPU rejected
            service, service, service,         # cache hit, restart, changed GPU rejected
            service, service, service,         # rejected apply, fallback and restart
        ], events

    def startup(self):
        with patch.dict(os.environ, XDG_CACHE_HOME=str(self.root)):
            dest = tune.recipe_path(self.nano, "nano", self.nano, None)
            assert dest == self.root / "kestrel/nano/autotune.json"
        flags = self.launcher("--auto-tune", "--vision", "--max-context", "16384")
        assert "--auto-tune" in flags and "--slots" not in flags
        calls = self.run(*flags)
        assert 10 <= len(calls) <= 25, self.log
        assert "winner=" in self.log and "throughput_tok_s=" in self.log and "ttft_ms=" in self.log
        assert all("--vision" in a and option(a, "--max-context") == "16384" for a in calls)
        assert {option(a, "--spec") for a in calls} == {"0", "2", "3", "4"}
        assert self.service.slots_n == 2 and self.service.spec == 2, self.log
        assert len(self.work.read_text().splitlines()) == (len(calls) - 1) * 6 * 3, self.log
        assert len(self.dirs.read_text().splitlines()) == (len(calls) - 1) * 9
        assert any(option(a, "--max-running") == "6" for a in calls)
        saved = self.recipe.read_bytes()
        assert str(self.root).encode() not in saved and b"GPU-" not in saved
        flags = self.launcher("--vision")
        assert "--max-context" not in flags
        assert self.run(*flags) == [calls[-1]]
        assert self.service.max_context == 16384 and "hit" in self.log
        assert self.run(*flags, change_bus=True) == [calls[-1]] * 3
        overrides = self.launcher("--slots", "1", "--max-context", "8192", "--spec", "0", "--vision")
        a, = self.run(*overrides)
        assert "--max-running" not in a and option(a, "--kv") == "fp8"
        assert option(a, "--spec") == "0" and option(a, "--max-context") == "8192"
        assert "manual overrides" in self.log and self.recipe.read_bytes() == saved
        a, = self.run("--vision", "--kv-resident", "host")
        assert option(a, "--kv-resident") == "host" and option(a, "--max-running") == "2"

        for fault in ("bus", "kv", "slots", "fallback"):
            a, b = self.run("--vision", "--spec", "0", fault=fault)
            assert "--kv" in a and "--kv" not in b and option(b, "--spec") == "0"
            assert "apply rejected" in self.log
        assert self.recipe.read_bytes() == saved

    def invalidation(self):
        def miss(*args):
            a, = self.run(*args)
            assert "--kv" not in a and "rejected" in self.log, self.log

        miss()  # different Vision requirement
        miss("--vision", "--max-tokens", "42")
        with patch.dict(os.environ, GPU_ROW=GPU.replace("32768", "16384")):
            miss("--vision")
        with patch.dict(os.environ, GPU_ROW="unknown"):
            miss("--vision", "--auto-tune")
        old = self.bin.read_bytes()
        self.bin.write_bytes(old + b"\n")
        miss("--vision")
        self.bin.write_bytes(old)
        file = self.nano / "execution.kplan"
        old = file.read_bytes()
        file.write_bytes(old + b"\n")
        miss("--vision")
        file.write_bytes(old)
        (self.nano / "params.json").write_text("{}")
        assert not self.run("--vision", "--auto-tune", result=2)
        plan.write_fixture_plan(self.nano)
        miss("--vision")
        assert not self.run("--spec", "2", result=2)
        (self.nano / "params.json").write_text(PARAMS)
        plan.write_fixture_plan(self.nano)
        saved = self.recipe.read_bytes()
        obj = json.loads(saved)
        for bad in (b"{", b"[]", b"x"*4097, saved.replace(b'"version":2', b'"version":1'),
                    b'{"version":1,' + saved[1:], b'{"extra":true,' + saved[1:]):
            self.recipe.write_bytes(bad)
            miss("--vision")
        for field, value in (("kv", "fp16"), ("kv_resident", "auto"), ("slots", True),
                             ("expert_cache", 1), ("pool_workers", True), ("expert_cache", "-1"),
                             ("pool_workers", 1025), ("slots", 0), ("max_context", 1), ("spec", 2.0), ("spec", 5)):
            settings = tune.Settings(**{**obj["settings"], field: value})
            self.recipe.write_bytes(plan.encode(tune.document(obj["identity"], settings, tune.Workload(**obj["workload"]))))
            miss("--vision")
        self.recipe.write_bytes(saved)

    def failures(self):
        saved = self.recipe.read_bytes()
        started = time.monotonic()
        with patch.object(tune, "WORK_SECONDS", 1), patch.object(tune, "READY_SECONDS", 0.6):
            calls = self.run("--auto-tune", "--expert-cache", "auto", "--pool-workers", "0", fault="mixed")
            assert len(calls) >= 8 and "no valid challenger" in self.log, self.log
            assert "--kv" not in calls[-1]
            for fault in ("silent", "empty", "stop", "error", "short", "truncated", "serial"):
                args = ["--slots", "2"] if fault == "serial" else []
                a, b = self.run("--auto-tune", *args, fault=fault)
                assert "--kv" not in b and "no reliable baseline" in self.log, self.log
        assert time.monotonic() - started < 20 and self.recipe.read_bytes() == saved
        pinned = ["--auto-tune", "--expert-cache", "0", "--pool-workers", "0", "--slots", "1", "--spec", "0", "--kv", "fp8",
                  "--kv-resident", "0", "--max-context", "8192"]
        with patch.object(plan.os, "replace", side_effect=PermissionError):
            a, b = self.run(*pinned)
            assert a == b and "--max-running" not in a and option(a, "--spec") == "0"
            assert "save failed" in self.log and self.recipe.read_bytes() == saved
        with patch.object(tune, "recipe_path", side_effect=AssertionError):
            assert not self.run("--auto-tune", "--mock-engine")
            assert not self.run("--auto-tune", "--check")
            for args in (("--slots", "0"), ("--kv", "int8"), ("--kv-resident", "auto"),
                         ("--max-context", "0"), ("--spec", "-1")):
                assert not self.run(*args, result=2)
        subprocess.run([LAUNCH, "--model-dir", self.nano, "--mock-engine", "--auto-tune", "--check"],
                       check=True, capture_output=True)
        assert self.recipe.read_bytes() == saved

    def near_tie_repeats(self):
        saved = self.recipe.read_bytes()
        # Pin every axis so the baseline is the only trial. Its token_identity
        # flag stays true, which used to reject a greedy near-tie between rounds.
        pinned = ["--auto-tune", "--expert-cache", "0", "--pool-workers", "0", "--slots", "1",
                  "--spec", "2", "--kv", "fp8", "--kv-resident", "0", "--max-context", "8192"]
        self.run(*pinned, fault="near-tie-repeat")
        assert "no reliable baseline" not in self.log, self.log
        assert "repeat request=" in self.log and "top2_gap=" in self.log, self.log
        assert "saved autotune.json" in self.log, self.log
        self.run(*pinned, fault="torn-repeat")
        assert "no reliable baseline" in self.log and "using original settings" in self.log, self.log
        assert "repeat request=" in self.log, self.log
        self.recipe.write_bytes(saved)

    def resource_cross(self):
        fixed = ["--spec", "2", "--slots", "1", "--kv-resident", "0"]
        with patch.object(tune, "cpu_resources", return_value=(3, "fixture")):
            argv = self.run("--auto-tune", *fixed, fault="cross")
            choices = [(option(a, "--expert-cache"), option(a, "--pool-workers")) for a in argv]
            assert len(set(choices[:-1])) == 9 and choices[0] == ("auto", "0")
            assert ("3712", "0") in choices and ("auto", "1") in choices
            assert choices[-1] == ("3712", "1"), self.log
            assert "expert_slots=3712" in self.log and "startup_workers=1" in self.log
            saved = self.recipe.read_bytes()
            assert self.run(change_bus=True) == [argv[-1]] * 3
            manual = self.launcher("--expert-cache", "auto", "--pool-workers", "0")
            a, = self.run(*manual)
            assert option(a, "--expert-cache") == "auto" and option(a, "--pool-workers") == "0"
            a, = self.run("--expert-cache", "0")
            assert option(a, "--expert-cache") == "0" and option(a, "--pool-workers") == "1"
            for fault in ("workers", "experts", "no-experts", "no-pool"):
                a, b = self.run(fault=fault)
                assert "--pool-workers" not in b and "apply rejected" in self.log
            assert self.recipe.read_bytes() == saved
        with patch.object(tune, "cpu_resources", return_value=(2, "changed")):
            a, = self.run()
            assert "--expert-cache" not in a and "rejected" in self.log
        for flag, value in (("--expert-cache", "auto"), ("--pool-workers", "0")):
            assert not self.run(flag, value, "--check", model=self.muse, result=2)
            bad = subprocess.run([LAUNCH, "--model-dir", self.muse, "--mock-engine", "--check",
                                  flag, value], capture_output=True)
            assert bad.returncode and b"Nano only" in bad.stderr
        for flag, value in (("--expert-cache", "-2"), ("--expert-cache", "bogus"), ("--expert-cache", "1"),
                            ("--pool-workers", "1025"), ("--tune-budget", "1"),
                            ("--tune-timeout", "0"), ("--tune-prompt-tokens", "8192")):
            assert not self.run("--auto-tune", flag, value, result=2)
            bad = subprocess.run([LAUNCH, "--model-dir", self.nano, "--mock-engine", "--check",
                                  "--auto-tune", flag, value], capture_output=True)
            assert bad.returncode and flag.encode() in bad.stderr

    def full_load(self):
        for model, length, mixed in ((self.nano, 32768, True), (self.muse, 131072, True),
                                     (self.nano, 262144, False)):
            flags = ["--auto-tune", "--tune-prompt-tokens", str(length), "--max-context", str(length+26),
                     "--slots", "6", "--tune-budget", "2", "--tune-timeout", "45"]
            if mixed:
                flags.append("--vision")
            if model == self.nano:
                flags = self.launcher(*flags, "--expert-cache", "auto", "--pool-workers", "1")
            calls = self.run(*flags, model=model)
            assert len(calls) == 3 and "saved autotune.json" in self.log, self.log
            assert all(option(a, "--max-running") == "6" for a in calls)
            if model == self.nano:
                assert all(option(a, "--expert-cache") == "auto" and option(a, "--pool-workers") == "1"
                           for a in calls)
            jobs = [line.split() for line in self.work.read_text().splitlines()]
            assert len(jobs) == 36 and all(int(row[2]) == length for row in jobs)
            for i in range(0, len(jobs), 6):
                batch = jobs[i:i+6]
                assert sum(row[1] == "BGENI" for row in batch) == (3 if mixed else 0)
                assert sum(row[3] == "True" for row in batch) == 5
            assert "enc_ms=" in self.log and f"prompt_tokens=[{length}" in self.log
            assert len(self.dirs.read_text().splitlines()) == (18 if mixed else 0)
            normal = ["--vision"] if mixed else []
            assert self.run(*normal, model=model) == [calls[-1]]
            assert self.service.max_context == length+26 and self.service.slots_n == 6
            for flag, value in (("--tune-prompt-tokens", "0"), ("--tune-budget", "3"),
                                ("--tune-timeout", "46"), ("--max-context", "8192")):
                b, = self.run(*normal, flag, value, model=model)
                assert "--kv" not in b and "rejected" in self.log

        saved = self.recipe.read_bytes()
        for fault in ("serial", "slots", "truncated", "enc-hang", "empty-emb", "enc-error", "image-error"):
            a, b = self.run("--auto-tune", "--vision", "--slots", "6",
                            "--tune-timeout", "1", fault=fault)
            assert "no reliable baseline" in self.log, self.log
            assert option(b, "--max-running") == "6" and "--vision" in b
            assert self.recipe.read_bytes() == saved
        self.run("--auto-tune", "--slots", "6", fault="capacity", result=2)
        assert "fallback cannot grant manual --slots" in self.log and self.service is None
        assert not self.run("--auto-tune", "--max-context", "32768", "--tune-prompt-tokens", "32768", result=2)
        a, b = self.run("--auto-tune", "--vision", "--slots", "6", model=self.muse, fault="enc-error")
        assert "no reliable baseline" in self.log and self.recipe.read_bytes() == saved

    def muse_cases(self):
        calls = self.run("--auto-tune", "--slots", "1", model=self.muse)
        assert {option(a, "--kv") for a in calls} == {"fp16", "fp8", "int8", "nvfp4"}
        assert {option(a, "--kv-resident") for a in calls} == {"host", "0", "auto"}
        assert all(option(a, "--spec") == "0" for a in calls)
        assert not self.run("--spec", "2", model=self.muse, result=2)
        a, = self.run(model=self.dual)
        assert "--kv" not in a and "rejected" in self.log
        calls = self.run("--auto-tune", "--kv", "int8", "--kv-resident", "host",
                         "--slots", "1", "--vision", model=self.dual)
        assert {option(a, "--spec") for a in calls} == {"0", "4", "8", "16"}, self.log
        assert all(option(a, "--kv") == "int8" and option(a, "--kv-resident") == "host"
                   and "--vision" in a for a in calls)
        a, = self.run("--vision", "--kv", "fp16", "--kv-resident", "0", "--spec", "0", model=self.dual)
        assert option(a, "--kv") == "fp16" and option(a, "--kv-resident") == "0"
        assert self.service.dflash == "off" and self.service.spec == 0
        saved = self.recipe.read_bytes()
        self.run("--auto-tune", "--spec", "16", model=self.dual, fault="drafter")
        assert self.recipe.read_bytes() == saved and "no reliable baseline" in self.log

    def close_paths(self):
        def launch(fault):
            env = {"FAULT": fault}
            with patch.dict(os.environ, env):
                return ProcessEngine(str(self.bin), str(self.nano), spec=0, ready_timeout=5,
                                     cache_dir=str(self.cache), family="nano", trial=tune.Trial(1),
                                     kv="fp8", expert_cache="auto", pool_workers=0)

        engine = launch("slow-close")
        pid = engine.proc.pid
        started = time.monotonic()
        engine.close()
        elapsed = time.monotonic() - started
        assert engine.proc is None and not Path(f"/proc/{pid}").exists()
        assert elapsed >= 3, elapsed
        assert elapsed < CLOSE_QUIT_SECONDS + 2, elapsed

        engine = launch("ignore-quit")
        pid = engine.proc.pid
        started = time.monotonic()
        engine.close()
        elapsed = time.monotonic() - started
        assert engine.proc is None and not Path(f"/proc/{pid}").exists()
        assert elapsed >= CLOSE_QUIT_SECONDS, elapsed
        assert elapsed < CLOSE_QUIT_SECONDS + 5, elapsed

        engine = launch("")
        proc = engine.proc
        waits = {"n": 0}
        real_wait = proc.wait

        def flaky_wait(timeout=None):
            waits["n"] += 1
            if waits["n"] == 1:
                raise subprocess.TimeoutExpired(proc.args, timeout)
            return real_wait(timeout=timeout)

        proc.wait = flaky_wait
        engine.close()
        assert engine.proc is None
        assert waits["n"] >= 2


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GPU_ROW=GPU,
                                                          PATH=tmp + os.pathsep + os.environ["PATH"]):
        fixture = Fixture(Path(tmp))
        done_evidence()
        verifier_and_cache()
        mxfp4_cpu_gpu_gap()
        exl3_geometry_and_repeats()
        fixture.close_paths()
        fixture.ready_deadlines()
        fixture.startup()
        fixture.invalidation()
        fixture.failures()
        fixture.near_tie_repeats()
        fixture.muse_cases()
        fixture.resource_cross()
        fixture.full_load()
    print("PASS auto-tune")
