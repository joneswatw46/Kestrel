#!/usr/bin/env python3
"""CPU-only startup, real pipes and timing, synthetic plans and devices."""
import contextlib
import io
import json
import os
import shutil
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

LAUNCH = Path(sys.argv[1]).resolve()
GPU = "00000000:01:00.0, GPU-12345678-1234-1234-1234-123456789012, 32768, 580.01"


def fixture_gate(model, cache, *, pin_official, assistant_dir):
    # Keep the full KIR, lock, KPlan, tensor and assistant checks for synthetic files.
    return plan.ensure_startup_plan(model, cache, pin_official=False, assistant_dir=assistant_dir)


def option(argv, key, default=None):
    return argv[argv.index(key)+1] if key in argv else default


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
        (self.nano / "params.json").write_text('{"mtp":{"n_layers":1}}')
        plan.write_fixture_plan(self.nano)
        write_muse_http(self.muse)
        write_muse_http_dflash(self.dual, self.assistant)

    def run(self, *args, model=None, fault="", result=0, restart=False):
        argv = ["--model-dir", str(model or self.nano), "--cache", str(self.cache),
                "--engine-bin", str(self.bin), *args]
        if model == self.dual:
            argv += ["--assistant", str(self.assistant)]
        self.work = self.root / "work"
        calls = self.root / "calls"
        calls.write_text("")
        self.work.write_text("")
        err = io.StringIO()
        with (patch.dict(os.environ, FAULT=fault), patch.object(server, "TextServer") as http,
              patch.object(server, "ensure_startup_plan", fixture_gate),
              contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO())):
            if restart:
                def exercise_restart():
                    engine = http.call_args.args[1].engine
                    engine._restart_engine()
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

    def startup(self):
        with patch.dict(os.environ, XDG_CACHE_HOME=str(self.root)):
            dest = tune.recipe_path(self.nano, "nano", self.nano, None)
            assert dest == self.root / "kestrel/nano/autotune.json"
        flags = self.launcher("--auto-tune", "--vision", "--max-context", "16384")
        assert "--auto-tune" in flags and "--slots" not in flags
        calls = self.run(*flags)
        assert len(calls) == 8, self.log
        assert "winner=" in self.log and "throughput_tok_s=" in self.log and "ttft_ms=" in self.log
        assert all("--vision" in a and option(a, "--max-context") == "16384" for a in calls)
        assert {option(a, "--spec") for a in calls} == {"0", "2", "3", "4"}
        assert self.service.slots_n == 2 and self.service.spec == 2, self.log
        assert len(self.work.read_text().splitlines()) == 7 * 4 * 3
        saved = self.recipe.read_bytes()
        assert str(self.root).encode() not in saved and b"GPU-" not in saved
        flags = self.launcher("--vision")
        assert "--max-context" not in flags
        assert self.run(*flags) == [calls[-1]]
        assert self.service.max_context == 16384 and "hit" in self.log
        assert self.run(*flags, restart=True) == [calls[-1]] * 3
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
        (self.nano / "params.json").write_text('{"mtp":{"n_layers":1}}')
        plan.write_fixture_plan(self.nano)
        saved = self.recipe.read_bytes()
        obj = json.loads(saved)
        for bad in (b"{", b"[]", b"x"*4097, saved.replace(b'"version":1', b'"version":0'),
                    b'{"version":1,' + saved[1:], b'{"extra":true,' + saved[1:]):
            self.recipe.write_bytes(bad)
            miss("--vision")
        for field, value in (("kv", "fp16"), ("kv_resident", "auto"), ("slots", True),
                             ("slots", 0), ("max_context", 1), ("spec", 2.0), ("spec", 5)):
            settings = tune.Settings(**{**obj["settings"], field: value})
            self.recipe.write_bytes(plan.encode(tune.document(obj["identity"], settings)))
            miss("--vision")
        self.recipe.write_bytes(saved)

    def failures(self):
        saved = self.recipe.read_bytes()
        started = time.monotonic()
        with patch.object(tune, "WORK_SECONDS", 0.6), patch.object(tune, "READY_SECONDS", 0.6):
            calls = self.run("--auto-tune", fault="mixed")
            assert len(calls) == 8 and "no valid challenger" in self.log, self.log
            assert "--kv" not in calls[-1]
            for fault in ("silent", "empty", "stop", "error", "short", "truncated", "serial"):
                args = ["--slots", "2"] if fault == "serial" else []
                a, b = self.run("--auto-tune", *args, fault=fault)
                assert "--kv" not in b and "no reliable baseline" in self.log, self.log
        assert time.monotonic() - started < 20 and self.recipe.read_bytes() == saved
        pinned = ["--auto-tune", "--slots", "1", "--spec", "0", "--kv", "fp8",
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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, GPU_ROW=GPU,
                                                          PATH=tmp + os.pathsep + os.environ["PATH"]):
        fixture = Fixture(Path(tmp))
        fixture.startup()
        fixture.invalidation()
        fixture.failures()
        fixture.muse_cases()
    print("PASS auto-tune")
