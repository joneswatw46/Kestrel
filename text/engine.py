"""Single-slot engines for the Kestrel text service.

MockEngine is deterministic and needs no GPU. ProcessEngine talks to the
Basalt `--serve` line protocol against an official directory.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path


class EngineError(RuntimeError):
    """The engine failed or refused a request."""


class MockEngine:
    """Scripted token engine. After cancel, reset() must run before reuse."""

    def __init__(self, tokenizer, scripts: list[str] | None = None, delay_s: float = 0.0):
        self.tok = tokenizer
        self.scripts = scripts or ["hello"]
        self.delay = delay_s
        self.turns = 0
        self.dirty = False
        self.cancelled_tail: list[int] = []
        self.last_prompt: list[int] = []
        self.eos = tokenizer.eos

    def reset(self) -> None:
        self.dirty = False
        self.cancelled_tail = []

    def generate(self, ids: list[int], max_new: int, cancel: threading.Event):
        if self.dirty:
            # A cancelled reply leaked into the next request.
            for token in self.cancelled_tail:
                yield token
        self.last_prompt = list(ids)
        script = self.scripts[min(self.turns, len(self.scripts) - 1)]
        self.turns += 1
        tokens = self.tok.encode_text(script) + [self.eos]
        produced: list[int] = []
        finished = False
        try:
            for token in tokens[:max_new]:
                if cancel.is_set():
                    self.dirty = True
                    self.cancelled_tail = produced or tokens[:1]
                    return
                if self.delay:
                    time.sleep(self.delay)
                if cancel.is_set():
                    self.dirty = True
                    self.cancelled_tail = produced or [token]
                    return
                produced.append(token)
                yield token
                if token == self.eos:
                    finished = True
                    return
            finished = True
        finally:
            if not finished:
                self.dirty = True
                self.cancelled_tail = produced or tokens[:1]


class ProcessEngine:
    """One resident `basalt --model DIR --serve --spec 0` process."""

    def __init__(self, engine_bin: str, model_dir: str, spec: int = 0):
        if spec != 0:
            raise EngineError("Phase 4 text service requires --spec 0")
        self.engine_bin = engine_bin
        self.model_dir = model_dir
        self.proc: subprocess.Popen[str] | None = None
        self.lock = threading.Lock()
        self._start()

    def _start(self) -> None:
        cmd = [self.engine_bin, "--model", self.model_dir, "--serve", "--spec", "0"]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=os.environ.copy())
        assert self.proc.stdout is not None
        deadline = time.time() + 900
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise EngineError(f"engine exited before READY: {err.strip()}")
            if line.startswith("READY "):
                return
        raise EngineError("engine did not become READY")

    def reset(self) -> None:
        # STOP/DONE already returned the solo session to a fresh request.
        return

    def close(self) -> None:
        if self.proc and self.proc.poll() is None and self.proc.stdin:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            except OSError:
                pass
            self.proc.terminate()

    def generate(self, ids: list[int], max_new: int, cancel: threading.Event):
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise EngineError("engine is not running")
        payload = f"GEN {int(max_new)} " + ",".join(str(int(t)) for t in ids) + "\n"
        with self.lock:
            self.proc.stdin.write(payload)
            self.proc.stdin.flush()
            stopped = False
            finished = False
            try:
                while True:
                    if cancel.is_set() and not stopped:
                        self.proc.stdin.write("STOP\n")
                        self.proc.stdin.flush()
                        stopped = True
                    line = self.proc.stdout.readline()
                    if not line:
                        raise EngineError("engine closed during generation")
                    line = line.strip()
                    if line.startswith("T "):
                        if not stopped:
                            yield int(line.split()[1])
                        continue
                    if line.startswith("DONE ") or line.startswith("ERR "):
                        finished = True
                        if line.startswith("ERR "):
                            raise EngineError(line[4:])
                        return
            finally:
                if not finished and self.proc.stdin and self.proc.stdout:
                    if not stopped:
                        try:
                            self.proc.stdin.write("STOP\n")
                            self.proc.stdin.flush()
                        except OSError:
                            pass
                    while True:
                        line = self.proc.stdout.readline()
                        if not line or line.startswith("DONE ") or line.startswith("ERR "):
                            break
