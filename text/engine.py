"""Single-slot engines for the Kestrel text service.

MockEngine is deterministic and needs no GPU. ProcessEngine talks to the
Basalt `--serve` line protocol against an official directory.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path


class EngineError(RuntimeError):
    """The engine failed or refused a request."""


class MockEngine:
    """Scripted token engine. After cancel, reset() must run before reuse."""

    def __init__(self, tokenizer, scripts: list[str] | None = None, delay_s: float = 0.0,
                 max_context: int = 8192):
        self.tok = tokenizer
        self.scripts = scripts or ["hello"]
        self.delay = delay_s
        self.max_context = max_context
        self.turns = 0
        self.dirty = False
        self.cancelled_tail: list[int] = []
        self.last_prompt: list[int] = []
        self.eos = tokenizer.eos

    def reset(self) -> None:
        self.dirty = False
        self.cancelled_tail = []

    def generate(self, ids: list[int], max_new: int, cancel: threading.Event):
        if len(ids) > self.max_context:
            raise EngineError(f"prompt has {len(ids)} tokens, max context is {self.max_context}")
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

    def __init__(self, engine_bin: str, model_dir: str, spec: int = 0, max_context: int = 8192):
        if spec != 0:
            raise EngineError("Phase 4 text service requires --spec 0")
        if max_context < 1024 or max_context > 1048576:
            raise EngineError("--max-context is outside 1,024 .. 1,048,576")
        self.engine_bin = engine_bin
        self.model_dir = model_dir
        self.max_context = max_context
        self.proc: subprocess.Popen[str] | None = None
        self.lock = threading.Lock()
        self._stderr_tail: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self._start()

    def _drain_stderr(self) -> None:
        if self.proc is None or self.proc.stderr is None:
            return
        log_path = os.environ.get("KESTREL_ENGINE_LOG")
        logf = open(log_path, "a", encoding="utf-8") if log_path else None
        try:
            for line in self.proc.stderr:
                self._stderr_tail.append(line)
                if len(self._stderr_tail) > 400:
                    self._stderr_tail = self._stderr_tail[-200:]
                if logf:
                    logf.write(line)
                    logf.flush()
                else:
                    sys.stderr.write(line)
        finally:
            if logf:
                logf.close()

    def _start(self) -> None:
        cmd = [self.engine_bin, "--model", self.model_dir, "--serve", "--spec", "0",
               "--max-context", str(self.max_context)]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=os.environ.copy())
        assert self.proc.stdout is not None
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        deadline = time.time() + 900
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                if self._stderr_thread:
                    self._stderr_thread.join(timeout=2)
                err = "".join(self._stderr_tail).strip()
                raise EngineError(f"engine exited before READY: {err}")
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
        if len(ids) > self.max_context:
            raise EngineError(f"prompt has {len(ids)} tokens, max context is {self.max_context}")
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
