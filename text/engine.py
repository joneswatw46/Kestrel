"""Single-slot engines for the Kestrel text service.

MockEngine is deterministic and needs no GPU. ProcessEngine talks to the
Basalt `--serve` line protocol against an official directory.
"""
from __future__ import annotations

import os
import selectors
import subprocess
import threading
import time


class EngineError(RuntimeError):
    """The engine failed or refused a request."""


def mock_reply_ids(tokenizer, script: str) -> list[int]:
    """Encode a mock reply. `[THINK]...[/THINK]` becomes official control IDs."""
    if script.startswith("[THINK]") and "[/THINK]" in script:
        reason, answer = script[len("[THINK]"):].split("[/THINK]", 1)
        ids = [tokenizer.think]
        ids.extend(tokenizer.encode_text(reason))
        ids.append(tokenizer.think_end)
        ids.extend(tokenizer.encode_text(answer))
        return ids
    return tokenizer.encode_text(script)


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
        self.last_finish = "stop"
        self.eos = tokenizer.eos

    def reset(self) -> None:
        self.dirty = False
        self.cancelled_tail = []
        self.last_finish = "stop"

    def generate(self, ids: list[int], max_new: int, cancel: threading.Event):
        if self.dirty:
            # A cancelled reply leaked into the next request.
            for token in self.cancelled_tail:
                yield token
        self.last_prompt = list(ids)
        script = self.scripts[min(self.turns, len(self.scripts) - 1)]
        self.turns += 1
        if script == "ENGINE-ERROR":
            self.last_finish = "error"
            raise EngineError("mock engine failed")
        tokens = mock_reply_ids(self.tok, script) + [self.eos]
        produced: list[int] = []
        finished = False
        self.last_finish = "stop"
        try:
            for token in tokens[:max_new]:
                if cancel.is_set():
                    self.dirty = True
                    self.cancelled_tail = produced or tokens[:1]
                    self.last_finish = "cancel"
                    return
                if self.delay:
                    time.sleep(self.delay)
                if cancel.is_set():
                    self.dirty = True
                    self.cancelled_tail = produced or [token]
                    self.last_finish = "cancel"
                    return
                produced.append(token)
                if token == self.eos:
                    finished = True
                yield token
                if token == self.eos:
                    return
            finished = True
            if not produced or produced[-1] != self.eos:
                self.last_finish = "length"
        finally:
            if not finished:
                self.dirty = True
                self.cancelled_tail = produced or tokens[:1]
                if self.last_finish == "stop":
                    self.last_finish = "cancel"


class ProcessEngine:
    """One resident `basalt --model DIR --serve --spec 0` process."""

    def __init__(self, engine_bin: str, model_dir: str, spec: int = 0):
        if spec != 0:
            raise EngineError("Phase 4 text service requires --spec 0")
        self.engine_bin = engine_bin
        self.model_dir = model_dir
        self.proc: subprocess.Popen[str] | None = None
        self.lock = threading.Lock()
        self.last_finish = "stop"
        self._stderr_tail: list[str] = []
        self._start()

    def _drain_stderr(self) -> None:
        if self.proc is None or self.proc.stderr is None:
            return
        for line in self.proc.stderr:
            self._stderr_tail.append(line)
            if len(self._stderr_tail) > 200:
                self._stderr_tail.pop(0)

    def _stderr_text(self) -> str:
        return "".join(self._stderr_tail).strip()

    def _start(self) -> None:
        cmd = [self.engine_bin, "--model", self.model_dir, "--serve", "--spec", "0"]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=os.environ.copy())
        assert self.proc.stdout is not None
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        deadline = time.time() + 900
        selector = selectors.DefaultSelector()
        selector.register(self.proc.stdout, selectors.EVENT_READ)
        try:
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    raise EngineError(f"engine exited before READY: {self._stderr_text()}")
                remaining = max(0.0, deadline - time.time())
                if not selector.select(timeout=min(1.0, remaining)):
                    continue
                line = self.proc.stdout.readline()
                if not line:
                    raise EngineError(f"engine exited before READY: {self._stderr_text()}")
                if line.startswith("READY "):
                    return
        finally:
            selector.close()
        raise EngineError("engine did not become READY")

    def reset(self) -> None:
        # STOP/DONE already returned the solo session to a fresh request.
        self.last_finish = "stop"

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
            self.last_finish = "stop"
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
                        fields = line.split()
                        if len(fields) >= 6:
                            self.last_finish = fields[5]
                        elif stopped:
                            self.last_finish = "cancel"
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
                            if line.startswith("DONE "):
                                fields = line.split()
                                if len(fields) >= 6:
                                    self.last_finish = fields[5]
                            break
