"""Single-slot engines for the Kestrel text service.

MockEngine is deterministic and needs no GPU. ProcessEngine talks to the
Basalt `--serve` line protocol against an official directory.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from text.muse_template import render_atem
from text.vision import concat_embeddings, decode_data_url, parse_enc_ok


class EngineError(RuntimeError):
    """The engine failed or refused a request."""


def mock_reply_ids(tokenizer, script: str) -> list[int]:
    """Encode a mock reply. `[THINK]...[/THINK]` becomes official control IDs."""
    tool_name = None
    tool_args = "{}"
    if script.startswith("[TOOL_CALL]") and "[ARGS]" in script:
        rest = script[len("[TOOL_CALL]"):]
        tool_name, tool_args = rest.split("[ARGS]", 1)
        tool_name = tool_name.strip()
        tool_args = tool_args.strip() or "{}"
    if getattr(tokenizer, "family", "") == "muse":
        message = tokenizer.special_text[tokenizer.message]
        if tool_name:
            try:
                args = json.loads(tool_args)
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            rendered = f" to={tool_name}{message}{render_atem(tool_name, args)}"
            return tokenizer.encode_prompt(rendered)
        if script.startswith("[THINK]") and "[/THINK]" in script:
            reason, answer = script[len("[THINK]"):].split("[/THINK]", 1)
            rendered = (
                f" to=self{message}{reason}"
                f"{tokenizer.special_text[tokenizer.eom]}"
                f"{tokenizer.special_text[tokenizer.start]}assistant to=user"
                f"{message}{answer}"
            )
            return tokenizer.encode_prompt(rendered)
        rendered = (
            f" to=user{message}{script}"
        )
        return tokenizer.encode_prompt(rendered)
    if tool_name:
        if tokenizer.tool_calls is None or tokenizer.tool_args is None:
            raise EngineError("tekken.json has no tool-call special tokens")
        ids = [tokenizer.tool_calls]
        ids.extend(tokenizer.encode_text(tool_name))
        ids.append(tokenizer.tool_args)
        ids.extend(tokenizer.encode_text(tool_args))
        return ids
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

    def __init__(self, tokenizer, scripts: list[str] | None = None, delay_s: float = 0.0,
                 max_context: int = 8192, vision: bool = False):
        self.tok = tokenizer
        self.scripts = scripts or ["hello"]
        self.delay = delay_s
        self.max_context = max_context
        self.vision = vision
        self.turns = 0
        self.dirty = False
        self.cancelled_tail: list[int] = []
        self.last_prompt: list[int] = []
        self.last_images: list[str] = []
        self.last_finish = "stop"
        self.eos = tokenizer.eos
        self.mock_image_rows = 4

    def reset(self) -> None:
        self.dirty = False
        self.cancelled_tail = []
        self.last_finish = "stop"

    def encode_images(self, urls: list[str]) -> tuple[list[int], str | None]:
        if not self.vision:
            raise EngineError("vision is off")
        if self.scripts and self.scripts[0] == "ENCODE-ERROR":
            raise EngineError("mock encoder failed")
        for url in urls:
            decode_data_url(url)
        self.last_images = list(urls)
        return [self.mock_image_rows] * len(urls), None

    def generate(self, ids: list[int], max_new: int, cancel: threading.Event,
                 embeddings: str | None = None):
        if len(ids) > self.max_context:
            raise EngineError(f"prompt has {len(ids)} tokens, max context is {self.max_context}")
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
    """One resident `basalt --model DIR --serve --spec N` process."""

    def __init__(self, engine_bin: str, model_dir: str, spec: int = 0, ready_timeout: float = 900,
                 cache_dir: str | None = None, max_context: int = 8192, vision: bool = False,
                 encode_timeout: float = 300, assistant_dir: str | None = None):
        if not isinstance(spec, int) or isinstance(spec, bool) or spec < 0:
            raise EngineError("--spec must be a non-negative integer")
        if max_context < 1024 or max_context > 1048576:
            raise EngineError("--max-context is outside 1,024 .. 1,048,576")
        self.engine_bin = engine_bin
        self.model_dir = model_dir
        self.spec = spec
        self.cache_dir = cache_dir
        self.max_context = max_context
        self.ready_timeout = ready_timeout
        self.vision = vision
        self.encode_timeout = encode_timeout
        self.assistant_dir = assistant_dir
        self._vision_dir: tempfile.TemporaryDirectory[str] | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.lock = threading.Lock()
        self.last_finish = "stop"
        self._stderr_tail: list[str] = []
        self._stderr_lock = threading.Lock()
        self._stdout_q: queue.Queue[str | None] = queue.Queue()
        self._stdout_eof = False
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._drafter_evidence: list[str] = []
        self.drafter_load: list[str] = []
        self._start()

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        keys = ("drafter", "dflash", "native assistant")
        for line in proc.stderr:
            if proc is not self.proc:
                return
            stripped = line.strip()
            with self._stderr_lock:
                self._stderr_tail.append(line)
                if len(self._stderr_tail) > 200:
                    self._stderr_tail.pop(0)
                # Load progress prints hundreds of later stderr lines. Keep
                # drafter evidence off the rolling diagnostic tail.
                if stripped and any(key in stripped.lower() for key in keys):
                    self._drafter_evidence.append(stripped)

    def _drain_stdout(self, proc: subprocess.Popen[str], out_q: queue.Queue[str | None]) -> None:
        if proc.stdout is None:
            out_q.put(None)
            return
        try:
            for line in proc.stdout:
                out_q.put(line)
        finally:
            out_q.put(None)

    def _stderr_text(self) -> str:
        with self._stderr_lock:
            return "".join(self._stderr_tail).strip()

    def drafter_load_evidence(self) -> list[str]:
        """Engine lines that show the Muse DFlash2 drafter was bound or loaded."""
        with self._stderr_lock:
            return list(self._drafter_evidence)

    def _drafter_evidence_complete(self, evidence: list[str]) -> bool:
        if not self.assistant_dir or self.spec < 2:
            return True
        return any("drafter" in line.lower() for line in evidence)

    def _needs_drafter_evidence(self) -> bool:
        return bool(self.assistant_dir) and self.spec >= 2

    def _capture_drafter_load(self) -> None:
        # READY is on stdout. Drafter logs arrive on stderr during plan, then
        # load-progress lines follow. Keep waiting until the later drafter line
        # is in the dedicated evidence list, not the 200-line diagnostic tail.
        deadline = time.time() + 0.5
        last: list[str] | None = None
        stable_at = time.time()
        while time.time() < deadline:
            evidence = self.drafter_load_evidence()
            now = time.time()
            if evidence != last:
                last = evidence
                stable_at = now
            elif (now - stable_at) >= 0.05 and self._drafter_evidence_complete(evidence):
                self.drafter_load = evidence
                return
            time.sleep(0.01)
        self.drafter_load = self.drafter_load_evidence()
        if self._needs_drafter_evidence() and not self._drafter_evidence_complete(self.drafter_load):
            raise EngineError("engine READY without drafter-load evidence")

    def _readline(self, timeout: float | None = None) -> str | None:
        if self._stdout_eof:
            return None
        try:
            line = self._stdout_q.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("engine stdout timed out")
        if line is None:
            self._stdout_eof = True
        return line

    def _start(self) -> None:
        cmd = [self.engine_bin, "--model", self.model_dir, "--serve", "--spec", str(self.spec),
               "--max-context", str(self.max_context)]
        if self.vision:
            cmd.append("--vision")
        env = os.environ.copy()
        if self.cache_dir:
            env["KESTREL_CACHE"] = self.cache_dir
        if self.assistant_dir:
            env["KESTREL_ASSISTANT"] = self.assistant_dir
        else:
            env.pop("KESTREL_ASSISTANT", None)
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env)
        self._stdout_q = queue.Queue()
        self._stdout_eof = False
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(self.proc,), daemon=True)
        self._stdout_thread = threading.Thread(
            target=self._drain_stdout, args=(self.proc, self._stdout_q), daemon=True)
        self._stderr_thread.start()
        self._stdout_thread.start()
        deadline = time.time() + self.ready_timeout
        try:
            while time.time() < deadline:
                remaining = max(0.0, deadline - time.time())
                try:
                    line = self._readline(timeout=min(1.0, remaining) or 0.01)
                except TimeoutError:
                    if self.proc.poll() is not None:
                        raise EngineError(f"engine exited before READY: {self._stderr_text()}")
                    continue
                if line is None:
                    raise EngineError(f"engine exited before READY: {self._stderr_text()}")
                if line.startswith("READY "):
                    self._capture_drafter_load()
                    return
            raise EngineError("engine did not become READY")
        except Exception:
            self._abandon_unready()
            raise

    def _abandon_unready(self) -> None:
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        if self._stdout_thread is not None:
            self._stdout_thread.join(timeout=2)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2)
        self.proc = None
        self._stdout_eof = True

    def reset(self) -> None:
        # STOP/DONE already returned the solo session to a fresh request.
        self.last_finish = "stop"

    def encode_images(self, urls: list[str]) -> tuple[list[int], str | None]:
        if not self.vision:
            raise EngineError("vision is off")
        if self.proc is None or self.proc.stdin is None or self.proc.poll() is not None:
            self._restart_engine()
        if self.proc is None or self.proc.stdin is None:
            raise EngineError("engine is not running")
        if self._vision_dir is not None:
            self._vision_dir.cleanup()
        self._vision_dir = tempfile.TemporaryDirectory(prefix="kestrel-vision-")
        root = Path(self._vision_dir.name)
        rows: list[int] = []
        parts: list[Path] = []
        with self.lock:
            for index, url in enumerate(urls):
                suffix, raw = decode_data_url(url)
                image = root / f"img{index}{suffix}"
                out = root / f"img{index}.sve"
                image.write_bytes(raw)
                try:
                    self.proc.stdin.write(f"ENC {image} {out}\n")
                    self.proc.stdin.flush()
                except OSError as e:
                    raise EngineError(f"engine closed during image encode: {e}") from e
                deadline = time.time() + self.encode_timeout
                while True:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        self._drain_encode_reply()
                        raise EngineError("image encode timed out")
                    try:
                        line = self._readline(timeout=min(1.0, remaining))
                    except TimeoutError:
                        if self.proc.poll() is not None:
                            raise EngineError(f"engine exited during image encode: {self._stderr_text()}")
                        continue
                    if not line:
                        raise EngineError("engine closed during image encode")
                    line = line.strip()
                    if line.startswith("ENC OK "):
                        try:
                            rows.append(parse_enc_ok(line))
                        except ValueError as e:
                            raise EngineError(str(e) or "image encode failed") from e
                        parts.append(out)
                        break
                    if line.startswith("ENC ERR "):
                        raise EngineError(line[8:] or "image encode failed")
                    if line.startswith("ERR "):
                        raise EngineError(line[4:])
        dest = root / "rows.sve"
        concat_embeddings(parts, dest)
        return rows, str(dest)

    def _drain_encode_reply(self) -> None:
        """Consume the late ENC reply so the next request cannot reuse it."""
        deadline = time.time() + max(self.encode_timeout, 5.0)
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                self._stop_desynced_engine()
                return
            try:
                line = self._readline(timeout=min(1.0, remaining))
            except TimeoutError:
                if self.proc is not None and self.proc.poll() is not None:
                    return
                continue
            if not line:
                return
            line = line.strip()
            if line.startswith("ENC OK ") or line.startswith("ENC ERR ") or line.startswith("ERR "):
                return

    def _stop_desynced_engine(self) -> None:
        self._restart_engine()

    def _restart_engine(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
            for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            if self._stdout_thread is not None:
                self._stdout_thread.join(timeout=2)
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=2)
        self.proc = None
        self._stdout_q = queue.Queue()
        self._stdout_eof = False
        with self._stderr_lock:
            self._stderr_tail = []
            self._drafter_evidence = []
        self.drafter_load = []
        self._start()

    def close(self) -> None:
        if self._vision_dir is not None:
            self._vision_dir.cleanup()
            self._vision_dir = None
        if self.proc and self.proc.poll() is None and self.proc.stdin:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            except OSError:
                pass
            self.proc.terminate()

    def generate(self, ids: list[int], max_new: int, cancel: threading.Event,
                 embeddings: str | None = None):
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None or self.proc.poll() is not None:
            self._restart_engine()
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise EngineError("engine is not running")
        if len(ids) > self.max_context:
            raise EngineError(f"prompt has {len(ids)} tokens, max context is {self.max_context}")
        ids_text = ",".join(str(int(t)) for t in ids)
        if embeddings:
            payload = f"GENI {int(max_new)} {embeddings} {ids_text}\n"
        else:
            payload = f"GEN {int(max_new)} " + ids_text + "\n"
        with self.lock:
            try:
                self.proc.stdin.write(payload)
                self.proc.stdin.flush()
            except OSError as e:
                raise EngineError(f"engine closed during generation: {e}") from e
            stopped = False
            finished = False
            self.last_finish = "stop"
            try:
                while True:
                    if cancel.is_set() and not stopped:
                        try:
                            self.proc.stdin.write("STOP\n")
                            self.proc.stdin.flush()
                        except OSError:
                            pass
                        stopped = True
                    try:
                        line = self._readline(timeout=0.05)
                    except TimeoutError:
                        continue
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
                if not finished and self.proc.stdin:
                    if not stopped:
                        try:
                            self.proc.stdin.write("STOP\n")
                            self.proc.stdin.flush()
                        except OSError:
                            pass
                    while True:
                        try:
                            line = self._readline(timeout=0.05)
                        except TimeoutError:
                            if self.proc is not None and self.proc.poll() is not None:
                                break
                            continue
                        if not line or line.startswith("DONE ") or line.startswith("ERR "):
                            if line and line.startswith("DONE "):
                                fields = line.split()
                                if len(fields) >= 6:
                                    self.last_finish = fields[5]
                            break
