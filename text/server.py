#!/usr/bin/env python3
"""Single-slot OpenAI-compatible text server for an official Nano directory."""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from text.engine import EngineError, MockEngine, ProcessEngine  # noqa: E402
from text.official import OfficialDirError, require_official_dir  # noqa: E402
from text.plan import PlanError, verify_startup_plan  # noqa: E402
from text.tekken import Tekken  # noqa: E402
from text.template import encode_single_user, user_text, visible_reply  # noqa: E402


class Slot:
    """One generation slot. It is reused only after cancel cleanup finishes."""

    def __init__(self, engine):
        self.engine = engine
        self.cv = threading.Condition()
        self.busy = False
        self.cancel = threading.Event()
        self.cleanup_done = True

    def acquire(self, cancel: threading.Event) -> None:
        with self.cv:
            while self.busy or not self.cleanup_done:
                self.cv.wait(timeout=0.05)
            self.busy = True
            self.cleanup_done = False
            self.cancel = cancel

    def release(self, cancelled: bool) -> None:
        with self.cv:
            if cancelled:
                self.engine.reset()
            self.busy = False
            self.cleanup_done = True
            self.cv.notify_all()

    def request_cancel(self) -> None:
        self.cancel.set()


OFFICIAL_MAX_CONTEXT = 1048576
MIN_CONTEXT = 1024


class Service:
    def __init__(self, model_dir: Path, tokenizer: Tekken, engine, max_tokens: int,
                 max_context: int = 8192):
        self.model_dir = model_dir
        self.tokenizer = tokenizer
        self.engine = engine
        self.max_tokens = max_tokens
        self.max_context = max_context
        self.slot = Slot(engine)
        self.model_name = "kestrel-nano"


def parse_chat(body: dict, default_max: int) -> tuple[list[dict], bool, int]:
    if not isinstance(body, dict):
        raise ValueError("request must be a JSON object")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise ValueError("stream must be a boolean")
    max_tokens = body.get("max_tokens", body.get("max_completion_tokens", default_max))
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if body.get("tools") or body.get("tool_choice"):
        raise ValueError("tools stay out of V1 Phase 4")
    temperature = body.get("temperature", 0)
    if temperature not in (0, 0.0, None):
        raise ValueError("Phase 4 replay uses temperature 0")
    return messages, stream, max_tokens


def sse(data) -> bytes:
    if data == "[DONE]":
        return b"data: [DONE]\n\n"
    return b"data: " + json.dumps(data, ensure_ascii=False).encode("utf-8") + b"\n\n"


def chunk(cid: str, model: str, delta: dict, finish=None) -> dict:
    return {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def completion(cid: str, model: str, content: str, finish: str) -> dict:
    return {
        "id": cid,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": finish,
        }],
    }


class Handler(BaseHTTPRequestHandler):
    server: "TextServer"

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("[kestrel-text] " + (fmt % args) + "\n")

    def _json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/health", "/v1/health"):
            self._json(200, {"status": "ok", "slot": "busy" if self.server.svc.slot.busy else "idle"})
            return
        if path == "/v1/models":
            self._json(200, {"object": "list", "data": [{
                "id": self.server.svc.model_name,
                "object": "model",
                "max_context": self.server.svc.max_context,
            }]})
            return
        self._json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/v1/cancel":
            self.server.svc.slot.request_cancel()
            self._json(200, {"status": "cancelling"})
            return
        if path != "/v1/chat/completions":
            self._json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            return
        try:
            body = self._read_json()
            messages, stream, max_tokens = parse_chat(body, self.server.svc.max_tokens)
            prompt = encode_single_user(self.server.svc.tokenizer, user_text(messages))
            if len(prompt) > self.server.svc.max_context:
                raise ValueError(
                    f"prompt has {len(prompt)} tokens, max context is {self.server.svc.max_context}")
        except (ValueError, json.JSONDecodeError, OfficialDirError) as e:
            self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            return
        cancel = threading.Event()
        self.server.svc.slot.acquire(cancel)
        cancelled = False
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        try:
            tokens: list[int] = []
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(sse(chunk(cid, self.server.svc.model_name, {"role": "assistant"})))
                self.wfile.flush()
            generated = self.server.svc.engine.generate(prompt, max_tokens, cancel)
            try:
                for token in generated:
                    if self._client_gone():
                        cancel.set()
                    if cancel.is_set():
                        cancelled = True
                        break
                    if token == self.server.svc.tokenizer.eos:
                        break
                    tokens.append(token)
                    if stream:
                        piece = self.server.svc.tokenizer.decode([token])
                        if piece:
                            self.wfile.write(sse(chunk(cid, self.server.svc.model_name, {"content": piece})))
                            self.wfile.flush()
            finally:
                generated.close()
            if cancel.is_set() or self._client_gone():
                cancelled = True
            text = visible_reply(self.server.svc.tokenizer.decode(tokens))
            finish = "stop"
            if stream:
                if not cancelled:
                    self.wfile.write(sse(chunk(cid, self.server.svc.model_name, {}, finish)))
                    self.wfile.write(sse("[DONE]"))
                    self.wfile.flush()
            else:
                self._json(200, completion(cid, self.server.svc.model_name, text, finish))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            cancelled = True
            cancel.set()
        except EngineError as e:
            cancelled = True
            if not stream:
                self._json(500, {"error": {"message": str(e), "type": "server_error"}})
        finally:
            # Hold the slot until cancel cleanup finishes so the next request
            # cannot reuse leftover cancelled output.
            if cancelled:
                cancel.set()
            self.server.svc.slot.release(cancelled)

    def _client_gone(self) -> bool:
        try:
            self.connection.setblocking(False)
            try:
                peek = self.connection.recv(1, 2)  # MSG_PEEK
            finally:
                self.connection.setblocking(True)
            return peek == b""
        except BlockingIOError:
            return False
        except OSError:
            return True


class TextServer(ThreadingHTTPServer):
    def __init__(self, addr, svc: Service):
        super().__init__(addr, Handler)
        self.svc = svc


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="kestrel-text")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cache")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--engine-bin")
    ap.add_argument("--mock-engine", action="store_true")
    ap.add_argument("--script", default="hello")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--spec", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-context", type=int, default=8192)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.spec != 0:
        print("kestrel-text: Phase 4 text service requires --spec 0", file=sys.stderr)
        return 2
    if args.max_context < MIN_CONTEXT or args.max_context > OFFICIAL_MAX_CONTEXT:
        print("kestrel-text: --max-context is outside 1,024 .. 1,048,576", file=sys.stderr)
        return 2
    try:
        model_dir = require_official_dir(args.model_dir)
        # Mock engine is a CPU fixture path. The real engine pins official hashes before GPU load.
        verify_startup_plan(model_dir, args.cache, pin_official=not args.mock_engine)
        tokenizer = Tekken(model_dir / "tekken.json")
    except (OfficialDirError, PlanError, ValueError) as e:
        print(f"kestrel-text: {e}", file=sys.stderr)
        return 2
    if args.cache:
        os.environ["KESTREL_CACHE"] = str(Path(args.cache).resolve())
    if args.mock_engine:
        scripts = [s for s in args.script.split("|") if s] or ["hello"]
        engine = MockEngine(tokenizer, scripts, delay_s=args.delay, max_context=args.max_context)
    else:
        if not args.engine_bin:
            print("kestrel-text: need --engine-bin for the official engine", file=sys.stderr)
            return 2
        engine = ProcessEngine(args.engine_bin, str(model_dir), spec=args.spec,
                               max_context=args.max_context)
    svc = Service(model_dir, tokenizer, engine, args.max_tokens, args.max_context)
    httpd = TextServer((args.host, args.port), svc)
    print(f"kestrel text service on http://{args.host}:{args.port} spec=0 temperature=0", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        closer = getattr(engine, "close", None)
        if closer:
            closer()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
