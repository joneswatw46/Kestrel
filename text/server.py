#!/usr/bin/env python3
"""OpenAI-compatible text server for official Nano or Muse directories."""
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

from text import autotune  # noqa: E402
from text.engine import (  # noqa: E402
    MAX_SERVE_SLOTS, EngineError, MockEngine, default_sampling,
    format_sampling, load_startup_sampling, startup_stage, startup_us, validate_kv, validate_sampling_field,
)
from text.muse_template import ReplyAssembler as MuseReplyAssembler  # noqa: E402
from text.muse_template import encode_chat as encode_muse_chat  # noqa: E402
from text.muse_tok import MuseTokenizer, MuseTokenizerError  # noqa: E402
from text.official import OfficialDirError, muse_nvfp4, require_official_dir  # noqa: E402
from text import nano_exl3  # noqa: E402
from text.plan import PlanError, ensure_startup_plan  # noqa: E402
from text.spec import resolve_spec  # noqa: E402
from text.vision import (  # noqa: E402
    MUSE_IMAGE_END, MUSE_IMAGE_START, MUSE_PATCH, NANO_IMAGE, collect_images, expand_image_pads,
)

_TOOLS = ROOT / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import layout as layout_id  # noqa: E402
from text.tekken import Tekken  # noqa: E402
from text.template import ReplyAssembler, encode_chat  # noqa: E402


class Slot:
    """One generation slot. It is reused only after cancel cleanup finishes."""

    def __init__(self, engine, index: int = 0):
        self.engine = engine
        self.index = index
        self.cv = threading.Condition()
        self.busy = False
        self.cancel = threading.Event()
        self.cleanup_done = True
        self.last_finish = "stop"
        self.request_id: str | None = None
        self.acquired_at = 0.0

    def acquire(self, cancel: threading.Event) -> None:
        with self.cv:
            while self.busy or not self.cleanup_done:
                self.cv.wait(timeout=0.05)
            self.busy = True
            self.cleanup_done = False
            self.cancel = cancel

    def release(self, cancelled: bool) -> None:
        with self.cv:
            # Always reset after cleanup so a cancelled or truncated reply
            # cannot leak into the next request.
            self.engine.reset()
            self.busy = False
            self.cleanup_done = True
            self.cv.notify_all()

    def request_cancel(self, request_id: str | None = None,
                       acquired_at: float | None = None) -> bool:
        with self.cv:
            if not self.busy:
                return False
            if request_id is not None and self.request_id != request_id:
                return False
            if acquired_at is not None and self.acquired_at != acquired_at:
                return False
            self.cancel.set()
            return True


OFFICIAL_MAX_CONTEXT = 1048576
MIN_CONTEXT = 1024
DEFAULT_SLOTS = 1


def parse_slots(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"--slots must be an integer 1 .. {MAX_SERVE_SLOTS}")
    if value < 1 or value > MAX_SERVE_SLOTS:
        raise ValueError(f"--slots must be an integer 1 .. {MAX_SERVE_SLOTS}")
    return value


class Service:
    def __init__(self, model_dir: Path, tokenizer, engine, max_tokens: int,
                 max_context: int = 8192, family: str = "nano", vision: bool = False,
                 spec: int = 0, dflash: str = "off", drafter: list[str] | None = None,
                 slots: int = DEFAULT_SLOTS, engines: list | None = None,
                 sampling: dict | None = None):
        self.model_dir = model_dir
        self.tokenizer = tokenizer
        self.engine = engine
        self.max_tokens = max_tokens
        self.max_context = max_context
        self.slots_n = parse_slots(slots)
        granted = getattr(engine, "slots", self.slots_n)
        if engines is None and isinstance(granted, int) and granted >= 1:
            self.slots_n = min(self.slots_n, granted)
        pool = list(engines) if engines is not None else [engine] * self.slots_n
        if len(pool) != self.slots_n:
            raise ValueError("slot engines must match --slots")
        self.slots = [Slot(pool[i], i) for i in range(self.slots_n)]
        self.slot = self.slots[0]
        self._pool_cv = threading.Condition()
        self._acquire_seq = 0
        # Live cancel Events by request id, matching Basalt LiveRequests: a
        # finished id is gone, so cancel cannot land on the slot's next occupant.
        self._live_cancel: dict[str, threading.Event] = {}
        self._live_lock = threading.Lock()
        self.family = family
        self.vision = vision
        self.spec = spec
        self.dflash = dflash
        self.drafter = list(drafter or [])
        self.model_name = "kestrel-muse" if family == "muse" else "kestrel-nano"
        self.sampling = dict(sampling) if sampling is not None else load_startup_sampling(
            model_dir, family)

    def busy_slots(self) -> int:
        return sum(1 for slot in self.slots if slot.busy)

    def acquire_slot(self, cancel: threading.Event, request_id: str | None = None) -> Slot:
        with self._pool_cv:
            while True:
                for slot in self.slots:
                    with slot.cv:
                        if slot.busy or not slot.cleanup_done:
                            continue
                        slot.busy = True
                        slot.cleanup_done = False
                        slot.cancel = cancel
                        slot.last_finish = "stop"
                        slot.request_id = request_id
                        self._acquire_seq += 1
                        slot.acquired_at = float(self._acquire_seq)
                        if request_id:
                            with self._live_lock:
                                self._live_cancel[request_id] = cancel
                        return slot
                self._pool_cv.wait(timeout=0.05)

    def release_slot(self, slot: Slot, cancelled: bool) -> None:
        request_id = slot.request_id
        cancel = slot.cancel
        slot.release(cancelled)
        if request_id:
            with self._live_lock:
                if self._live_cancel.get(request_id) is cancel:
                    del self._live_cancel[request_id]
        with self._pool_cv:
            self._pool_cv.notify_all()

    def request_cancel(self, request_id: str | None = None) -> bool:
        """Cancel one in-flight request. Never abort every concurrent slot."""
        if request_id:
            with self._live_lock:
                cancel = self._live_cancel.get(request_id)
            if cancel is None:
                return False
            cancel.set()
            return True
        for _attempt in range(3):
            chosen_id = None
            chosen_at = None
            for slot in self.slots:
                with slot.cv:
                    if not slot.busy or not slot.request_id:
                        continue
                    if chosen_at is None or slot.acquired_at < chosen_at:
                        chosen_at = slot.acquired_at
                        chosen_id = slot.request_id
            if not chosen_id:
                return False
            if self.request_cancel(chosen_id):
                return True
        return False

    def drafter_lines(self) -> list[str]:
        live = getattr(self.engine, "drafter_load", None)
        if live is not None:
            return list(live)
        return list(self.drafter)

    def encode_chat(self, messages: list[dict], tools: list[dict] | None = None,
                    offer_tools: bool = True, image_rows: list[int] | None = None) -> list[int]:
        allow_images = bool(self.vision and image_rows is not None)
        if self.family == "muse":
            ids = encode_muse_chat(self.tokenizer, messages, tools=tools, offer_tools=offer_tools,
                                   allow_images=allow_images)
        else:
            ids = encode_chat(self.tokenizer, messages, tools=tools, offer_tools=offer_tools,
                              allow_images=allow_images)
        if not allow_images:
            return ids
        if self.family == "muse":
            pad = self.tokenizer.special_id(MUSE_PATCH)
            start = self.tokenizer.special_id(MUSE_IMAGE_START)
            end = self.tokenizer.special_id(MUSE_IMAGE_END)
            return expand_image_pads(ids, pad, image_rows or [], start, end)
        pad = self.tokenizer.special_id(NANO_IMAGE)
        return expand_image_pads(ids, pad, image_rows or [])

    def assembler(self, tools: list[dict] | None = None, messages: list[dict] | None = None):
        if self.family == "muse":
            return MuseReplyAssembler(self.tokenizer, tools=tools, messages=messages)
        return ReplyAssembler(self.tokenizer, tools=tools, messages=messages)

    def stop_ids(self) -> set[int]:
        extra = getattr(self.tokenizer, "stop_ids", None)
        if extra:
            return set(extra)
        return {self.tokenizer.eos}


def startup_drafter_lines(engine, dflash: str, mock_engine: bool = False) -> list[str]:
    """Return drafter-load lines for HTTP ready. spec>=2 assistant needs evidence."""
    drafter = list(getattr(engine, "drafter_load", []) or [])
    if mock_engine and dflash == "assistant":
        drafter = ["mock: verified assistant plan, dflash=assistant"]
    if (dflash == "assistant" and not mock_engine
            and not any("drafter" in line.lower() for line in drafter)):
        raise EngineError("verified assistant --spec >= 2 requires drafter-load evidence")
    return drafter


def parse_sampling(body: dict, family: str = "nano", defaults: dict | None = None) -> dict:
    """Client sampling overrides startup defaults. Invalid values fail closed.

    Omitted request fields keep the server's resolved startup defaults. Those
    start from the model family's official recommended values and may be
    overlaid by model_dir/generation_config.json. Temperature 0 remains greedy
    when the client sends it. top_k and seed travel when sent.
    """
    sampling = dict(defaults) if defaults is not None else default_sampling(family)
    for key in ("temperature", "top_p", "min_p", "top_k", "seed"):
        if key in body and body.get(key) is not None:
            sampling[key] = validate_sampling_field(key, body.get(key))
    return sampling


def parse_chat(body: dict, default_max: int, family: str = "nano",
               defaults: dict | None = None) -> tuple[list[dict], bool, int, list[dict] | None, bool, dict]:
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
    tools = body.get("tools")
    choice = body.get("tool_choice", "auto")
    if tools is not None and not isinstance(tools, list):
        raise ValueError("tools must be an array")
    if choice not in (None, "auto", "none"):
        raise ValueError("tool_choice must be auto or none")
    if tools == []:
        tools = None
    sampling = parse_sampling(body, family, defaults=defaults)
    return messages, stream, max_tokens, tools, choice != "none", sampling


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


def completion(cid: str, model: str, content: str, finish: str,
               tool_calls: list[dict] | None = None,
               reasoning_content: str | None = None) -> dict:
    message = {"role": "assistant", "content": content}
    if reasoning_content:
        message["reasoning_content"] = reasoning_content
    if tool_calls:
        message["tool_calls"] = tool_calls
        if not content:
            message["content"] = None
    return {
        "id": cid,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish,
        }],
    }


def reply_finish(engine, tokens: list[int], stop_ids: set[int], cancelled: bool) -> str:
    if cancelled:
        return "cancel"
    reported = getattr(engine, "last_finish", "stop")
    if reported in ("length", "cancel", "error"):
        return "length" if reported == "length" else reported
    if not tokens or tokens[-1] not in stop_ids:
        return "length"
    return "stop"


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

    def _sse_error(self, cid: str, message: str) -> None:
        self.wfile.write(sse({
            "id": cid,
            "object": "error",
            "error": {"message": message, "type": "server_error"},
        }))
        self.wfile.write(sse("[DONE]"))
        self.wfile.flush()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/health", "/v1/health"):
            svc = self.server.svc
            busy = svc.busy_slots()
            payload = {
                "status": "ok",
                "slot": "busy" if busy else "idle",
                "slots": svc.slots_n,
                "busy_slots": busy,
                "spec": svc.spec,
                "dflash": svc.dflash,
                "sampling": dict(svc.sampling),
            }
            drafter = svc.drafter_lines()
            if drafter:
                payload["drafter"] = drafter
            self._json(200, payload)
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
            request_id = None
            try:
                body = self._read_json()
                if isinstance(body, dict):
                    raw_id = body.get("id", body.get("request_id"))
                    if isinstance(raw_id, str) and raw_id:
                        request_id = raw_id
            except (ValueError, json.JSONDecodeError):
                request_id = None
            self.server.svc.request_cancel(request_id)
            self._json(200, {"status": "cancelling"})
            return
        if path != "/v1/chat/completions":
            self._json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            return
        try:
            body = self._read_json()
            messages, stream, max_tokens, tools, offer_tools, sampling = parse_chat(
                body, self.server.svc.max_tokens, family=self.server.svc.family,
                defaults=self.server.svc.sampling)
            images = collect_images(messages, allow_images=self.server.svc.vision)
            prompt = None
            if not images:
                prompt = self.server.svc.encode_chat(messages, tools=tools, offer_tools=offer_tools)
                if len(prompt) > self.server.svc.max_context:
                    raise ValueError(
                        f"prompt has {len(prompt)} tokens, max context is {self.server.svc.max_context}")
        except (ValueError, json.JSONDecodeError, OfficialDirError, MuseTokenizerError) as e:
            self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
            return
        cancel = threading.Event()
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        slot = self.server.svc.acquire_slot(cancel, request_id=cid)
        cancelled = False
        stream_started = False
        embeddings = None
        engine = slot.engine
        try:
            tokens: list[int] = []
            try:
                assembler = self.server.svc.assembler(tools if offer_tools else None, messages)
                if images:
                    rows, embeddings = engine.encode_images(images)
                    prompt = self.server.svc.encode_chat(
                        messages, tools=tools, offer_tools=offer_tools, image_rows=rows)
                    if len(prompt) > self.server.svc.max_context:
                        raise ValueError(
                            f"prompt has {len(prompt)} tokens, max context is {self.server.svc.max_context}")
            except ValueError as e:
                self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                return
            stop_ids = self.server.svc.stop_ids()
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                stream_started = True
                self.wfile.write(sse(chunk(cid, self.server.svc.model_name, {"role": "assistant"})))
                self.wfile.flush()
            generated = engine.generate(
                prompt, max_tokens, cancel, embeddings, sampling=sampling, slot=slot.index)
            try:
                for token in generated:
                    if self._client_gone():
                        cancel.set()
                    if cancel.is_set():
                        cancelled = True
                        break
                    if token in stop_ids:
                        tokens.append(token)
                        continue
                    tokens.append(token)
                    piece = assembler.push(token)
                    if stream and piece:
                        field = getattr(assembler, "emit_field", "content")
                        self.wfile.write(sse(chunk(cid, self.server.svc.model_name, {field: piece})))
                        self.wfile.flush()
            finally:
                # Closing drains STOP/DONE so the slot is not reused while
                # cancelled tokens are still in flight.
                generated.close()
            if cancel.is_set() or self._client_gone():
                cancelled = True
            tail = assembler.finish()
            if stream and tail and not cancelled:
                field = getattr(assembler, "emit_field", "content")
                self.wfile.write(sse(chunk(cid, self.server.svc.model_name, {field: tail})))
                self.wfile.flush()
            text = "".join(assembler.parts)
            if assembler.seen_think:
                text = text.lstrip("\n")
            reasoning = getattr(assembler, "reasoning_content", "") or ""
            slot.last_finish = getattr(engine, "slot_finish", [None] * (slot.index + 1))[slot.index] \
                if getattr(engine, "slots", 1) > 1 else getattr(engine, "last_finish", "stop")
            finish = reply_finish(slot, tokens, stop_ids, cancelled)
            tool_calls = list(getattr(assembler, "tool_calls", []) or [])
            if tool_calls and finish == "stop":
                finish = "tool_calls"
            if stream:
                if cancelled:
                    if not self._client_gone():
                        self.wfile.write(sse("[DONE]"))
                        self.wfile.flush()
                else:
                    if tool_calls:
                        streamed = []
                        for index, call in enumerate(tool_calls):
                            item = dict(call)
                            item["index"] = index
                            streamed.append(item)
                        self.wfile.write(sse(chunk(
                            cid, self.server.svc.model_name, {"tool_calls": streamed})))
                    self.wfile.write(sse(chunk(cid, self.server.svc.model_name, {}, finish)))
                    self.wfile.write(sse("[DONE]"))
                    self.wfile.flush()
            elif cancelled:
                self._json(409, {"error": {"message": "cancelled", "type": "cancelled"}})
            else:
                self._json(200, completion(
                    cid, self.server.svc.model_name, text, finish, tool_calls, reasoning))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            cancelled = True
            cancel.set()
        except EngineError as e:
            cancelled = True
            if stream_started:
                try:
                    self._sse_error(cid, str(e))
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
            elif not stream_started:
                self._json(500, {"error": {"message": str(e), "type": "server_error"}})
        finally:
            # Hold the slot until cancel cleanup finishes so the next request
            # cannot reuse leftover cancelled output.
            if cancelled:
                cancel.set()
            releaser = getattr(engine, "release_embeddings", None)
            if releaser is not None:
                releaser(embeddings)
            self.server.svc.release_slot(slot, cancelled)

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


class KvOption(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error(f"{option_string} specified twice")
        setattr(namespace, self.dest, values)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="kestrel-text")
    ap.add_argument("--model-dir")
    ap.add_argument("--assistant")
    ap.add_argument("--cache")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--engine-bin")
    ap.add_argument("--expert-cache", action=KvOption, help="Nano VRAM expert slots: auto or N")
    ap.add_argument("--pool-workers", action=KvOption, type=int, help="Nano CPU workers (0: automatic)")
    ap.add_argument("--tune-prompt-tokens", action=KvOption, type=int, help="exact input length, 0: short")
    ap.add_argument("--tune-timeout", action=KvOption, type=int, help="work seconds per trial")
    ap.add_argument("--tune-budget", action=KvOption, type=int, help="maximum trials (2..24)")
    ap.add_argument("--auto-tune", action="store_true", help="benchmark before serving")
    ap.add_argument("--check", action="store_true", help="validate without starting an engine")
    ap.add_argument("--mock-engine", action="store_true")
    ap.add_argument("--unpinned-weights", action="store_true")
    ap.add_argument("--script", default="hello")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--spec", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-context", type=int)
    ap.add_argument("--kv", action=KvOption, help="Nano: fp8. Muse: fp16, fp8, int8, nvfp4")
    ap.add_argument("--kv-resident", action=KvOption, help="0, host or (Muse only) auto")
    ap.add_argument("--slots", type=int)
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--encode-timeout", type=float, default=300)
    return ap


def main(argv: list[str] | None = None) -> int:
    started = startup_us()
    args = build_parser().parse_args(argv)
    if args.max_context is not None and not MIN_CONTEXT <= args.max_context <= OFFICIAL_MAX_CONTEXT:
        print("kestrel-text: --max-context is outside 1,024 .. 1,048,576", file=sys.stderr)
        return 2
    try:
        slots = parse_slots(args.slots) if args.slots is not None else DEFAULT_SLOTS
        max_context = args.max_context if args.max_context is not None else 8192
    except ValueError as e:
        print(f"kestrel-text: {e}", file=sys.stderr)
        return 2
    try:
        verifying = startup_us()
        from text.kestrel_pack import is_kestrel_dir, is_kestrel_name, prepare_kestrel_load
        if not args.model_dir and args.cache and is_kestrel_name(args.cache):
            args.model_dir = args.cache
        if not args.model_dir:
            raise ValueError("need --model-dir DIR")
        model_dir = require_official_dir(args.model_dir)
        if args.unpinned_weights and not args.cache and not is_kestrel_dir(model_dir):
            raise ValueError("--unpinned-weights requires --cache DIR")
        if args.unpinned_weights:
            os.environ["KESTREL_UNPINNED_WEIGHTS"] = "1"
        else:
            os.environ.pop("KESTREL_UNPINNED_WEIGHTS", None)
        if is_kestrel_dir(model_dir):
            pack, manifest = prepare_kestrel_load(
                model_dir, args.cache, assistant_dir=args.assistant,
                unpinned=args.unpinned_weights,
                pin_official=not args.mock_engine and not args.unpinned_weights)
            model_dir = pack
            if manifest.get("assistant") and not args.assistant:
                args.assistant = str((pack / "assistant").resolve())
        muse = muse_nvfp4.looks_like_muse_dir(model_dir)
        validate_kv("muse" if muse else "nano", args.kv, args.kv_resident)
        if args.assistant:
            if not muse:
                raise ValueError("--assistant is only valid with an official Muse directory")
            os.environ["KESTREL_ASSISTANT"] = str(Path(args.assistant).resolve())
        elif muse:
            os.environ.pop("KESTREL_ASSISTANT", None)
        # Mock engine is a CPU fixture path. The real engine pins official hashes before GPU load.
        # --unpinned-weights skips the official SHA pin and still verifies the lock written for these files.
        # Verify once in this process. Later HTTP calls re-stat and skip verify while identity is unchanged.
        plan_dir = ensure_startup_plan(model_dir, args.cache,
                                       pin_official=not args.mock_engine and not args.unpinned_weights,
                                       assistant_dir=args.assistant,
                                       unpinned=args.unpinned_weights)
        if is_kestrel_dir(plan_dir):
            model_dir = Path(plan_dir)
            muse = muse_nvfp4.looks_like_muse_dir(model_dir)
            if (model_dir / "assistant").is_dir() and not args.assistant:
                args.assistant = str((model_dir / "assistant").resolve())
                os.environ["KESTREL_ASSISTANT"] = args.assistant
        startup_stage("python_verify", verifying, "v2" if is_kestrel_dir(plan_dir) else "raw")
        # Identity/layout already verified. Runtime then reads kplan defaults.
        plan = json.loads((plan_dir / "execution.kplan").read_bytes())
        if muse:
            defaults = plan.get("defaults") or {}
            if (plan.get("kernel") != muse_nvfp4.KERNEL or defaults.get("kernel") != muse_nvfp4.KERNEL
                    or defaults.get("mapping") != muse_nvfp4.MAPPING or defaults.get("rewrite") != "none"):
                raise ValueError("execution.kplan kernel defaults are not the Muse NVFP4 mixed path")
            layout_id.select_kplan_kernel(defaults)
            tokenizer = MuseTokenizer(model_dir / "tokenizer.json", model_dir / "config.json")
            family = "muse"
        else:
            defaults = layout_id.read_kplan_defaults(plan)
            layout_id.select_kplan_kernel(defaults)
            tokenizer = Tekken(model_dir / "tekken.json")
            family = "nano"
            if nano_exl3.looks_like_nano_exl3_dir(model_dir) and defaults.get("kernel") not in (
                    nano_exl3.KERNEL, nano_exl3.KERNEL_UNIFORM):
                raise ValueError("execution.kplan kernel defaults are not the native EXL3 path")
    except (EngineError, OfficialDirError, PlanError, ValueError, layout_id.LayoutError, MuseTokenizerError) as e:
        print(f"kestrel-text: {e}", file=sys.stderr)
        return 2
    try:
        spec = resolve_spec(family, model_dir, args.spec, mock_engine=args.mock_engine, plan=plan)
        autotune.validate_options(args, family, model_dir, spec, max_context)
        sampling = load_startup_sampling(model_dir, family)
    except (ValueError, EngineError) as e:
        print(f"kestrel-text: {e}", file=sys.stderr)
        return 2
    if args.check:
        return 0
    cache_dir = Path(args.cache).resolve() if args.cache else (
        plan_dir.resolve() if plan_dir.resolve() != model_dir else None)
    if cache_dir is not None:
        os.environ["KESTREL_CACHE"] = str(cache_dir)
    engines = None
    if args.mock_engine:
        if args.kv is not None or args.kv_resident is not None:
            print(f"kestrel mock: requested kv={args.kv or 'default'} "
                  f"kv-resident={args.kv_resident or 'default'} (validation only)", flush=True)
        scripts = [s for s in args.script.split("|") if s] or ["hello"]
        engines = [MockEngine(tokenizer, scripts, delay_s=args.delay, max_context=max_context,
                              vision=args.vision) for _ in range(slots)]
        engine = engines[0]
    else:
        if not args.engine_bin:
            print("kestrel-text: need --engine-bin for the official engine", file=sys.stderr)
            return 2
        try:
            engine, settings = autotune.start(args, model_dir, cache_dir, plan_dir, plan, family,
                                              tokenizer, sampling, spec)
            slots, max_context, spec = settings.slots, settings.max_context, settings.spec
        except (EngineError, OSError) as e:
            print(f"kestrel-text: {e}", file=sys.stderr)
            return 2
    dflash = "assistant" if family == "muse" and spec >= 2 else "off"
    try:
        drafter = startup_drafter_lines(engine, dflash, mock_engine=args.mock_engine)
    except EngineError as e:
        closer = getattr(engine, "close", None)
        if closer:
            closer()
        print(f"kestrel-text: {e}", file=sys.stderr)
        return 2
    svc = Service(model_dir, tokenizer, engine, args.max_tokens, max_context, family=family,
                  vision=args.vision, spec=spec, dflash=dflash, drafter=drafter, slots=slots,
                  engines=engines, sampling=sampling)
    httpd = TextServer((args.host, args.port), svc)
    print(f"kestrel text service on http://{args.host}:{args.port} spec={spec} dflash={dflash} "
          f"slots={slots} sampling {format_sampling(sampling)}",
          flush=True)
    for line in drafter:
        print(f"drafter-load: {line}", flush=True)
    try:
        if muse:
            model = "muse"
        elif defaults.get("kernel") in (nano_exl3.KERNEL, nano_exl3.KERNEL_UNIFORM):
            model = "nano_exl3"
        else:
            model = "nano_unpinned" if args.unpinned_weights else "nano_mxfp4"
        startup_stage("ready", started, model)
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
