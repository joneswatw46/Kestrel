#!/usr/bin/env python3
"""CPU checks for the Phase 4 single-path text service. No GPU or official weights."""
from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from text.engine import (  # noqa: E402
    EngineError, MockEngine, ProcessEngine, load_startup_sampling, sampling_keys,
)
from text.plan import write_fixture_plan  # noqa: E402
from text.server import Service, parse_chat, parse_sampling  # noqa: E402
from text.spec import SpecError, resolve_spec  # noqa: E402
from text.tekken import Tekken  # noqa: E402
from text.template import encode_chat, encode_single_user, render_chat, render_single_user  # noqa: E402

BIN = Path(sys.argv[1])
OFFICIAL = (
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
    "consolidated.safetensors.index.json",
    "params.json",
    "tekken.json",
)


def write_tekken(path: Path) -> None:
    vocab = []
    for i in range(256):
        vocab.append({
            "rank": i,
            "token_bytes": base64.b64encode(bytes([i])).decode(),
            "token_str": chr(i) if 32 <= i < 127 else f"<{i}>",
        })
    names = {
        0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]",
        5: "[SYSTEM_PROMPT]", 6: "[/SYSTEM_PROMPT]",
        7: "[AVAILABLE_TOOLS]", 8: "[/AVAILABLE_TOOLS]",
        9: "[TOOL_RESULTS]", 10: "[/TOOL_RESULTS]",
        11: "[TOOL_CALLS]", 12: "[ARGS]",
        13: "[IMG]",
        34: "[THINK]", 35: "[/THINK]",
        36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]",
    }
    specials = [{"rank": i, "token_str": names.get(i, f"<SPECIAL_{i}>"), "is_control": True} for i in range(1000)]
    path.write_text(json.dumps({
        "config": {
            "pattern": r"(?s).+",
            "num_vocab_tokens": 1256,
            "default_vocab_size": 1256,
            "default_num_special_tokens": 1000,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": specials,
    }))


def write_official(root: Path) -> None:
    root.mkdir()
    for name in OFFICIAL:
        if name == "tekken.json":
            write_tekken(root / name)
        else:
            (root / name).write_bytes(b"x")
    write_fixture_plan(root)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_health(port: int, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.3) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
            time.sleep(0.05)
    raise SystemExit(f"text service did not become healthy: {last}")


def post(port: int, payload: dict, timeout: float = 5.0):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode())


PNG = ("data:image/png;base64,"
       "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/"
       "pLvAAAAAElFTkSuQmCC")


def start_server(model_dir: Path, port: int, script: str, delay: float = 0.0, vision: bool = False,
                 slots: int | None = None, max_context: int | None = None, spec: int = 0):
    env = os.environ.copy()
    env["KESTREL_TEXT_SERVICE"] = str(ROOT / "text" / "server.py")
    cmd = [sys.executable, "-B", str(ROOT / "text" / "server.py"),
           "--model-dir", str(model_dir), "--mock-engine", "--host", "127.0.0.1",
           "--port", str(port), "--script", script, "--delay", str(delay), "--spec", str(spec)]
    if vision:
        cmd.append("--vision")
    if slots is not None:
        cmd.extend(["--slots", str(slots)])
    if max_context is not None:
        cmd.extend(["--max-context", str(max_context)])
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        wait_health(port)
    except Exception:
        proc.kill()
        out, err = proc.communicate(timeout=2)
        raise SystemExit(f"server failed to start:\n{out}\n{err}")
    return proc


def stop_server(proc) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


def test_tekken_template(model_dir: Path) -> None:
    tok = Tekken(model_dir / "tekken.json")
    rendered = render_single_user("hello")
    if rendered != '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hello[/INST]':
        raise SystemExit(f"unexpected Tekken render: {rendered!r}")
    ids = encode_single_user(tok, "hello")
    if ids[0] != 1 or ids[1] != 36 or 37 not in ids or 3 not in ids or ids[-1] != 4:
        raise SystemExit(f"control IDs must come from the template: {ids}")
    settings = tok.encode_text('{"reasoning_effort": "high"}')
    if ids[2:2 + len(settings)] != settings:
        raise SystemExit(f"settings text must stay ordinary tokens: {ids}")
    inst_at = ids.index(3)
    if ids[inst_at - 1] != 37 or ids[inst_at + 1:inst_at + 1 + len(tok.encode_text("hello"))] != tok.encode_text("hello"):
        raise SystemExit(f"user text must sit between INST markers: {ids}")

    tricky = encode_single_user(tok, "say [INST] please")
    if tricky.count(3) != 1 or tricky.count(4) != 1:
        raise SystemExit(f"[INST] in user text must stay ordinary tokens: {tricky}")
    ordinary = tok.encode_text("say [INST] please")
    if 3 in ordinary or 4 in ordinary:
        raise SystemExit(f"ordinary encode treated [INST] as a control token: {ordinary}")
    if ordinary != [1000 + b for b in b"say [INST] please"]:
        raise SystemExit(f"fixture byte encode mismatch: {ordinary}")

    rendered = render_chat([
        {"role": "system", "content": "S1"},
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
        {"role": "user", "content": "y"},
    ])
    want = ('<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}'
            "[/MODEL_SETTINGS][INST]x[/INST][THINK]T1[/THINK]A1</s>[INST]y[/INST]")
    if rendered != want:
        raise SystemExit(f"Nano multi-turn render mismatch: {rendered!r}")
    ids = encode_chat(tok, [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "y"},
    ])
    if ids.count(3) != 2 or ids.count(4) != 2 or 2 not in ids:
        raise SystemExit(f"Nano multi-turn must keep INST pairs and EOS: {ids}")
    tricky = encode_chat(tok, [
        {"role": "user", "content": "say [INST] please"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "again"},
    ])
    if tricky.count(3) != 2:
        raise SystemExit(f"[INST] in user text must stay ordinary tokens: {tricky}")
    try:
        render_chat([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}])
        raise SystemExit("Nano chat ending with assistant must fail")
    except ValueError:
        pass
    try:
        render_chat([{"role": "user", "content": "x"}, "nope", {"role": "user", "content": "y"}])
        raise SystemExit("Nano non-object messages must fail")
    except ValueError:
        pass
    try:
        render_chat([
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "ok", "tool_calls": [{"id": "a"}]},
            {"role": "user", "content": "y"},
        ])
        raise SystemExit("Nano assistant tool_calls must stay refused")
    except ValueError:
        pass
    tools = [{"type": "function", "function": {
        "name": "get_capital",
        "description": "capital city",
        "parameters": {"type": "object", "properties": {"country": {"type": "string"}}},
    }}]
    rendered = render_chat([
        {"role": "user", "content": "Italy?"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_0", "type": "function",
            "function": {"name": "get_capital", "arguments": "{\"country\": \"Italy\"}"},
        }]},
        {"role": "tool", "content": "Rome", "tool_call_id": "call_0"},
    ], tools=tools)
    if "[AVAILABLE_TOOLS]" not in rendered or "[TOOL_CALLS]get_capital[ARGS]" not in rendered:
        raise SystemExit(f"Nano tool render missed official markers: {rendered!r}")
    if "[TOOL_RESULTS]Rome[/TOOL_RESULTS]" not in rendered:
        raise SystemExit(f"Nano tool result missed official markers: {rendered!r}")
    swapped = render_chat([
        {"role": "user", "content": "capitals?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_0", "type": "function",
             "function": {"name": "get_capital", "arguments": "{\"country\": \"Italy\"}"}},
            {"id": "call_1", "type": "function",
             "function": {"name": "get_capital", "arguments": "{\"country\": \"France\"}"}},
        ]},
        {"role": "tool", "content": "Paris", "tool_call_id": "call_1"},
        {"role": "tool", "content": "Rome", "tool_call_id": "call_0"},
    ], tools=tools)
    if swapped.index("[TOOL_RESULTS]Rome[/TOOL_RESULTS]") > swapped.index("[TOOL_RESULTS]Paris[/TOOL_RESULTS]"):
        raise SystemExit(f"Nano tool results must follow call order: {swapped!r}")
    split = render_chat([
        {"role": "user", "content": "capitals?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_0", "type": "function",
             "function": {"name": "get_capital", "arguments": "{\"country\": \"Italy\"}"}},
        ]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "get_capital", "arguments": "{\"country\": \"France\"}"}},
        ]},
        {"role": "tool", "content": "Paris", "tool_call_id": "call_1"},
        {"role": "tool", "content": "Rome", "tool_call_id": "call_0"},
    ], tools=tools)
    if split.index("[TOOL_RESULTS]Rome[/TOOL_RESULTS]") > split.index("[TOOL_RESULTS]Paris[/TOOL_RESULTS]"):
        raise SystemExit(f"Nano split assistant tool results must follow merged call order: {split!r}")
    none_render = render_chat([
        {"role": "user", "content": "Italy?"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_0", "type": "function",
            "function": {"name": "get_capital", "arguments": "{\"country\": \"Italy\"}"},
        }]},
        {"role": "tool", "content": "Rome", "tool_call_id": "call_0"},
        {"role": "user", "content": "thanks"},
    ], tools=tools, offer_tools=False)
    if "[AVAILABLE_TOOLS]" in none_render or "[TOOL_RESULTS]Rome[/TOOL_RESULTS]" not in none_render:
        raise SystemExit(f"tool_choice none must keep history and hide tools: {none_render!r}")
    from text.template import ReplyAssembler
    assembler = ReplyAssembler(tok, tools=tools)
    ids = [tok.tool_calls]
    ids.extend(tok.encode_text("get_capital"))
    ids.append(tok.tool_args)
    ids.extend(tok.encode_text('{"country": "Italy"}'))
    for token in ids:
        assembler.push(token)
    assembler.finish()
    if (len(assembler.tool_calls) != 1
            or assembler.tool_calls[0]["function"]["name"] != "get_capital"):
        raise SystemExit(f"Nano tool assembler missed the call: {assembler.tool_calls}")
    again = ReplyAssembler(tok, tools=tools, messages=[
        {"role": "assistant", "tool_calls": [{"id": "call_0"}]},
    ])
    for token in ids:
        again.push(token)
    again.finish()
    if not again.tool_calls or again.tool_calls[0]["id"] != "call_1":
        raise SystemExit(f"Nano second-round tool id must not reuse call_0: {again.tool_calls}")
    from text.template import next_call_index
    if next_call_index([{"role": "assistant", "tool_calls": [{"id": "call_²"}]}]) != 0:
        raise SystemExit("unicode tool ids must not crash call numbering")
    if next_call_index([{"role": "assistant", "tool_calls": [{"id": "call_" + ("9" * 5000)}]}]) != 0:
        raise SystemExit("oversized tool ids must not crash call numbering")


def test_openai_and_sse(model_dir: Path) -> None:
    port = free_port()
    proc = start_server(model_dir, port, "hello")
    try:
        status, body = post(port, {
            "model": "kestrel-nano",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"non-stream chat completion mismatch: {body}")
        if body["choices"][0]["finish_reason"] != "stop":
            raise SystemExit(f"completed reply must finish with stop: {body}")

        # A second completed request must not reuse the first reply.
        status, again = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or again["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"sequential completion reused prior output: {again}")

        status, multi = post(port, {
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "again"},
            ],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or multi["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"Nano multi-turn chat completion mismatch: {multi}")
        try:
            post(port, {
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hello"},
                ],
                "temperature": 0,
            })
            raise SystemExit("Nano chat ending with assistant must be HTTP 400")
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise SystemExit(f"Nano chat ending with assistant must be HTTP 400: {e.code}")

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
                "temperature": 0,
                "max_tokens": 16,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode()
        if "data: [DONE]" not in raw:
            raise SystemExit(f"SSE stream missing [DONE]: {raw!r}")
        pieces = []
        for line in raw.splitlines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                continue
            chunk = json.loads(data)
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                pieces.append(delta["content"])
        if "".join(pieces) != "hello":
            raise SystemExit(f"SSE content mismatch: {raw!r}")
    finally:
        stop_server(proc)


def test_thinking_and_length_and_utf8(model_dir: Path) -> None:
    port = free_port()
    proc = start_server(model_dir, port, "[THINK]secret[/THINK]\nhello")
    try:
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 64,
        })
        content = body["choices"][0]["message"]["content"]
        reasoning = body["choices"][0]["message"].get("reasoning_content")
        if content != "hello" or "secret" in content or "[THINK]" in content:
            raise SystemExit(f"thinking tokens leaked into the reply: {body}")
        if reasoning != "secret":
            raise SystemExit(f"Nano HTTP must return reasoning_content: {body}")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
                "temperature": 0,
                "max_tokens": 64,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode()
        pieces = []
        reasoned = []
        for line in raw.splitlines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                continue
            chunk = json.loads(data)
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                pieces.append(delta["content"])
            if "reasoning_content" in delta:
                reasoned.append(delta["reasoning_content"])
        streamed = "".join(pieces)
        if streamed != "hello" or "secret" in streamed:
            raise SystemExit(f"stream reply after thinking mismatch: {raw!r}")
        if "".join(reasoned) != "secret":
            raise SystemExit(f"stream must emit reasoning_content: {raw!r}")
    finally:
        stop_server(proc)

    port = free_port()
    proc = start_server(model_dir, port, "[THINK]secret[/THINK]\nhello")
    try:
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 3,
        })
        message = body["choices"][0]["message"]
        if message.get("content"):
            raise SystemExit(f"truncated thinking must not look like an answer: {body}")
        if not message.get("reasoning_content"):
            raise SystemExit(f"truncated thinking must still return reasoning_content: {body}")
        if body["choices"][0]["finish_reason"] != "length":
            raise SystemExit(f"truncated thinking must be length: {body}")
    finally:
        stop_server(proc)

    port = free_port()
    proc = start_server(model_dir, port, "hello")
    try:
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 3,
        })
        if body["choices"][0]["message"]["content"] != "hel":
            raise SystemExit(f"max_tokens cut mismatch: {body}")
        if body["choices"][0]["finish_reason"] != "length":
            raise SystemExit(f"max_tokens stop must be length: {body}")
    finally:
        stop_server(proc)

    port = free_port()
    proc = start_server(model_dir, port, "你")
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
                "temperature": 0,
                "max_tokens": 16,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode()
        pieces = []
        for line in raw.splitlines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                continue
            chunk = json.loads(data)
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                pieces.append(delta["content"])
        joined = "".join(pieces)
        if joined != "你" or "\ufffd" in joined:
            raise SystemExit(f"UTF-8 stream split a character: {raw!r}")
    finally:
        stop_server(proc)


def test_nonstream_cancel(model_dir: Path) -> None:
    port = free_port()
    proc = start_server(model_dir, port, "LEAKED-CANCEL|clean-next", delay=0.08)
    result: dict = {}

    def run_chat() -> None:
        try:
            result["ok"] = post(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0,
                "max_tokens": 32,
            }, timeout=8)
        except urllib.error.HTTPError as e:
            result["status"] = e.code
            result["body"] = json.loads(e.read().decode())
        except Exception as e:
            result["error"] = e

    try:
        worker = threading.Thread(target=run_chat)
        worker.start()
        deadline = time.time() + 5
        while time.time() < deadline:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.3) as resp:
                health = json.loads(resp.read().decode())
            if health.get("slot") == "busy":
                break
            time.sleep(0.02)
        cancel_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/cancel", data=b"{}", method="POST")
        with urllib.request.urlopen(cancel_req, timeout=2) as resp:
            if resp.status != 200:
                raise SystemExit("cancel endpoint failed")
        worker.join(timeout=8)
        if result.get("ok"):
            raise SystemExit(f"cancelled non-stream request returned success: {result['ok']}")
        if result.get("status") != 409:
            raise SystemExit(f"cancelled non-stream request must not look complete: {result}")
        _, body = post(port, {
            "messages": [{"role": "user", "content": "next"}],
            "temperature": 0,
            "max_tokens": 32,
        })
        content = body["choices"][0]["message"]["content"]
        if content != "clean-next" or "LEAKED" in content:
            raise SystemExit(f"cancelled non-stream output polluted the next request: {content!r}")
    finally:
        stop_server(proc)


def test_cancel_then_next(model_dir: Path) -> None:
    port = free_port()
    proc = start_server(model_dir, port, "LEAKED-CANCEL|clean-next", delay=0.08)
    try:
        payload = json.dumps({
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "temperature": 0,
            "max_tokens": 32,
        }).encode()
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        sock.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(payload)}\r\n\r\n".encode()
            + payload
        )
        buf = b""
        deadline = time.time() + 5
        while b'"content": "L"' not in buf and time.time() < deadline:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
        sock.close()
        if b'"content": "L"' not in buf:
            raise SystemExit(f"cancel fixture never streamed the first reply: {buf!r}")
        if b"[DONE]" in buf:
            raise SystemExit(f"cancel fixture finished before disconnect: {buf!r}")

        # The slot is reusable only after cancel cleanup. The next reply must
        # be the second script, with none of the cancelled text.
        deadline = time.time() + 5
        body = None
        last = None
        while time.time() < deadline:
            try:
                _, body = post(port, {
                    "messages": [{"role": "user", "content": "next"}],
                    "temperature": 0,
                    "max_tokens": 32,
                })
                break
            except Exception as e:  # slot may still be cleaning up
                last = e
                time.sleep(0.05)
        if body is None:
            raise SystemExit(f"next request after cancel failed: {last}")
        content = body["choices"][0]["message"]["content"]
        if content != "clean-next":
            raise SystemExit(f"cancelled output polluted the next request: {content!r}")
        if "LEAKED" in content:
            raise SystemExit(f"cancelled output reused: {content!r}")
    finally:
        stop_server(proc)


def test_stream_engine_error(model_dir: Path) -> None:
    port = free_port()
    proc = start_server(model_dir, port, "ENGINE-ERROR")
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
                "temperature": 0,
                "max_tokens": 16,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode()
        if "data: [DONE]" not in raw:
            raise SystemExit(f"stream engine error missing [DONE]: {raw!r}")
        if "mock engine failed" not in raw:
            raise SystemExit(f"stream engine error missing error event: {raw!r}")
    finally:
        stop_server(proc)


def write_fake_engine(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env python3\n" + body)
    path.chmod(0o755)


def test_process_engine_ready_and_stderr(model_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ready = Path(tmp) / "ready-engine"
        write_fake_engine(ready, """
import sys, time
sys.stdout.write("INFO boot=1\\nREADY 4096\\n")
sys.stdout.flush()
sys.stderr.write("load log\\n" * 400)
sys.stderr.flush()
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(ready), str(model_dir), spec=0, ready_timeout=3)
        engine.close()

        failed = Path(tmp) / "fail-engine"
        write_fake_engine(failed, """
import sys
sys.stderr.write("missing official weights\\n")
sys.stderr.flush()
raise SystemExit(1)
""")
        try:
            ProcessEngine(str(failed), str(model_dir), spec=0, ready_timeout=3)
        except EngineError as e:
            if "missing official weights" not in str(e):
                raise SystemExit(f"engine failure lost stderr diagnostic: {e}")
        else:
            raise SystemExit("failed engine should not become READY")

        silent = Path(tmp) / "silent-engine"
        pid_file = Path(tmp) / "silent.pid"
        write_fake_engine(silent, f"""
import os, sys, time
from pathlib import Path
Path({str(pid_file)!r}).write_text(str(os.getpid()))
time.sleep(30)
""")
        try:
            ProcessEngine(str(silent), str(model_dir), spec=0, ready_timeout=0.4)
            raise SystemExit("silent engine should not become READY")
        except EngineError as e:
            if "READY" not in str(e):
                raise SystemExit(f"silent engine must fail READY: {e}")
        deadline = time.time() + 3
        while time.time() < deadline and not pid_file.exists():
            time.sleep(0.05)
        if not pid_file.exists():
            raise SystemExit("silent engine did not record its pid")
        pid = int(pid_file.read_text())
        try:
            os.kill(pid, 0)
        except OSError:
            pass
        else:
            raise SystemExit("READY timeout must stop the unready engine process")

        dying = Path(tmp) / "die-engine"
        write_fake_engine(dying, """
import sys
sys.stdout.write("READY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    if line.startswith("GEN"):
        sys.stdout.write("T 1000\\n")
        sys.stdout.flush()
        raise SystemExit(1)
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(dying), str(model_dir), spec=0, ready_timeout=3)
        cancel = threading.Event()
        started = time.time()
        try:
            list(engine.generate([1, 2, 3], 4, cancel))
        except EngineError:
            pass
        else:
            raise SystemExit("engine exit during generation should fail the request")
        if time.time() - started > 2:
            raise SystemExit("engine exit hung the generation slot")
        started = time.time()
        try:
            list(engine.generate([1, 2, 3], 4, cancel))
        except EngineError:
            pass
        else:
            raise SystemExit("dead engine should fail the next request")
        if time.time() - started > 2:
            raise SystemExit("dead engine hung the next request")
        engine.close()


def test_max_context_limit(model_dir: Path) -> None:
    port = free_port()
    proc = subprocess.Popen(
        [sys.executable, "-B", str(ROOT / "text" / "server.py"),
         "--model-dir", str(model_dir), "--mock-engine", "--host", "127.0.0.1",
         "--port", str(port), "--script", "hello", "--spec", "0",
         "--max-context", "1024"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_health(port)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as resp:
            models = json.loads(resp.read().decode())
        if models["data"][0].get("max_context") != 1024:
            raise SystemExit(f"/v1/models must report max_context: {models}")
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
        })
        if body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"short prompt under --max-context 1024 failed: {body}")
        too_long = "x" * 2000
        try:
            post(port, {
                "messages": [{"role": "user", "content": too_long}],
                "temperature": 0,
            })
            raise SystemExit("prompt past --max-context must fail")
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise SystemExit(f"oversize prompt must be HTTP 400: {e.code}")
    finally:
        stop_server(proc)

    bad = subprocess.run(
        [sys.executable, "-B", str(ROOT / "text" / "server.py"),
         "--model-dir", str(model_dir), "--mock-engine", "--max-context", "1048577"],
        text=True, capture_output=True)
    if bad.returncode == 0 or "1,048,576" not in bad.stderr:
        raise SystemExit(f"text service must refuse --max-context above 1M: {bad}")


def test_spec_policy(model_dir: Path) -> None:
    if resolve_spec("nano", model_dir, None, mock_engine=True) != 0:
        raise SystemExit("mock Nano without an MTP head must stay --spec 0")
    if resolve_spec("nano", model_dir, 0) != 0:
        raise SystemExit("--spec 0 must stay the explicit off switch")
    (model_dir / "params.json").write_text(json.dumps({"mtp": {"n_layers": 1, "depth": 3}}))
    try:
        if resolve_spec("nano", model_dir, None) != 2:
            raise SystemExit("Nano must default to --spec 2 when the native MTP head is present")
        if resolve_spec("nano", model_dir, 0) != 0:
            raise SystemExit("Nano --spec 0 must turn speculative decoding off")
        if resolve_spec("nano", model_dir, 2) != 2:
            raise SystemExit("Nano --spec 2 must stay on when the MTP head is present")
        try:
            resolve_spec("nano", model_dir, 5)
            raise SystemExit("Nano --spec above 4 must be refused")
        except SpecError:
            pass
    finally:
        (model_dir / "params.json").write_bytes(b"x")
    try:
        resolve_spec("nano", model_dir, 2)
        raise SystemExit("Nano --spec 2 without an MTP head must be refused")
    except SpecError:
        pass

    port = free_port()
    proc = subprocess.Popen(
        [sys.executable, "-B", str(ROOT / "text" / "server.py"),
         "--model-dir", str(model_dir), "--mock-engine", "--host", "127.0.0.1",
         "--port", str(port), "--script", "hello", "--spec", "2"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_health(port)
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
        })
        if body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"Nano mock --spec 2 HTTP mismatch: {body}")
    finally:
        stop_server(proc)

    launched = subprocess.run(
        [str(BIN), "--model-dir", str(model_dir), "--mock-engine", "--spec", "-1"],
        text=True, capture_output=True)
    if launched.returncode == 0 or "non-negative" not in (launched.stderr + launched.stdout):
        raise SystemExit(f"launcher must refuse a negative --spec: {launched}")


def test_launcher_starts_mock(model_dir: Path) -> None:
    port = free_port()
    proc = subprocess.Popen(
        [str(BIN), "--model-dir", str(model_dir), "--mock-engine",
         "--host", "127.0.0.1", "--port", str(port), "--script", "hello", "--spec", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_health(port)
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
        })
        if body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"launcher mock service mismatch: {body}")
    finally:
        stop_server(proc)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp) / "official"
        write_official(model_dir)
        test_tekken_template(model_dir)
        test_openai_and_sse(model_dir)
        test_thinking_and_length_and_utf8(model_dir)
        test_cancel_then_next(model_dir)
        test_nonstream_cancel(model_dir)
        test_stream_engine_error(model_dir)
        test_process_engine_ready_and_stderr(model_dir)
        test_max_context_limit(model_dir)
        test_spec_policy(model_dir)
        test_launcher_starts_mock(model_dir)
        test_tools(model_dir)
        test_vision(model_dir)
        test_encode_timeout_drains(model_dir)
        test_sampling_defaults_and_overrides(model_dir)
        test_generation_config_startup_sampling(model_dir)
        test_concurrent_slots(model_dir)
        test_engine_applies_sampling_and_slots(model_dir)
        test_concurrent_vision_keeps_embeddings(model_dir)
        test_concurrent_engine_restart(model_dir)
        test_encode_error_during_admission(model_dir)
        test_slot_error_after_admission(model_dir)
        test_cancel_one_concurrent_request(model_dir)
        test_granted_engine_slots(model_dir)
        test_admission_lock_not_held_across_yield(model_dir)
        test_muse_omitted_sampling_uses_official_defaults(model_dir)
        test_deferred_admission_close_does_not_stop_other_slot(model_dir)
        test_cancel_does_not_stop_reused_slot(model_dir)
        test_admission_cancel_bstops_continued_slot(model_dir)
        test_admission_err_ends_without_done_and_later_slot_admits(model_dir)
    print("PASS text service")


def expect_http_400(port: int, payload: dict) -> str:
    try:
        post(port, payload)
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        if e.code != 400:
            raise SystemExit(f"invalid sampling must be HTTP 400, got {e.code}: {body}")
        return body
    raise SystemExit(f"invalid sampling must fail closed: {payload}")


def test_sampling_defaults_and_overrides(model_dir: Path) -> None:
    omitted = parse_sampling({})
    if omitted != {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}:
        raise SystemExit(f"omitted sampling must use official Nano defaults: {omitted}")
    greedy = parse_sampling({"temperature": 0})
    if greedy["temperature"] != 0.0 or greedy["top_p"] != 1.0 or greedy["min_p"] != 0.005:
        raise SystemExit(f"temperature 0 must stay valid and keep omitted defaults: {greedy}")
    override = parse_sampling({
        "temperature": 0.7, "top_p": 0.9, "min_p": 0.02, "top_k": 20, "seed": 7,
    })
    if override != {"temperature": 0.7, "top_p": 0.9, "min_p": 0.02, "top_k": 20, "seed": 7}:
        raise SystemExit(f"client sampling must override defaults: {override}")
    official = parse_sampling({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005})
    if official != {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}:
        raise SystemExit(f"official Nano sampling must be accepted: {official}")
    keys = sampling_keys(omitted)
    if "temperature=1.0" not in keys or "top_p=1.0" not in keys or "min_p=0.005" not in keys:
        raise SystemExit(f"engine keys must carry official defaults: {keys}")
    if "temperature=0.0" not in sampling_keys({"temperature": 0}):
        raise SystemExit("temperature 0 must still travel to the engine")

    for bad in (
        {"temperature": -0.1},
        {"temperature": True},
        {"temperature": "hot"},
        {"top_p": 0},
        {"top_p": 1.1},
        {"min_p": -0.01},
        {"min_p": 1.1},
        {"top_k": -2},
        {"seed": 1.5},
    ):
        try:
            parse_sampling(bad)
        except ValueError:
            pass
        else:
            raise SystemExit(f"invalid sampling must fail closed: {bad}")

    port = free_port()
    proc = start_server(model_dir, port, "hello")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
            health = json.loads(resp.read().decode())
        if health.get("sampling") != {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}:
            raise SystemExit(f"Nano health must expose official startup sampling: {health}")
        status, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"temperature 0 must still work: {body}")

        status, omitted_http = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
        })
        if status != 200 or omitted_http["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"omitted sampling must use Nano defaults and succeed: {omitted_http}")

        status, official_http = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 1.0,
            "top_p": 1.0,
            "min_p": 0.005,
            "max_tokens": 16,
        })
        if status != 200 or official_http["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"official Nano sampling must not be rejected: {official_http}")

        status, override_http = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.7,
            "top_p": 0.9,
            "min_p": 0.02,
            "max_tokens": 16,
        })
        if status != 200 or override_http["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"client sampling override must be accepted: {override_http}")

        rejected = expect_http_400(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 1.0,
            "top_p": 0,
        })
        if "Phase 4 replay uses temperature 0" in rejected:
            raise SystemExit("serve must stop rejecting temperature other than 0")
        expect_http_400(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": -1,
        })
        expect_http_400(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "min_p": 2,
        })
    finally:
        stop_server(proc)

    port = free_port()
    proc = start_server(model_dir, port, "hello", max_context=262144, spec=2)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
            health = json.loads(resp.read().decode())
        if health.get("slots") != 1 or health.get("spec") != 2:
            raise SystemExit(f"default serve must keep one slot and --spec 2: {health}")
        if health.get("sampling") != {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}:
            raise SystemExit(f"Nano health must expose official startup sampling: {health}")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as resp:
            models = json.loads(resp.read().decode())
        if models["data"][0].get("max_context") != 262144:
            raise SystemExit(f"--max-context 262144 must stay available: {models}")
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
        })
        if body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"256k context and --spec 2 must keep serving: {body}")
    finally:
        stop_server(proc)


def test_concurrent_slots(model_dir: Path) -> None:
    bad = subprocess.run(
        [sys.executable, "-B", str(ROOT / "text" / "server.py"),
         "--model-dir", str(model_dir), "--mock-engine", "--slots", "0"],
        text=True, capture_output=True)
    if bad.returncode == 0 or "--slots" not in bad.stderr:
        raise SystemExit(f"text service must refuse --slots 0: {bad}")

    launched = subprocess.run(
        [str(BIN), "--model-dir", str(model_dir), "--mock-engine", "--slots", "6", "--check"],
        text=True, capture_output=True)
    if launched.returncode != 0:
        raise SystemExit(f"launcher must accept --slots 6: {launched}")
    refused = subprocess.run(
        [str(BIN), "--model-dir", str(model_dir), "--mock-engine", "--slots", "0", "--check"],
        text=True, capture_output=True)
    if refused.returncode == 0 or "--slots" not in (refused.stderr + refused.stdout):
        raise SystemExit(f"launcher must refuse --slots 0: {refused}")

    port = free_port()
    proc = start_server(model_dir, port, "hello", delay=0.12, slots=6)
    results: list = []
    errors: list = []

    def run_one() -> None:
        try:
            results.append(post(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 1.0,
                "top_p": 1.0,
                "min_p": 0.005,
                "max_tokens": 16,
            }, timeout=8))
        except Exception as e:
            errors.append(e)

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
            health = json.loads(resp.read().decode())
        if health.get("slots") != 6:
            raise SystemExit(f"--slots 6 must be reported: {health}")
        workers = [threading.Thread(target=run_one) for _ in range(6)]
        started = time.time()
        for worker in workers:
            worker.start()
        peak = 0
        deadline = time.time() + 3
        while time.time() < deadline and any(worker.is_alive() for worker in workers):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as resp:
                health = json.loads(resp.read().decode())
            peak = max(peak, int(health.get("busy_slots") or 0))
            if peak >= 6:
                break
            time.sleep(0.02)
        for worker in workers:
            worker.join(timeout=8)
        elapsed = time.time() - started
        if errors:
            raise SystemExit(f"6 concurrent requests failed: {errors}")
        if len(results) != 6 or any(item[1]["choices"][0]["message"]["content"] != "hello" for item in results):
            raise SystemExit(f"6 concurrent replies mismatch: {results}")
        if peak < 6:
            raise SystemExit(f"--slots 6 must run 6 requests together, peak busy_slots={peak}")
        if elapsed > 2.5:
            raise SystemExit(f"6 concurrent slots serialized: {elapsed:.2f}s")
    finally:
        stop_server(proc)


def test_engine_applies_sampling_and_slots(model_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "engine.log"
        engine_bin = Path(tmp) / "sample-engine"
        write_fake_engine(engine_bin, f"""
import sys
from pathlib import Path
log = Path({str(log)!r})
log.write_text("argv " + " ".join(sys.argv[1:]) + "\\n")
sys.stdout.write("READY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    log.write_text(log.read_text() + line)
    if line.startswith("GEN ") or line.startswith("GENI "):
        sys.stdout.write("T 1000\\nDONE 1 1 1 0 stop\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=0, ready_timeout=3)
        tokens = list(engine.generate([1, 2, 3], 4, threading.Event(), sampling={
            "temperature": 1.0, "top_p": 1.0, "min_p": 0.005,
        }))
        engine.close()
        recorded = log.read_text()
        if tokens != [1000]:
            raise SystemExit(f"sampled GEN must still yield tokens: {tokens}")
        if "temperature=1.0" not in recorded or "top_p=1.0" not in recorded or "min_p=0.005" not in recorded:
            raise SystemExit(f"ProcessEngine must apply official sampling keys: {recorded}")
        if "--max-running" in recorded.splitlines()[0]:
            raise SystemExit(f"single-slot engine must not require --max-running: {recorded}")

        greedy_log = Path(tmp) / "greedy.log"
        greedy_bin = Path(tmp) / "greedy-engine"
        write_fake_engine(greedy_bin, f"""
import sys
from pathlib import Path
log = Path({str(greedy_log)!r})
sys.stdout.write("READY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    with log.open("a") as fh:
        fh.write(line)
    if line.startswith("GEN "):
        sys.stdout.write("T 1000\\nDONE 1 1 1 0 stop\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(greedy_bin), str(model_dir), spec=0, ready_timeout=3)
        list(engine.generate([1, 2, 3], 4, threading.Event(), sampling={"temperature": 0}))
        engine.close()
        greedy_line = greedy_log.read_text()
        if "temperature=0.0" not in greedy_line:
            raise SystemExit(f"temperature 0 must still be applied: {greedy_line}")

        batch_log = Path(tmp) / "batch.log"
        batch_bin = Path(tmp) / "batch-engine"
        write_fake_engine(batch_bin, f"""
import sys
from pathlib import Path
log = Path({str(batch_log)!r})
log.write_text("argv " + " ".join(sys.argv[1:]) + "\\n")
sys.stdout.write("READY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    log.write_text(log.read_text() + line)
    if line.startswith("BGEN "):
        slot = line.split()[1]
        sys.stdout.write("T 1000\\nDONE 1 3 1 0 length\\n")
        sys.stdout.write(f"BADM {{slot}} 1\\n")
        sys.stdout.write(f"BT {{slot}} 1001\\n")
        sys.stdout.write(f"BDONE {{slot}} 2 stop 1.0\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(batch_bin), str(model_dir), spec=2, ready_timeout=3,
                               max_context=262144, slots=6)
        tokens = list(engine.generate([1, 2, 3], 4, threading.Event(), sampling={
            "temperature": 0.7, "top_p": 0.9, "min_p": 0.02,
        }, slot=3))
        engine.close()
        batch = batch_log.read_text()
        if tokens != [1000, 1001]:
            raise SystemExit(f"slot generate must read admission and batch tokens: {tokens}")
        if "--max-running 6" not in batch.splitlines()[0]:
            raise SystemExit(f"--slots 6 must start the engine with --max-running 6: {batch}")
        if "BGEN 3 4 temperature=0.7 top_p=0.9 min_p=0.02" not in batch:
            raise SystemExit(f"client sampling override must reach BGEN: {batch}")
        if "--max-context 262144" not in batch.splitlines()[0] or "--spec 2" not in batch.splitlines()[0]:
            raise SystemExit(f"slots path must keep 256k context and --spec 2: {batch}")



def test_tools(model_dir: Path) -> None:
    port = free_port()
    proc = start_server(model_dir, port, '[TOOL_CALL]get_capital[ARGS]{"country": "Italy"}')
    tools = [{"type": "function", "function": {
        "name": "get_capital",
        "description": "capital city",
        "parameters": {"type": "object", "properties": {"country": {"type": "string"}}},
    }}]
    try:
        status, body = post(port, {
            "messages": [{"role": "user", "content": "capital of Italy?"}],
            "tools": tools,
            "temperature": 0,
            "max_tokens": 128,
        })
        calls = body["choices"][0]["message"].get("tool_calls") or []
        if (status != 200 or body["choices"][0]["finish_reason"] != "tool_calls"
                or not calls or calls[0]["function"]["name"] != "get_capital"):
            raise SystemExit(f"Nano tool call mismatch: {body}")
        try:
            post(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "tools": tools,
                "tool_choice": "required",
                "temperature": 0,
            })
            raise SystemExit("unsupported tool_choice must fail")
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise SystemExit(f"unsupported tool_choice must be HTTP 400: {e.code}")
    finally:
        stop_server(proc)
    port = free_port()
    proc = start_server(model_dir, port, "hello")
    try:
        try:
            status, body = post(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "tools": tools,
                "tool_choice": "none",
                "temperature": 0,
                "max_tokens": 16,
            })
        except urllib.error.HTTPError as e:
            raise SystemExit(f"tool_choice none must keep text replies: {e}")
        if status != 200 or body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"tool_choice none must keep text replies: {body}")
        status, body = post(port, {
            "messages": [
                {"role": "user", "content": "Italy?"},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_0", "type": "function",
                    "function": {"name": "get_capital", "arguments": "{\"country\": \"Italy\"}"},
                }]},
                {"role": "tool", "content": "Rome", "tool_call_id": "call_0"},
                {"role": "user", "content": "thanks"},
            ],
            "tools": tools,
            "tool_choice": "none",
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"tool_choice none must keep tool history: {body}")
        status, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"Nano text path broke after tools work: {body}")
        try:
            post(port, {
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "a"}]},
                    {"role": "user", "content": "again"},
                ],
                "temperature": 0,
            })
            raise SystemExit("Nano tool_calls without tools must stay HTTP 400")
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise SystemExit(f"Nano tool_calls without tools must be HTTP 400: {e.code}")
        try:
            post(port, {
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,aaaa"}},
                ]}],
                "temperature": 0,
            })
            raise SystemExit("Nano image parts must stay HTTP 400 while vision is off")
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise SystemExit(f"Nano image parts must be HTTP 400: {e.code}")
        status, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"Nano text path broke after image refusal: {body}")
    finally:
        stop_server(proc)


def test_vision(model_dir: Path) -> None:
    from text.vision import expand_image_pads
    tok = Tekken(model_dir / "tekken.json")
    ids = encode_chat(tok, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": PNG}},
        {"type": "text", "text": "What color?"},
    ]}], allow_images=True)
    pad = tok.special_id("[IMG]")
    if ids.count(pad) != 1:
        raise SystemExit(f"Nano vision template must place one [IMG] placeholder: {ids}")
    expanded = expand_image_pads(ids, pad, [4])
    if expanded.count(pad) != 4:
        raise SystemExit(f"Nano vision must expand one [IMG] to encoder rows: {expanded}")
    port = free_port()
    proc = start_server(model_dir, port, "red", vision=True)
    try:
        status, body = post(port, {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": PNG}},
                {"type": "text", "text": "What color is this image?"},
            ]}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or body["choices"][0]["message"]["content"] != "red":
            raise SystemExit(f"Nano vision HTTP must accept image parts: {body}")
        status, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or body["choices"][0]["message"]["content"] != "red":
            raise SystemExit(f"Nano text path broke after vision: {body}")
        try:
            post(port, {
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.invalid/x.png"}},
                ]}],
                "temperature": 0,
            })
            raise SystemExit("Nano remote image URLs must stay HTTP 400")
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise SystemExit(f"Nano remote image URLs must be HTTP 400: {e.code}")
    finally:
        stop_server(proc)
    port = free_port()
    proc = start_server(model_dir, port, "ENCODE-ERROR", vision=True)
    try:
        try:
            post(port, {
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": PNG}},
                    {"type": "text", "text": "What color is this image?"},
                ]}],
                "temperature": 0,
            })
            raise SystemExit("Nano encoder failure must stay HTTP 500")
        except urllib.error.HTTPError as e:
            if e.code != 500:
                raise SystemExit(f"Nano encoder failure must be HTTP 500: {e.code}")
        try:
            post(port, {
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": PNG}},
                    {"type": "text", "text": "What color is this image?"},
                ]}],
                "temperature": 0,
                "stream": True,
            })
            raise SystemExit("Nano streamed encoder failure must stay HTTP 500")
        except urllib.error.HTTPError as e:
            if e.code != 500:
                raise SystemExit(f"Nano streamed encoder failure must be HTTP 500: {e.code}")
    finally:
        stop_server(proc)


def test_encode_timeout_drains(model_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        engine_bin = Path(tmp) / "slow-enc"
        write_fake_engine(engine_bin, """
import sys, time
sys.stdout.write("READY 4096\\n")
sys.stdout.flush()
n = 0
for line in sys.stdin:
    if line.startswith("ENC "):
        n += 1
        out = line.split()[2]
        if n == 1:
            time.sleep(1.2)
            open(out, "wb").write(b"late")
            sys.stdout.write("ENC OK 4\\n")
        else:
            open(out, "wb").write(b"next")
            sys.stdout.write("ENC OK 7\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=0, ready_timeout=3,
                               vision=True, encode_timeout=0.3)
        try:
            engine.encode_images([PNG])
        except EngineError as e:
            if "timed out" not in str(e):
                raise SystemExit(f"slow encode must time out: {e}")
        else:
            raise SystemExit("slow encode should time out")
        engine.encode_timeout = 5
        rows, _path = engine.encode_images([PNG])
        if rows != [7]:
            raise SystemExit(f"late ENC reply leaked into the next encode: {rows}")
        engine.close()

        failed = Path(tmp) / "err-enc"
        write_fake_engine(failed, """
import sys
sys.stdout.write("READY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    if line.startswith("ENC "):
        sys.stdout.write("ENC ERR encoder oom\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(failed), str(model_dir), spec=0, ready_timeout=3, vision=True)
        try:
            engine.encode_images([PNG])
        except EngineError as e:
            if "encoder oom" not in str(e):
                raise SystemExit(f"ENC ERR must stay an engine failure: {e}")
        except ValueError as e:
            raise SystemExit(f"ENC ERR must not look like a client error: {e}")
        else:
            raise SystemExit("ENC ERR should fail encode")
        engine.close()

        hung = Path(tmp) / "hung-enc"
        write_fake_engine(hung, """
import sys, time
sys.stdout.write("READY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    if line.startswith("ENC "):
        time.sleep(30)
        continue
    if line.startswith("GEN "):
        sys.stdout.write("T 1000\\nDONE 1 1 1 0 stop\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(hung), str(model_dir), spec=0, ready_timeout=3,
                               vision=True, encode_timeout=0.3)
        try:
            engine.encode_images([PNG])
        except EngineError as e:
            if "timed out" not in str(e):
                raise SystemExit(f"hung encode must time out: {e}")
        else:
            raise SystemExit("hung encode should time out")
        tokens = list(engine.generate([1, 2, 3], 4, threading.Event()))
        if tokens != [1000]:
            raise SystemExit(f"hung encode must restart the engine for later text: {tokens}")
        engine.close()

        restarted = Path(tmp) / "restart-enc"
        marker = Path(tmp) / "restarted"
        write_fake_engine(restarted, f"""
import sys, time
from pathlib import Path
flag = Path({str(marker)!r})
sys.stdout.write("READY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    if line.startswith("ENC "):
        if not flag.exists():
            flag.write_text("1")
            time.sleep(30)
            continue
        out = line.split()[2]
        open(out, "wb").write(b"ok")
        sys.stdout.write("ENC OK 3\\n")
        sys.stdout.flush()
        continue
    if line.startswith("GEN ") or line.startswith("GENI "):
        sys.stdout.write("T 1000\\nDONE 1 1 1 0 stop\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(restarted), str(model_dir), spec=0, ready_timeout=3,
                               vision=True, encode_timeout=0.3)
        try:
            engine.encode_images([PNG])
        except EngineError as e:
            if "timed out" not in str(e):
                raise SystemExit(f"restart encode must time out: {e}")
        else:
            raise SystemExit("restart encode should time out")
        engine.encode_timeout = 5
        rows, _path = engine.encode_images([PNG])
        if rows != [3]:
            raise SystemExit(f"restarted engine must encode on the new stdout queue: {rows}")
        tokens = list(engine.generate([1, 2, 3], 4, threading.Event()))
        if tokens != [1000]:
            raise SystemExit(f"restarted engine must generate after encode: {tokens}")
        engine.close()


def test_concurrent_vision_keeps_embeddings(model_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        engine_bin = Path(tmp) / "vision-engine"
        write_fake_engine(engine_bin, """
import sys
sys.stdout.write("INFO batch_slots=2\\nREADY 4096\\n")
sys.stdout.flush()
n = 0
for line in sys.stdin:
    if line.startswith("ENC "):
        n += 1
        out = line.split()[2]
        open(out, "wb").write(f"emb{n}".encode())
        sys.stdout.write("ENC OK 4\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=0, ready_timeout=3,
                               vision=True, slots=2)
        paths: list[str] = []
        errors: list = []

        def encode_one() -> None:
            try:
                _rows, path = engine.encode_images([PNG])
                if path is None:
                    raise RuntimeError("encode returned no embeddings path")
                paths.append(path)
            except Exception as e:
                errors.append(e)

        workers = [threading.Thread(target=encode_one) for _ in range(2)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=5)
        try:
            if errors:
                raise SystemExit(f"concurrent vision encode failed: {errors}")
            if len(paths) != 2:
                raise SystemExit(f"concurrent vision encode missing paths: {paths}")
            if paths[0] == paths[1]:
                raise SystemExit(f"concurrent vision encodes shared one embeddings path: {paths}")
            missing = [path for path in paths if not Path(path).is_file()]
            if missing:
                raise SystemExit(f"later encode deleted earlier embeddings: {missing}")
            engine.release_embeddings(paths[0])
            engine.release_embeddings(paths[1])
        finally:
            engine.close()


def test_concurrent_engine_restart(model_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "starts.log"
        engine_bin = Path(tmp) / "restart-engine"
        write_fake_engine(engine_bin, f"""
import os, sys, time
from pathlib import Path
log = Path({str(log)!r})
with log.open("a") as fh:
    fh.write(str(os.getpid()) + "\\n")
time.sleep(0.2)
sys.stdout.write("INFO batch_slots=2\\nREADY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    if line.startswith("BGEN "):
        slot = line.split()[1]
        sys.stdout.write("T 1000\\nDONE 1 3 1 0 length\\n")
        sys.stdout.write(f"BADM {{slot}} 1\\n")
        sys.stdout.write(f"BT {{slot}} 1001\\n")
        sys.stdout.write(f"BDONE {{slot}} 2 stop 1.0\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=0, ready_timeout=3, slots=2)
        engine.proc.kill()
        engine.proc.wait(timeout=2)
        errors: list = []
        tokens: list = []

        def run_slot(slot: int) -> None:
            try:
                tokens.append(list(engine.generate([1, 2, 3], 4, threading.Event(), slot=slot)))
            except Exception as e:
                errors.append(e)

        workers = [threading.Thread(target=run_slot, args=(slot,)) for slot in (0, 1)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=8)
        try:
            starts = [line for line in log.read_text().splitlines() if line.strip()]
            if errors:
                raise SystemExit(f"concurrent restart generate failed: {errors}")
            if len(starts) != 2:
                raise SystemExit(f"concurrent restart must start the engine once: {starts}")
            if len(tokens) != 2 or any(item != [1000, 1001] for item in tokens):
                raise SystemExit(f"restarted slots must generate: {tokens}")
        finally:
            engine.close()


def test_encode_error_during_admission(model_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "admit.log"
        engine_bin = Path(tmp) / "admit-enc-engine"
        write_fake_engine(engine_bin, f"""
import sys
from pathlib import Path
log = Path({str(log)!r})
sys.stdout.write("INFO batch_slots=2\\nREADY 4096\\n")
sys.stdout.flush()
pending = None
log.write_text("")
for line in sys.stdin:
    log.write_text(log.read_text() + line)
    if line.startswith("BGEN "):
        pending = line.split()[1]
        continue
    if line.startswith("ENC "):
        sys.stdout.write("ERR encode-blocked\\n")
        sys.stdout.flush()
        if pending is not None:
            slot = pending
            sys.stdout.write("T 1000\\nDONE 1 3 1 0 length\\n")
            sys.stdout.write(f"BADM {{slot}} 1\\n")
            sys.stdout.write(f"BT {{slot}} 1001\\n")
            sys.stdout.write(f"BDONE {{slot}} 2 stop 1.0\\n")
            sys.stdout.flush()
            pending = None
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=0, ready_timeout=3,
                               vision=True, slots=2, encode_timeout=1.0)
        gen_err: list = []

        def admit() -> None:
            try:
                list(engine.generate([1, 2, 3], 4, threading.Event(), slot=0))
            except Exception as e:
                gen_err.append(e)

        worker = threading.Thread(target=admit)
        worker.start()
        deadline = time.time() + 3
        while time.time() < deadline:
            if log.exists() and "BGEN " in log.read_text():
                break
            time.sleep(0.02)
        started = time.time()
        try:
            engine.encode_images([PNG])
            raise SystemExit("encode during admission must fail closed")
        except EngineError as e:
            if "encode-blocked" not in str(e):
                raise SystemExit(f"encode error must reach the encoder, not time out: {e}")
            if time.time() - started > 0.8:
                raise SystemExit("encode error during admission waited for the encode timeout")
        worker.join(timeout=5)
        engine.close()
        if worker.is_alive():
            raise SystemExit("admission did not finish after the encode error")


def test_slot_error_after_admission(model_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        engine_bin = Path(tmp) / "slot-err-engine"
        write_fake_engine(engine_bin, """
import sys
sys.stdout.write("INFO batch_slots=2\\nREADY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    if line.startswith("BGEN "):
        slot = line.split()[1]
        sys.stdout.write("T 1000\\nDONE 1 3 1 0 length\\n")
        sys.stdout.write(f"BADM {slot} 1\\n")
        sys.stdout.write("ERR slot-broke\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=0, ready_timeout=3, slots=2)
        started = time.time()
        try:
            list(engine.generate([1, 2, 3], 4, threading.Event(), slot=0))
            raise SystemExit("slot error after admission must fail closed")
        except EngineError as e:
            if "slot-broke" not in str(e):
                raise SystemExit(f"slot error after admission was dropped: {e}")
            if time.time() - started > 1.5:
                raise SystemExit("slot error after admission hung waiting for BDONE")
        engine.close()


def test_cancel_one_concurrent_request(model_dir: Path) -> None:
    port = free_port()
    proc = start_server(model_dir, port, "hello", delay=0.2, slots=6)
    results: list = []
    errors: list = []

    def run_one() -> None:
        try:
            results.append(("ok", post(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0,
                "max_tokens": 16,
            }, timeout=8)))
        except urllib.error.HTTPError as e:
            results.append(("http", e.code))
        except Exception as e:
            errors.append(e)

    try:
        workers = [threading.Thread(target=run_one) for _ in range(6)]
        for worker in workers:
            worker.start()
        deadline = time.time() + 3
        peak = 0
        while time.time() < deadline:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as resp:
                health = json.loads(resp.read().decode())
            peak = max(peak, int(health.get("busy_slots") or 0))
            if peak >= 6:
                break
            time.sleep(0.02)
        if peak < 6:
            raise SystemExit(f"cancel fixture never reached 6 busy slots: {peak}")
        cancel_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/cancel", data=b"{}", method="POST")
        with urllib.request.urlopen(cancel_req, timeout=2) as resp:
            if resp.status != 200:
                raise SystemExit("cancel endpoint failed")
        for worker in workers:
            worker.join(timeout=8)
        if errors:
            raise SystemExit(f"concurrent cancel requests failed: {errors}")
        cancelled = [item for item in results if item[0] == "http" and item[1] == 409]
        succeeded = [item for item in results if item[0] == "ok"]
        if len(cancelled) != 1 or len(succeeded) != 5:
            raise SystemExit(
                f"cancel must stop one concurrent request, cancelled={len(cancelled)} "
                f"succeeded={len(succeeded)} results={results}")
        if any(item[1][1]["choices"][0]["message"]["content"] != "hello" for item in succeeded):
            raise SystemExit(f"uncancelled concurrent replies mismatch: {succeeded}")
    finally:
        stop_server(proc)


def test_granted_engine_slots(model_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "grant.log"
        engine_bin = Path(tmp) / "grant-engine"
        write_fake_engine(engine_bin, f"""
import sys
from pathlib import Path
log = Path({str(log)!r})
log.write_text("argv " + " ".join(sys.argv[1:]) + "\\n")
sys.stdout.write("INFO batch_slots=2\\nREADY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    log.write_text(log.read_text() + line)
    if line.startswith("BGEN "):
        slot = int(line.split()[1])
        if slot >= 2:
            sys.stdout.write("ERR BGEN: no such free slot (2 slots) or a bad max_new\\n")
            sys.stdout.flush()
            continue
        sys.stdout.write("T 1000\\nDONE 1 3 1 0 length\\n")
        sys.stdout.write(f"BADM {{slot}} 1\\n")
        sys.stdout.write(f"BT {{slot}} 1001\\n")
        sys.stdout.write(f"BDONE {{slot}} 2 stop 1.0\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=0, ready_timeout=3, slots=6)
        try:
            if engine.slots != 2:
                raise SystemExit(f"granted batch_slots must replace asked slots: {engine.slots}")
            tokens = list(engine.generate([1, 2, 3], 4, threading.Event(), slot=1))
            if tokens != [1000, 1001]:
                raise SystemExit(f"granted slot generate mismatch: {tokens}")
            try:
                list(engine.generate([1, 2, 3], 4, threading.Event(), slot=3))
                raise SystemExit("slot beyond the granted count must fail closed")
            except EngineError as e:
                if "outside" not in str(e):
                    raise SystemExit(f"ungranted slot must be refused before BGEN: {e}")
            recorded = log.read_text()
            if "BGEN 3 " in recorded:
                raise SystemExit(f"serve must not send BGEN to an ungranted slot: {recorded}")
        finally:
            engine.close()


def test_admission_lock_not_held_across_yield(model_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        engine_bin = Path(tmp) / "admit-lock-engine"
        write_fake_engine(engine_bin, """
import sys, time
sys.stdout.write("INFO batch_slots=2\\nREADY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    if line.startswith("BGEN "):
        slot = line.split()[1]
        sys.stdout.write("T 1000\\n")
        sys.stdout.flush()
        if slot == "0":
            time.sleep(0.4)
        sys.stdout.write("DONE 1 3 1 0 length\\n")
        sys.stdout.write(f"BADM {slot} 1\\n")
        sys.stdout.write(f"BT {slot} 1001\\n")
        sys.stdout.write(f"BDONE {slot} 2 stop 1.0\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=0, ready_timeout=3, slots=2)
        got_token = threading.Event()
        resume = threading.Event()
        slot0_tokens: list = []
        slot0_err: list = []

        def consume_slot0() -> None:
            try:
                gen = engine.generate([1, 2, 3], 4, threading.Event(), slot=0)
                slot0_tokens.append(next(gen))
                got_token.set()
                resume.wait(timeout=3)
                slot0_tokens.extend(list(gen))
            except Exception as e:
                slot0_err.append(e)
                got_token.set()

        worker = threading.Thread(target=consume_slot0)
        worker.start()
        if not got_token.wait(timeout=3):
            engine.close()
            raise SystemExit("slot 0 never yielded its first token")
        started = time.time()
        try:
            tokens = list(engine.generate([4, 5, 6], 4, threading.Event(), slot=1))
        finally:
            resume.set()
            worker.join(timeout=5)
            engine.close()
        elapsed = time.time() - started
        if slot0_err:
            raise SystemExit(f"paused slot 0 failed: {slot0_err}")
        if tokens != [1000, 1001]:
            raise SystemExit(f"slot 1 must admit while slot 0 is paused: {tokens}")
        if elapsed > 0.35:
            raise SystemExit(f"admission lock stayed held across token yield: {elapsed:.2f}s")
        if slot0_tokens != [1000, 1001]:
            raise SystemExit(f"paused slot 0 tokens mismatch: {slot0_tokens}")


def test_muse_omitted_sampling_uses_official_defaults(model_dir: Path) -> None:
    omitted = parse_sampling({}, family="muse")
    if omitted != {"temperature": 1.0, "top_p": 0.95, "top_k": 64}:
        raise SystemExit(f"Muse omitted sampling must use official defaults: {omitted}")
    nano = parse_sampling({}, family="nano")
    if nano != {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}:
        raise SystemExit(f"Nano omitted sampling must keep official defaults: {nano}")
    parsed = parse_chat({
        "messages": [{"role": "user", "content": "hello"}],
    }, 16, family="muse")
    if parsed[-1] != {"temperature": 1.0, "top_p": 0.95, "top_k": 64}:
        raise SystemExit(f"Muse parse_chat must keep official omitted sampling: {parsed[-1]}")
    keys = sampling_keys(omitted, family="muse")
    if ("temperature=1.0" not in keys or "top_p=0.95" not in keys or "top_k=64" not in keys
            or "min_p=" in keys):
        raise SystemExit(f"Muse omitted sampling must not inherit Nano min_p: {keys}")
    greedy = parse_sampling({"temperature": 0}, family="muse")
    if greedy["temperature"] != 0.0 or greedy["top_p"] != 0.95 or greedy["top_k"] != 64:
        raise SystemExit(f"Muse temperature 0 must stay valid and keep omitted defaults: {greedy}")
    client = parse_sampling({"temperature": 0.7, "top_p": 0.9}, family="muse")
    if client["temperature"] != 0.7 or client["top_p"] != 0.9 or client["top_k"] != 64:
        raise SystemExit(f"Muse client sampling must still override: {client}")

    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "muse.log"
        engine_bin = Path(tmp) / "muse-engine"
        write_fake_engine(engine_bin, f"""
import sys
from pathlib import Path
log = Path({str(log)!r})
sys.stdout.write("READY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    with log.open("a") as fh:
        fh.write(line)
    if line.startswith("GEN "):
        sys.stdout.write("T 1000\\nDONE 1 1 1 0 stop\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=0, ready_timeout=3,
                               family="muse")
        list(engine.generate([1, 2, 3], 4, threading.Event(), sampling=omitted))
        engine.close()
        recorded = log.read_text()
        if "temperature=1.0" not in recorded or "top_p=0.95" not in recorded or "top_k=64" not in recorded:
            raise SystemExit(f"Muse omitted sampling must use official GEN keys: {recorded}")
        if "min_p=0.005" in recorded:
            raise SystemExit(f"Muse omitted sampling inherited Nano min_p: {recorded}")


def test_generation_config_startup_sampling(model_dir: Path) -> None:
    nano_defaults = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
    muse_defaults = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    if load_startup_sampling(model_dir, "nano") != nano_defaults:
        raise SystemExit("Nano startup sampling must use official defaults when generation_config.json is absent")
    if load_startup_sampling(model_dir, "muse") != muse_defaults:
        raise SystemExit("Muse startup sampling must use official defaults when generation_config.json is absent")

    config_path = model_dir / "generation_config.json"
    try:
        config_path.write_text(json.dumps({
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "transformers_version": "4.51.0",
            "temperature": 0.8,
            "top_p": 0.9,
            "min_p": 0.01,
            "top_k": 40,
        }))
        loaded = load_startup_sampling(model_dir, "nano")
        if loaded != {"temperature": 0.8, "top_p": 0.9, "min_p": 0.01, "top_k": 40}:
            raise SystemExit(f"generation_config.json must overlay Nano sampling and ignore HF fields: {loaded}")
        parsed = parse_sampling({}, defaults=loaded)
        if parsed != loaded:
            raise SystemExit(f"omitted request fields must keep generation_config defaults: {parsed}")
        override = parse_sampling({"temperature": 0, "top_k": 8}, defaults=loaded)
        if override["temperature"] != 0.0 or override["top_k"] != 8 or override["top_p"] != 0.9:
            raise SystemExit(f"client sampling must override generation_config defaults: {override}")

        port = free_port()
        proc = start_server(model_dir, port, "hello")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                health = json.loads(resp.read().decode())
            if health.get("sampling") != loaded:
                raise SystemExit(f"health must expose generation_config startup sampling: {health}")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=2) as resp:
                v1_health = json.loads(resp.read().decode())
            if v1_health.get("sampling") != loaded:
                raise SystemExit(f"/v1/health must expose generation_config startup sampling: {v1_health}")
            status, body = post(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 16,
            })
            if status != 200 or body["choices"][0]["message"]["content"] != "hello":
                raise SystemExit(f"generation_config omitted sampling must keep serving: {body}")
            status, greedy = post(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0,
                "max_tokens": 16,
            })
            if status != 200 or greedy["choices"][0]["message"]["content"] != "hello":
                raise SystemExit(f"explicit temperature 0 must stay valid: {greedy}")
            expect_http_400(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "top_p": 0,
            })
        finally:
            stop_server(proc)
            leftover = ""
            if proc.stdout is not None:
                leftover = proc.stdout.read()
            if "sampling temperature=0.8 top_p=0.9 min_p=0.01 top_k=40" not in leftover:
                raise SystemExit(f"startup banner must log generation_config sampling: {leftover!r}")

        config_path.write_text(json.dumps({
            "do_sample": False,
            "temperature": 1.0,
            "top_p": 0.95,
            "bos_token_id": 1,
            "eos_token_id": [2, 3],
            "transformers_version": "4.51.0",
        }))
        greedy_defaults = load_startup_sampling(model_dir, "nano")
        if greedy_defaults.get("temperature") != 0.0 or greedy_defaults.get("top_p") != 0.95:
            raise SystemExit(f"do_sample false must load greedy temperature 0: {greedy_defaults}")
        if greedy_defaults.get("min_p") != 0.005:
            raise SystemExit(f"do_sample false must keep omitted Nano min_p: {greedy_defaults}")

        config_path.write_text("{not json")
        try:
            load_startup_sampling(model_dir, "nano")
            raise SystemExit("invalid generation_config.json must fail closed")
        except ValueError:
            pass
        refused = subprocess.run(
            [sys.executable, "-B", str(ROOT / "text" / "server.py"),
             "--model-dir", str(model_dir), "--mock-engine", "--host", "127.0.0.1", "--port", "9"],
            text=True, capture_output=True)
        if refused.returncode == 0 or "generation_config.json" not in (refused.stderr + refused.stdout):
            raise SystemExit(f"invalid generation_config.json must refuse startup: {refused}")

        config_path.write_text(json.dumps({"temperature": -1, "bos_token_id": 1}))
        try:
            load_startup_sampling(model_dir, "nano")
            raise SystemExit("invalid generation_config sampling must fail closed")
        except ValueError:
            pass
    finally:
        if config_path.exists():
            config_path.unlink()


def test_deferred_admission_close_does_not_stop_other_slot(model_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "close-admit.log"
        engine_bin = Path(tmp) / "close-admit-engine"
        write_fake_engine(engine_bin, f"""
import queue
import sys
import threading
from pathlib import Path
log = Path({str(log)!r})
log.write_text("")
cmds = queue.Queue()

def reader():
    for line in sys.stdin:
        cmds.put(line)
    cmds.put(None)

threading.Thread(target=reader, daemon=True).start()
sys.stdout.write("INFO batch_slots=2\\nREADY 4096\\n")
sys.stdout.flush()
slot0_running = False
slot1_pending = False

def emit(text):
    sys.stdout.write(text)
    sys.stdout.flush()

def finish_slot1():
    emit("T 2000\\nDONE 1 3 1 0 length\\n")
    emit("BADM 1 1\\n")
    emit("BT 1 2001\\n")
    emit("BDONE 1 2 stop 1.0\\n")

while True:
    line = cmds.get()
    if line is None:
        break
    with log.open("a") as fh:
        fh.write(line)
    if line.startswith("BGEN "):
        slot = line.split()[1]
        if slot == "0":
            emit("T 1000\\nDONE 1 3 1 0 length\\n")
            emit("BADM 0 1\\n")
            slot0_running = True
        else:
            slot1_pending = True
        continue
    if line.strip() == "STOP":
        with log.open("a") as fh:
            fh.write("GLOBAL_STOP\\n")
        if slot1_pending:
            emit("DONE 1 3 1 0 cancel\\n")
            emit("BADM 1 0\\n")
            slot1_pending = False
        continue
    if line.startswith("BSTOP "):
        slot = line.split()[1]
        if slot == "0" and slot0_running:
            emit("BDONE 0 1 cancel 0.0\\n")
            slot0_running = False
            if slot1_pending:
                finish_slot1()
                slot1_pending = False
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=0, ready_timeout=3, slots=2)
        slot1_tokens: list = []
        slot1_err: list = []
        gen0 = None
        worker = None
        try:
            gen0 = engine.generate([1, 2, 3], 4, threading.Event(), slot=0)
            first = next(gen0)
            if first != 1000:
                raise SystemExit(f"slot 0 admission token mismatch: {first}")

            def run_slot1() -> None:
                try:
                    slot1_tokens.extend(list(engine.generate([4, 5, 6], 4, threading.Event(), slot=1)))
                except Exception as e:
                    slot1_err.append(e)

            worker = threading.Thread(target=run_slot1)
            worker.start()
            deadline = time.time() + 3
            while time.time() < deadline:
                if log.exists() and "BGEN 1 " in log.read_text():
                    break
                time.sleep(0.02)
            if "BGEN 1 " not in log.read_text():
                raise SystemExit("slot 1 never entered admission while slot 0 was paused")
            gen0.close()
            worker.join(timeout=5)
            recorded = log.read_text()
            if worker.is_alive():
                raise SystemExit("slot 1 hung after slot 0 closed during deferred admission yields")
            if slot1_err:
                raise SystemExit(f"slot 1 failed after slot 0 admission close: {slot1_err}")
            if slot1_tokens != [2000, 2001]:
                raise SystemExit(f"closing slot 0 during admission yields cancelled slot 1: {slot1_tokens}")
            if "GLOBAL_STOP" in recorded or any(line.strip() == "STOP" for line in recorded.splitlines()):
                raise SystemExit(f"deferred admission close sent unscoped STOP: {recorded}")
            if "BSTOP 0" not in recorded:
                raise SystemExit(f"admitted slot close must BSTOP that slot: {recorded}")
        finally:
            if gen0 is not None:
                try:
                    gen0.close()
                except Exception:
                    pass
            if worker is not None:
                worker.join(timeout=2)
            engine.close()


def test_cancel_does_not_stop_reused_slot(model_dir: Path) -> None:
    tok = Tekken(model_dir / "tekken.json")
    engine = MockEngine(tok)
    svc = Service(model_dir, tok, engine, max_tokens=16, slots=2)
    cancel_a = threading.Event()
    slot = svc.acquire_slot(cancel_a, request_id="req-a")
    acquired_a = slot.acquired_at
    svc.release_slot(slot, False)
    cancel_b = threading.Event()
    slot_b = svc.acquire_slot(cancel_b, request_id="req-b")
    if slot_b is not slot:
        raise SystemExit("reuse fixture expected the same slot")
    if svc.request_cancel("req-a"):
        raise SystemExit("cancel of a finished request succeeded after slot reuse")
    if cancel_b.is_set():
        raise SystemExit("cancel of a finished request stopped the replacement")
    if slot.request_cancel(request_id="req-a", acquired_at=acquired_a):
        raise SystemExit("stale slot cancel matched the replacement request")
    if cancel_b.is_set() or cancel_a.is_set():
        raise SystemExit("stale slot cancel set a finished or replacement event")
    if not svc.request_cancel("req-b"):
        raise SystemExit("cancel must still stop the live replacement request")
    if not cancel_b.is_set():
        raise SystemExit("live replacement cancel event was not set")
    svc.release_slot(slot_b, True)

    cancel_live = threading.Event()
    live = svc.acquire_slot(cancel_live, request_id="req-live")
    stop_race = threading.Event()
    leaked: list[str] = []

    def cancel_finished() -> None:
        while not stop_race.is_set():
            svc.request_cancel("req-race-a")

    racer = threading.Thread(target=cancel_finished)
    racer.start()
    try:
        for i in range(200):
            cancel_a = threading.Event()
            slot_a = svc.acquire_slot(cancel_a, request_id="req-race-a")
            svc.release_slot(slot_a, False)
            cancel_b = threading.Event()
            slot_b = svc.acquire_slot(cancel_b, request_id="req-race-b")
            time.sleep(0.001)
            if cancel_b.is_set():
                leaked.append(f"replacement cancelled on reuse {i}")
                svc.release_slot(slot_b, True)
                break
            svc.release_slot(slot_b, False)
        if leaked:
            raise SystemExit(leaked[0])
        if cancel_live.is_set():
            raise SystemExit("cancel of a finished request stopped a different live slot")
    finally:
        stop_race.set()
        racer.join(timeout=2)
        svc.release_slot(live, False)


def test_admission_cancel_bstops_continued_slot(model_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "admit-cancel.log"
        engine_bin = Path(tmp) / "admit-cancel-engine"
        write_fake_engine(engine_bin, f"""
import queue
import sys
import threading
from pathlib import Path
log = Path({str(log)!r})
log.write_text("")
cmds = queue.Queue()

def reader():
    for line in sys.stdin:
        cmds.put(line)
    cmds.put(None)

threading.Thread(target=reader, daemon=True).start()
sys.stdout.write("INFO batch_slots=2\\nREADY 4096\\n")
sys.stdout.flush()
pending = False
continued = False

def emit(text):
    sys.stdout.write(text)
    sys.stdout.flush()

while True:
    line = cmds.get()
    if line is None:
        break
    with log.open("a") as fh:
        fh.write(line)
    if line.startswith("BGEN "):
        pending = True
        emit("T 1000\\n")
        continue
    if line.strip() == "STOP":
        if pending and not continued:
            emit("DONE 1 3 1 0 cancel\\n")
            emit("BADM 0 1\\n")
            continued = True
            pending = False
        continue
    if line.startswith("BSTOP "):
        emit("BDONE 0 1 cancel 0.0\\n")
        continued = False
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=0, ready_timeout=3, slots=2)
        cancel = threading.Event()
        tokens: list[int] = []
        err: list[BaseException] = []

        def run() -> None:
            try:
                tokens.extend(list(engine.generate([1, 2, 3], 4, cancel, slot=0)))
            except BaseException as e:
                err.append(e)

        worker = threading.Thread(target=run)
        worker.start()
        try:
            deadline = time.time() + 3
            while time.time() < deadline:
                if log.exists() and "BGEN 0 " in log.read_text():
                    break
                time.sleep(0.02)
            if "BGEN 0 " not in log.read_text():
                raise SystemExit("admission cancel fixture never sent BGEN")
            cancel.set()
            worker.join(timeout=5)
            recorded = log.read_text()
            if worker.is_alive():
                raise SystemExit(f"admission cancel hung waiting for BSTOP: {recorded}")
            if err:
                raise SystemExit(f"admission cancel failed: {err}")
            if "STOP" not in recorded:
                raise SystemExit(f"admission cancel must STOP while admitting: {recorded}")
            if "BSTOP 0" not in recorded:
                raise SystemExit(f"continued slot after admission STOP must BSTOP: {recorded}")
        finally:
            cancel.set()
            worker.join(timeout=2)
            engine.close()


def test_admission_err_ends_without_done_and_later_slot_admits(model_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "admit-err.log"
        engine_bin = Path(tmp) / "admit-err-engine"
        write_fake_engine(engine_bin, f"""
import sys
from pathlib import Path
log = Path({str(log)!r})
log.write_text("")
sys.stdout.write("INFO batch_slots=2\\nREADY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    with log.open("a") as fh:
        fh.write(line)
    if line.startswith("BGEN "):
        slot = line.split()[1]
        if slot == "0":
            sys.stdout.write("ERR refused-admit\\n")
            sys.stdout.flush()
            continue
        sys.stdout.write("T 2000\\nDONE 1 3 1 0 length\\n")
        sys.stdout.write(f"BADM {{slot}} 1\\n")
        sys.stdout.write(f"BT {{slot}} 2001\\n")
        sys.stdout.write(f"BDONE {{slot}} 2 stop 1.0\\n")
        sys.stdout.flush()
        continue
    if line.startswith("QUIT"):
        break
""")
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=0, ready_timeout=3, slots=2)
        started = time.time()
        try:
            list(engine.generate([1, 2, 3], 4, threading.Event(), slot=0))
            raise SystemExit("admission ERR must fail closed")
        except EngineError as e:
            if "refused-admit" not in str(e):
                raise SystemExit(f"admission ERR was dropped: {e}")
            if time.time() - started > 1.5:
                raise SystemExit("admission ERR hung waiting for DONE or BADM")
        if engine.proc is None or engine.proc.poll() is not None:
            raise SystemExit("admission ERR must leave the engine running")
        later_err: list = []
        later_tokens: list = []

        def admit_later() -> None:
            try:
                later_tokens.extend(list(engine.generate([4, 5, 6], 4, threading.Event(), slot=1)))
            except Exception as e:
                later_err.append(e)

        worker = threading.Thread(target=admit_later)
        worker.start()
        worker.join(timeout=5)
        try:
            if worker.is_alive():
                raise SystemExit("later slot hung after admission ERR")
            if later_err:
                raise SystemExit(f"later slot failed after admission ERR: {later_err}")
            if later_tokens != [2000, 2001]:
                raise SystemExit(f"later slot did not admit after admission ERR: {later_tokens}")
            recorded = log.read_text()
            if "BGEN 1 " not in recorded:
                raise SystemExit(f"later slot never sent BGEN after admission ERR: {recorded}")
        finally:
            worker.join(timeout=2)
            engine.close()


if __name__ == "__main__":
    main()
