#!/usr/bin/env python3
"""CPU checks for Muse HTTP start/refuse. Nano Tekken stays on the existing path."""
from __future__ import annotations

import contextlib
import io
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
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from muse_assistant_fixture import DFLASH_TARGET_LAYERS, write_assistant_fixture  # noqa: E402
from test_muse_nvfp4 import write_muse_fixture  # noqa: E402
from test_text_service import write_fake_engine, write_official  # noqa: E402
from text import server  # noqa: E402
from text.engine import EngineError, ProcessEngine, load_startup_sampling  # noqa: E402
from text.server import parse_sampling  # noqa: E402
from text.muse_template import (  # noqa: E402
    ReplyAssembler, encode_chat, encode_single_user, render_chat, render_single_user,
)
from text.muse_tok import (  # noqa: E402
    BOS, BYTE_TO_UNICODE, END_TEXT, EOM, EOT, MESSAGE, MUSE_SPLIT, START, MuseTokenizer,
)
from text.plan import ensure_startup_plan  # noqa: E402
from text.spec import SpecError, resolve_spec  # noqa: E402

LAUNCH = Path(sys.argv[1]).resolve()
DATE = "2026-01-02"


def write_http_tokenizer(root: Path, split: str = MUSE_SPLIT, ignore_merges: bool = True) -> None:
    vocab = {BYTE_TO_UNICODE[b]: i for i, b in enumerate(range(256))}
    specials = {
        END_TEXT: 256,
        BOS: 257,
        EOM: 258,
        EOT: 259,
        START: 260,
        MESSAGE: 261,
        "<|patch|>": 262,
        "<|image_start|>": 263,
        "<|image_end|>": 264,
        "<|video|>": 265,
    }
    vocab.update(specials)
    tok = {
        "model": {
            "type": "BPE",
            "ignore_merges": ignore_merges,
            "vocab": vocab,
            "merges": [["!", "\""], ["#", "$"]],
        },
        "added_tokens": (
            [{"id": 300 + i, "content": f"<|reserved_{i}|>", "special": True} for i in range(80)]
            + [{"id": idx, "content": name, "special": True} for name, idx in specials.items()]
        ),
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": split}},
                {"type": "ByteLevel"},
            ],
        },
    }
    (root / "tokenizer.json").write_text(json.dumps(tok))
    cfg = json.loads((root / "config.json").read_text())
    cfg["text_config"]["vocab_size"] = 512
    (root / "config.json").write_text(json.dumps(cfg))
    return 512
    (root / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": BOS,
        "eos_token": END_TEXT,
    }))


def write_muse_http(root: Path) -> None:
    write_muse_fixture(root)
    write_http_tokenizer(root)
    ensure_startup_plan(root, pin_official=False)


def write_muse_http_dflash(root: Path, assistant: Path) -> None:
    write_muse_fixture(root, layers=DFLASH_TARGET_LAYERS)
    vocab = write_http_tokenizer(root)
    write_assistant_fixture(assistant, vocab=vocab, target_layers=DFLASH_TARGET_LAYERS)
    ensure_startup_plan(root, pin_official=False, assistant_dir=assistant)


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
    raise SystemExit(f"Muse text service did not become healthy: {last}")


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


def start_server(model_dir: Path, port: int, script: str, delay: float = 0.0, launcher: bool = False,
                 vision: bool = False, assistant: Path | None = None, spec: int | None = 0,
                 engine_bin: Path | None = None):
    env = os.environ.copy()
    env["KESTREL_TEXT_SERVICE"] = str(ROOT / "text" / "server.py")
    env["KESTREL_MUSE_DATE"] = DATE
    if launcher:
        cmd = [str(LAUNCH), "--model-dir", str(model_dir), "--mock-engine",
               "--host", "127.0.0.1", "--port", str(port), "--script", script]
    elif engine_bin is not None:
        cmd = [sys.executable, "-B", str(ROOT / "text" / "server.py"),
               "--model-dir", str(model_dir), "--engine-bin", str(engine_bin),
               "--host", "127.0.0.1", "--port", str(port)]
    else:
        cmd = [sys.executable, "-B", str(ROOT / "text" / "server.py"),
               "--model-dir", str(model_dir), "--mock-engine", "--host", "127.0.0.1",
               "--port", str(port), "--script", script, "--delay", str(delay)]
    if spec is not None:
        cmd.extend(["--spec", str(spec)])
    if assistant is not None:
        cmd.extend(["--assistant", str(assistant)])
    if vision:
        cmd.append("--vision")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    proc.stdout_lines = []
    proc.stderr_lines = []

    def drain(pipe, bucket):
        if pipe is None:
            return
        for line in pipe:
            bucket.append(line)

    threading.Thread(target=drain, args=(proc.stdout, proc.stdout_lines), daemon=True).start()
    threading.Thread(target=drain, args=(proc.stderr, proc.stderr_lines), daemon=True).start()
    try:
        wait_health(port)
    except BaseException:
        proc.kill()
        proc.wait(timeout=2)
        raise SystemExit(
            f"Muse server failed to start:\n{''.join(proc.stdout_lines)}\n{''.join(proc.stderr_lines)}")
    return proc


def stop_server(proc) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


def test_template_and_tokenizer(model_dir: Path) -> None:
    tok = MuseTokenizer(model_dir / "tokenizer.json", model_dir / "config.json")
    rendered = render_single_user("hello", when=DATE)
    if not rendered.startswith(BOS + START + "system" + MESSAGE):
        raise SystemExit(f"Muse render must start with official BOS/system: {rendered!r}")
    if "[INST]" in rendered or "tekken" in rendered:
        raise SystemExit(f"Muse render must not use Nano Tekken markers: {rendered!r}")
    if not rendered.endswith(START + "assistant"):
        raise SystemExit(f"Muse render must end with the assistant generation prompt: {rendered!r}")
    if "Current date: 2026-01-02." not in rendered or "Reasoning strength: 512." not in rendered:
        raise SystemExit(f"Muse render missed official date/effort: {rendered!r}")
    ids = encode_single_user(tok, "hello", when=DATE)
    if ids[0] != tok.bos or tok.start not in ids or tok.message not in ids or tok.eot not in ids:
        raise SystemExit(f"Muse control IDs must come from the official template: {ids}")
    if ids[-len(tok.encode_text("assistant")) - 1] != tok.start:
        raise SystemExit(f"Muse prompt must end at assistant start: {ids}")
    if ids[-len(tok.encode_text("assistant")):] != tok.encode_text("assistant"):
        raise SystemExit(f"Muse prompt must end with assistant: {ids}")
    tricky = encode_single_user(tok, "say <|start|> please", when=DATE)
    if tricky.count(tok.start) != 3:
        raise SystemExit(f"<|start|> in user text must stay ordinary tokens: {tricky}")
    ordinary = tok.encode_text("say <|start|> please")
    if tok.start in ordinary:
        raise SystemExit(f"ordinary encode treated <|start|> as a control token: {ordinary}")
    if tok.encode_text("hello") != tok.encode_text("hello"):
        raise SystemExit("Muse encode must be deterministic")
    if b"".join(tok.token_bytes(i) for i in tok.encode_text("hello")).decode() != "hello":
        raise SystemExit("Muse byte-level decode must round-trip hello")
    assembler = ReplyAssembler(tok)
    framed = tok.encode_prompt(
        " to=self" + MESSAGE + "secret" + EOM + START + "assistant to=commentary"
        + MESSAGE + "working" + EOM + START + "assistant to=user" + MESSAGE + "hello" + EOT)
    pieces = [assembler.push(token) for token in framed]
    tail = assembler.finish()
    visible = "".join(assembler.parts)
    if tail and assembler.emit_field == "content":
        visible += tail
    if visible != "hello" or "secret" in visible or "working" in visible:
        raise SystemExit(f"non-user Muse recipients leaked into content: {visible!r}")
    if assembler.reasoning_content != "secret" or "working" in assembler.reasoning_content:
        raise SystemExit(f"Muse assembler must keep self reasoning: {assembler.reasoning_content!r}")

    rendered = render_chat([
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "again"},
    ], when=DATE)
    if "Answer briefly." not in rendered:
        raise SystemExit(f"Muse first system message must enter the system block: {rendered!r}")
    if rendered.count(START + "user" + MESSAGE) != 2:
        raise SystemExit(f"Muse multi-turn must keep both user turns: {rendered!r}")
    if START + "assistant to=user" + MESSAGE + "hello" + EOT not in rendered:
        raise SystemExit(f"Muse assistant history must use the user recipient: {rendered!r}")
    if not rendered.endswith(START + "assistant"):
        raise SystemExit(f"Muse multi-turn must end at the assistant generation prompt: {rendered!r}")
    tricky = encode_chat(tok, [
        {"role": "user", "content": "say <|start|> please"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "again"},
    ], when=DATE)
    if tricky.count(tok.start) != 5:
        raise SystemExit(f"<|start|> in user text must stay ordinary tokens: {tricky}")
    try:
        render_chat([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], when=DATE)
        raise SystemExit("Muse chat ending with assistant must fail")
    except ValueError:
        pass
    try:
        render_chat([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok", "recipient": "user<|eot|>"},
            {"role": "user", "content": "again"},
        ], when=DATE)
        raise SystemExit("Muse assistant recipient must not carry control spellings")
    except ValueError:
        pass
    try:
        render_chat([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}]},
            {"role": "user", "content": "again"},
        ], when=DATE)
        raise SystemExit("Muse assistant tool_calls must stay refused")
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
        {"role": "tool", "name": "get_capital", "content": "Rome", "tool_call_id": "call_0"},
    ], when=DATE, tools=tools)
    if "atem:function_calls" not in rendered or "to=get_capital" not in rendered:
        raise SystemExit(f"Muse tool render missed official markers: {rendered!r}")
    if '<tool_output name="get_capital">' not in rendered or "Rome" not in rendered:
        raise SystemExit(f"Muse tool result missed official markers: {rendered!r}")
    assembler = ReplyAssembler(tok, tools=tools)
    framed = tok.encode_prompt(
        " to=get_capital" + MESSAGE
        + '<atem:function_calls>\n<atem:invoke name="get_capital">\n'
        + '<atem:parameter name="country">Italy</atem:parameter>\n'
        + "</atem:invoke>\n</atem:function_calls>" + EOT)
    for token in framed:
        assembler.push(token)
    assembler.finish()
    if (len(assembler.tool_calls) != 1
            or assembler.tool_calls[0]["function"]["name"] != "get_capital"):
        raise SystemExit(f"Muse tool assembler missed the call: {assembler.tool_calls}")
    escaped = render_chat([
        {"role": "user", "content": "Italy?"},
    ], when=DATE, tools=[{"type": "function", "function": {
        "name": "get_capital",
        "description": "use <|start|> carefully",
        "parameters": {"type": "object", "properties": {"q": {"type": "string", "description": "<|eot|>"}}},
    }}])
    schema = escaped.split("// Function schemas", 1)[-1].split("Here are examples", 1)[0]
    if "<|start|>" in schema or "<|eot|>" in schema:
        raise SystemExit(f"Muse tool schema kept control tokens: {schema!r}")
    if "< |start|>" not in schema or "< |eot|>" not in schema:
        raise SystemExit(f"Muse tool schema must escape control spellings: {schema!r}")
    again = ReplyAssembler(tok, tools=tools, messages=[
        {"role": "assistant", "tool_calls": [{"id": "call_0"}]},
    ])
    for token in framed:
        again.push(token)
    again.finish()
    if not again.tool_calls or again.tool_calls[0]["id"] != "call_1":
        raise SystemExit(f"Muse second-round tool id must not reuse call_0: {again.tool_calls}")
    from text.template import next_call_index
    if next_call_index([{"role": "assistant", "tool_calls": [{"id": "call_²"}]}]) != 0:
        raise SystemExit("unicode tool ids must not crash Muse call numbering")
    mixed = render_chat([
        {"role": "system", "content": "REASONING effort: keep this."},
        {"role": "user", "content": "hi"},
    ], when=DATE)
    if mixed.lower().count("reasoning strength:") != 1 or "REASONING strength:" not in mixed:
        raise SystemExit(f"Muse mixed-case reasoning effort must not duplicate strength: {mixed!r}")
    titled = render_chat([
        {"role": "system", "content": "Reasoning effort: keep this."},
        {"role": "user", "content": "hi"},
    ], when=DATE)
    if "Reasoning strength:" not in titled or "reasoning strength:" in titled:
        raise SystemExit(f"Muse official Reasoning effort casing must stay titled: {titled!r}")


def test_http_chat_sse_cancel(model_dir: Path) -> None:
    port = free_port()
    proc = start_server(model_dir, port, "hello")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
            health = json.loads(resp.read().decode())
        if health.get("status") != "ok":
            raise SystemExit(f"Muse health mismatch: {health}")
        if health.get("sampling") != {"temperature": 1.0, "top_p": 0.95, "top_k": 64}:
            raise SystemExit(f"Muse health must expose official startup sampling: {health}")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1) as resp:
            models = json.loads(resp.read().decode())
        if models["data"][0]["id"] != "kestrel-muse":
            raise SystemExit(f"Muse model id must not stay kestrel-nano: {models}")
        status, body = post(port, {
            "model": "kestrel-muse",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"Muse chat completion mismatch: {body}")
        if body["choices"][0]["finish_reason"] != "stop":
            raise SystemExit(f"completed Muse reply must finish with stop: {body}")
        status, multi = post(port, {
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "again"},
            ],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or multi["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"Muse multi-turn chat completion mismatch: {multi}")
        try:
            post(port, {
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hello"},
                ],
                "temperature": 0,
            })
            raise SystemExit("Muse chat ending with assistant must be HTTP 400")
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise SystemExit(f"Muse chat ending with assistant must be HTTP 400: {e.code}")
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
            raise SystemExit(f"Muse SSE missing [DONE]: {raw!r}")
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
            raise SystemExit(f"Muse SSE content mismatch: {raw!r}")
    finally:
        stop_server(proc)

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
        if content != "hello" or "secret" in content:
            raise SystemExit(f"Muse reasoning leaked into the reply: {body}")
        if reasoning != "secret":
            raise SystemExit(f"Muse HTTP must return reasoning_content: {body}")
    finally:
        stop_server(proc)

    port = free_port()
    proc = start_server(model_dir, port, "[THINK]" + ("plan " * 40) + "[/THINK]\nhello")
    try:
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 32,
        })
        message = body["choices"][0]["message"]
        if message.get("content"):
            raise SystemExit(f"Muse thinking must consume max_tokens before content: {body}")
        if not message.get("reasoning_content"):
            raise SystemExit(f"truncated Muse thinking must return reasoning_content: {body}")
        if body["choices"][0]["finish_reason"] != "length":
            raise SystemExit(f"truncated Muse thinking must be length: {body}")
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 512,
        })
        message = body["choices"][0]["message"]
        if message.get("content") != "hello" or "plan" not in (message.get("reasoning_content") or ""):
            raise SystemExit(f"Muse needs enough max_tokens for thinking plus content: {body}")
    finally:
        stop_server(proc)

    port = free_port()
    proc = start_server(model_dir, port, "hello-cancel", delay=0.2)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0,
                "max_tokens": 32,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        cancelled = {"done": False}

        def fire():
            time.sleep(0.15)
            cancel = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/cancel", data=b"{}",
                headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(cancel, timeout=2).read()
            cancelled["done"] = True

        import threading
        threading.Thread(target=fire, daemon=True).start()
        try:
            urllib.request.urlopen(req, timeout=5)
            raise SystemExit("cancelled Muse request must not succeed")
        except urllib.error.HTTPError as e:
            if e.code != 409:
                raise SystemExit(f"cancelled Muse request must be HTTP 409: {e.code}")
        deadline = time.time() + 2
        while time.time() < deadline and not cancelled["done"]:
            time.sleep(0.05)
        _, again = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 32,
        })
        if again["choices"][0]["message"]["content"] != "hello-cancel":
            raise SystemExit(f"Muse request after cancel mismatch: {again}")
    finally:
        stop_server(proc)


def test_muse_omitted_sampling(model_dir: Path) -> None:
    omitted = parse_sampling({}, family="muse")
    if omitted != {"temperature": 1.0, "top_p": 0.95, "top_k": 64}:
        raise SystemExit(f"Muse omitted sampling must use official defaults: {omitted}")
    nano = parse_sampling({})
    if nano != {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}:
        raise SystemExit(f"Nano omitted sampling must keep official defaults: {nano}")
    if load_startup_sampling(model_dir, "muse") != omitted:
        raise SystemExit("Muse startup sampling must use official defaults when generation_config.json is absent")
    greedy = parse_sampling({"temperature": 0}, family="muse")
    if greedy["temperature"] != 0.0 or greedy["top_p"] != 0.95 or greedy["top_k"] != 64:
        raise SystemExit(f"Muse temperature 0 must stay valid and keep omitted defaults: {greedy}")
    override = parse_sampling({
        "temperature": 0.7, "top_p": 0.9, "top_k": 20, "seed": 7,
    }, family="muse")
    if override != {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "seed": 7}:
        raise SystemExit(f"Muse client sampling must override official defaults: {override}")
    port = free_port()
    proc = start_server(model_dir, port, "hello")
    try:
        ready = wait_ready_text(proc, "sampling temperature=1.0 top_p=0.95 top_k=64")
        if "sampling temperature=1.0 top_p=0.95 top_k=64" not in ready:
            raise SystemExit(f"Muse startup banner must log official sampling: {ready!r}")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
            health = json.loads(resp.read().decode())
        if health.get("sampling") != omitted:
            raise SystemExit(f"Muse health must expose official startup sampling: {health}")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=1) as resp:
            v1_health = json.loads(resp.read().decode())
        if v1_health.get("sampling") != omitted:
            raise SystemExit(f"Muse /v1/health must expose official startup sampling: {v1_health}")
        status, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
        })
        if status != 200 or body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"Muse omitted sampling must keep serving: {body}")
        status, greedy_http = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or greedy_http["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"Muse temperature 0 must stay valid: {greedy_http}")
        status, override_http = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 20,
            "max_tokens": 16,
        })
        if status != 200 or override_http["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"Muse client sampling override must be accepted: {override_http}")
        try:
            post(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "top_p": 0,
            })
            raise SystemExit("invalid Muse sampling must fail closed")
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise SystemExit(f"invalid Muse sampling must be HTTP 400: {e.code}")
        try:
            post(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": -1,
            })
            raise SystemExit("invalid Muse temperature must fail closed")
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise SystemExit(f"invalid Muse temperature must be HTTP 400: {e.code}")
    finally:
        stop_server(proc)


def test_muse_generation_config_sampling(model_dir: Path) -> None:
    config_path = model_dir / "generation_config.json"
    try:
        config_path.write_text(json.dumps({
            "bos_token_id": 257,
            "eos_token_id": [256, 258],
            "pad_token_id": 0,
            "transformers_version": "4.51.0",
            "do_sample": True,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
        }))
        loaded = load_startup_sampling(model_dir, "muse")
        if loaded != {"temperature": 1.0, "top_p": 0.95, "top_k": 64}:
            raise SystemExit(f"Muse generation_config.json must keep official sampling and ignore HF fields: {loaded}")

        config_path.write_text(json.dumps({
            "bos_token_id": 257,
            "eos_token_id": 256,
            "pad_token_id": 0,
            "transformers_version": "4.51.0",
            "temperature": 0.6,
            "top_p": 0.8,
            "top_k": 32,
            "min_p": 0.02,
        }))
        loaded = load_startup_sampling(model_dir, "muse")
        if loaded != {"temperature": 0.6, "top_p": 0.8, "top_k": 32, "min_p": 0.02}:
            raise SystemExit(f"Muse generation_config.json must overlay sampling fields: {loaded}")
        omitted = parse_sampling({}, family="muse", defaults=loaded)
        if omitted != loaded:
            raise SystemExit(f"Muse omitted fields must keep generation_config defaults: {omitted}")
        greedy = parse_sampling({"temperature": 0}, family="muse", defaults=loaded)
        if greedy["temperature"] != 0.0 or greedy["top_k"] != 32:
            raise SystemExit(f"Muse client temperature 0 must override generation_config: {greedy}")

        port = free_port()
        proc = start_server(model_dir, port, "hello")
        try:
            ready = wait_ready_text(proc, "sampling temperature=0.6 top_p=0.8 min_p=0.02 top_k=32")
            if "sampling temperature=0.6 top_p=0.8 min_p=0.02 top_k=32" not in ready:
                raise SystemExit(f"Muse startup banner must log generation_config sampling: {ready!r}")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
                health = json.loads(resp.read().decode())
            if health.get("sampling") != loaded:
                raise SystemExit(f"Muse health must expose generation_config sampling: {health}")
            status, body = post(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 16,
            })
            if status != 200 or body["choices"][0]["message"]["content"] != "hello":
                raise SystemExit(f"Muse generation_config omitted sampling must keep serving: {body}")
            status, greedy_http = post(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "temperature": 0,
                "max_tokens": 16,
            })
            if status != 200 or greedy_http["choices"][0]["message"]["content"] != "hello":
                raise SystemExit(f"Muse explicit temperature 0 must stay valid: {greedy_http}")
            try:
                post(port, {
                    "messages": [{"role": "user", "content": "hello"}],
                    "min_p": 2,
                })
                raise SystemExit("invalid Muse min_p must fail closed")
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise SystemExit(f"invalid Muse min_p must be HTTP 400: {e.code}")
        finally:
            stop_server(proc)

        config_path.write_text(json.dumps({
            "do_sample": False,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "bos_token_id": 257,
            "eos_token_id": [256],
            "transformers_version": "4.51.0",
        }))
        greedy_defaults = load_startup_sampling(model_dir, "muse")
        if greedy_defaults != {"temperature": 0.0, "top_p": 0.95, "top_k": 64}:
            raise SystemExit(f"Muse do_sample false must load greedy temperature 0: {greedy_defaults}")
        port = free_port()
        proc = start_server(model_dir, port, "hello")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
                health = json.loads(resp.read().decode())
            if health.get("sampling") != greedy_defaults:
                raise SystemExit(f"Muse health must expose do_sample false greedy defaults: {health}")
            status, body = post(port, {
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 16,
            })
            if status != 200 or body["choices"][0]["message"]["content"] != "hello":
                raise SystemExit(f"Muse do_sample false omitted sampling must keep serving: {body}")
        finally:
            stop_server(proc)
    finally:
        if config_path.exists():
            config_path.unlink()


def test_refuse_and_nano(base: Path, muse_dir: Path) -> None:
    broken = base / "broken-tok"
    write_muse_fixture(broken)
    ensure_startup_plan(broken, pin_official=False)
    refused = subprocess.run(
        [sys.executable, "-B", str(ROOT / "text" / "server.py"),
         "--model-dir", str(broken), "--mock-engine", "--host", "127.0.0.1", "--port", "9"],
        text=True, capture_output=True)
    if refused.returncode == 0 or "BPE" not in (refused.stderr + refused.stdout):
        raise SystemExit(f"Muse HTTP must refuse a broken tokenizer: {refused}")
    launched = subprocess.run(
        [str(LAUNCH), "--model-dir", str(broken), "--mock-engine"],
        text=True, capture_output=True)
    if launched.returncode == 0:
        raise SystemExit(f"launcher must refuse Muse HTTP with a broken tokenizer: {launched}")
    if "tekken.json" in (launched.stderr + launched.stdout):
        raise SystemExit(f"broken Muse tokenizer must not fall back to Tekken: {launched}")

    nano = base / "nano"
    write_official(nano)
    port = free_port()
    env = os.environ.copy()
    proc = subprocess.Popen(
        [sys.executable, "-B", str(ROOT / "text" / "server.py"),
         "--model-dir", str(nano), "--mock-engine", "--host", "127.0.0.1",
         "--port", str(port), "--script", "hello", "--spec", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        wait_health(port)
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"Nano HTTP path changed: {body}")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1) as resp:
            models = json.loads(resp.read().decode())
        if models["data"][0]["id"] != "kestrel-nano":
            raise SystemExit(f"Nano model id changed: {models}")
    finally:
        stop_server(proc)

    missing_engine = subprocess.run(
        [str(LAUNCH), "--model-dir", str(muse_dir)],
        text=True, capture_output=True)
    missing_out = missing_engine.stderr + missing_engine.stdout
    if missing_engine.returncode == 0:
        raise SystemExit(f"fixture Muse HTTP start must not become a live service: {missing_engine}")
    if "tekken.json" in missing_out or "Nano Tekken" in missing_out:
        raise SystemExit(f"Muse HTTP start must not load Nano Tekken: {missing_engine}")
    no_bin = subprocess.run(
        [sys.executable, "-B", str(ROOT / "text" / "server.py"),
         "--model-dir", str(muse_dir), "--host", "127.0.0.1", "--port", "9"],
        text=True, capture_output=True)
    no_bin_out = no_bin.stderr + no_bin.stdout
    if no_bin.returncode == 0:
        raise SystemExit(f"Muse HTTP without mock or engine must refuse: {no_bin}")
    if "tekken.json" in no_bin_out:
        raise SystemExit(f"Muse HTTP without engine must not load Tekken: {no_bin}")


def write_drafter_engine(path: Path, stamp: Path | None = None) -> None:
    stamp_path = str(stamp) if stamp is not None else ""
    path.write_text(f"""#!/usr/bin/env python3
import sys
import time
from pathlib import Path
stamp = Path({stamp_path!r}) if {stamp_path!r} else None
n = 0
if stamp is not None:
    n = int(stamp.read_text()) if stamp.exists() else 0
    stamp.write_text(str(n + 1))
sys.stderr.write("basalt museglimmer: native assistant: DFlash 2, 5 layers, blocks of 16\\n")
sys.stderr.flush()
time.sleep(0.06)
sys.stderr.write("basalt museglimmer: drafter: DFlash 2, 5 layers, blocks of 16, start %d\\n" % n)
sys.stderr.flush()
for i in range(400):
    sys.stderr.write("basalt load: weights %d 400\\n" % i)
sys.stderr.flush()
sys.stdout.write("READY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN ") or line.startswith("GENI "):
        sys.stdout.write("T 1\\nDONE 1 1 0 0 stop\\n")
        sys.stdout.flush()
""")
    path.chmod(0o755)


def wait_ready_text(proc, needle: str, timeout: float = 3.0) -> str:
    deadline = time.time() + timeout
    while time.time() < deadline:
        text = "".join(getattr(proc, "stdout_lines", []))
        if needle in text:
            return text
        time.sleep(0.05)
    return "".join(getattr(proc, "stdout_lines", []))


def test_dual_directory_default_spec(model_dir: Path, assistant: Path) -> None:
    plan = json.loads((model_dir / "execution.kplan").read_text())
    if resolve_spec("muse", model_dir, None, mock_engine=True, plan=plan) != 16:
        raise SystemExit("dual-directory Muse omitted --spec must default to 16")
    port = free_port()
    proc = start_server(model_dir, port, "hello", assistant=assistant, spec=None)
    try:
        ready = wait_ready_text(proc, "spec=16")
        if "spec=16" not in ready or "dflash=assistant" not in ready:
            raise SystemExit(f"dual-directory HTTP default must report spec=16 dflash=assistant: {ready!r}")
        if "drafter-load:" not in ready or "dflash=assistant" not in ready:
            raise SystemExit(f"dual-directory HTTP must surface drafter-load evidence: {ready!r}")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
            health = json.loads(resp.read().decode())
        if health.get("spec") != 16 or health.get("dflash") != "assistant":
            raise SystemExit(f"dual-directory health must report spec 16 and assistant dflash: {health}")
        if not health.get("drafter"):
            raise SystemExit(f"dual-directory health must surface drafter evidence: {health}")
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"dual-directory default spec 16 chat mismatch: {body}")
    finally:
        stop_server(proc)

    port = free_port()
    proc = start_server(model_dir, port, "hello", launcher=True, assistant=assistant, spec=None)
    try:
        ready = wait_ready_text(proc, "spec=16")
        if "spec=16" not in ready:
            raise SystemExit(f"launcher dual-directory HTTP omitted --spec must default to 16: {ready!r}")
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"launcher dual-directory default spec 16 chat mismatch: {body}")
    finally:
        stop_server(proc)


def test_engine_drafter_load_evidence(base: Path, model_dir: Path, assistant: Path) -> None:
    engine_bin = base / "drafter-engine"
    stamp = base / "drafter-engine.stamp"
    write_drafter_engine(engine_bin, stamp)
    engine = ProcessEngine(str(engine_bin), str(model_dir), spec=16, ready_timeout=3,
                           assistant_dir=str(assistant))
    try:
        evidence = engine.drafter_load_evidence()
        joined = "\n".join(evidence)
        if "native assistant: DFlash 2" not in joined or "drafter: DFlash 2" not in joined:
            raise SystemExit(f"ProcessEngine must capture drafter-load stderr: {evidence}")
        if "start 0" not in joined:
            raise SystemExit(f"ProcessEngine must wait for the later drafter line: {evidence}")
        if engine.drafter_load != evidence:
            raise SystemExit(f"ProcessEngine must keep drafter-load evidence after READY: {engine.drafter_load}")
        if engine.proc is None:
            raise SystemExit("drafter engine must stay alive after READY")
        engine.proc.kill()
        engine.proc.wait(timeout=2)
        list(engine.generate([1], 1, threading.Event()))
        restarted = "\n".join(engine.drafter_load)
        if "start 1" not in restarted:
            raise SystemExit(f"ProcessEngine restart must recapture drafter-load evidence: {engine.drafter_load}")
        from text.server import Service
        svc = Service(model_dir, tokenizer=None, engine=engine, max_tokens=8, spec=16,
                      dflash="assistant", drafter=["drafter: stale"])
        live = svc.drafter_lines()
        if live == ["drafter: stale"] or "start 1" not in "\n".join(live):
            raise SystemExit(f"health must read live engine drafter evidence after restart: {live}")
        from text.server import startup_drafter_lines
        lines = startup_drafter_lines(engine, "assistant", mock_engine=False)
        joined_http = "\n".join(f"drafter-load: {line}" for line in lines)
        if "drafter-load:" not in joined_http or "drafter: DFlash 2" not in joined_http:
            raise SystemExit(
                f"HTTP startup must surface engine drafter-load lines after load progress: {lines}")
        mock_lines = startup_drafter_lines(engine, "assistant", mock_engine=True)
        if not mock_lines or "dflash=assistant" not in mock_lines[0]:
            raise SystemExit(f"mock HTTP must keep synthetic drafter-load evidence: {mock_lines}")
    finally:
        engine.close()


def write_ready_engine(path: Path) -> None:
    path.write_text("""#!/usr/bin/env python3
import sys
sys.stdout.write("READY 4096\\n")
sys.stdout.flush()
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN ") or line.startswith("GENI "):
        sys.stdout.write("T 1\\nDONE 1 1 0 0 stop\\n")
        sys.stdout.flush()
""")
    path.chmod(0o755)


def test_http_refuses_spec16_without_drafter_evidence(base: Path, model_dir: Path, assistant: Path) -> None:
    from text.engine import EngineError
    from text.server import startup_drafter_lines

    engine_bin = base / "ready-no-drafter"
    write_ready_engine(engine_bin)
    engine = None
    try:
        engine = ProcessEngine(str(engine_bin), str(model_dir), spec=16, ready_timeout=3,
                               assistant_dir=str(assistant))
        raise SystemExit("ProcessEngine must refuse READY without drafter-load evidence")
    except EngineError as e:
        if "drafter-load evidence" not in str(e):
            raise SystemExit(f"missing drafter-load evidence must fail closed: {e}")
    finally:
        if engine is not None:
            engine.close()

    class EmptyEngine:
        drafter_load: list[str] = []

    try:
        startup_drafter_lines(EmptyEngine(), "assistant", mock_engine=False)
        raise SystemExit("HTTP startup must refuse spec 16 without drafter-load evidence")
    except EngineError as e:
        if "drafter-load evidence" not in str(e):
            raise SystemExit(f"HTTP startup missing evidence must fail closed: {e}")
    ready = "kestrel text service on http://127.0.0.1:9 spec=16 dflash=assistant temperature=0"
    try:
        lines = startup_drafter_lines(EmptyEngine(), "assistant", mock_engine=False)
    except EngineError:
        lines = None
    if lines is not None:
        printed = ready + "\n" + "\n".join(f"drafter-load: {line}" for line in lines)
        if "spec=16" in printed and "dflash=assistant" in printed and "drafter-load:" not in printed:
            raise SystemExit(f"HTTP must not report spec=16 dflash=assistant without drafter-load: {printed!r}")
        raise SystemExit("HTTP startup must not accept empty drafter-load evidence")


def test_spec_stays_off(model_dir: Path) -> None:
    if resolve_spec("muse", model_dir, None) != 0 or resolve_spec("muse", model_dir, 0) != 0:
        raise SystemExit("Muse must stay --spec 0 without a verified assistant")
    try:
        resolve_spec("muse", model_dir, 2)
        raise SystemExit("Muse --spec 2 must be refused without a verified assistant")
    except SpecError:
        pass
    stray = model_dir / "dflash.stub"
    stray.write_text("not a drafter")
    try:
        resolve_spec("muse", model_dir, 2)
        raise SystemExit("a stray dflash name must not enable Muse --spec")
    except SpecError:
        pass
    finally:
        stray.unlink()
    refused = subprocess.run(
        [sys.executable, "-B", str(ROOT / "text" / "server.py"),
         "--model-dir", str(model_dir), "--mock-engine", "--host", "127.0.0.1",
         "--port", "9", "--spec", "2"],
        text=True, capture_output=True)
    if refused.returncode == 0 or "assistant" not in (refused.stderr + refused.stdout):
        raise SystemExit(f"Muse HTTP must refuse --spec 2 without a verified assistant: {refused}")
    launched = subprocess.run(
        [str(LAUNCH), "--model-dir", str(model_dir), "--mock-engine", "--spec", "2"],
        text=True, capture_output=True)
    if launched.returncode == 0 or "assistant" not in (launched.stderr + launched.stdout):
        raise SystemExit(f"Muse launcher must refuse --spec 2 without a verified assistant: {launched}")


def test_kv_startup(base: Path, muse: Path) -> None:
    nano = base / "nano-kv"
    write_official(nano)
    capture = base / "capture.py"
    capture.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    env = dict(os.environ, KESTREL_TEXT_SERVICE=str(capture))
    fake = base / "kv-engine"
    log = base / "kv-argv"
    info = base / "kv-info"
    warning = "--kv-resident host requested, but host NUMA VMM is unavailable; using VRAM KV cells"
    write_fake_engine(fake, f"""
import json, os, sys
from pathlib import Path
with open({str(log)!r}, "a") as out:
    print(json.dumps([os.getpid(), sys.argv[1:]]), file=out)
if "host" in sys.argv:
    print({warning!r}, file=sys.stderr, flush=True)
print("INFO model=test " + Path({str(info)!r}).read_text() + " batch_slots=1")
print("READY 1", flush=True)
sys.stdin.readline()
""")
    for model, options, reported in (
        (nano, [], ""),
        (nano, ["--kv", "fp8"], "kv=fp8"),
        (nano, ["--kv-resident", "host"], ""),
        (nano, ["--kv", "fp8", "--kv-resident", "0"], "kv=fp8"),
        (muse, ["--kv", "fp16"], "kv=fp16"),
        (muse, ["--kv", "fp8"], "kv=fp8"),
        (muse, ["--kv", "nvfp4", "--kv-resident", "auto"], "kv=nvfp4"),
        (muse, ["--kv", "int8", "--kv-resident", "host"], "kv=int8"),
    ):
        cmd = [LAUNCH, "--model-dir", model, "--mock-engine", *options]
        subprocess.run([*cmd, "--check"], check=True, capture_output=True)
        result = subprocess.run(cmd, env=env, text=True, capture_output=True, check=True)
        argv = json.loads(result.stdout)
        assert [v for i, a in enumerate(argv) if a.startswith("--kv") for v in argv[i:i+2]] == options
        # Keep launcher argv, substituting the CPU process fixture for MockEngine.
        argv.remove("--mock-engine")
        info.write_text(reported)
        err = io.StringIO()
        with (patch.dict(os.environ), patch.object(server, "ensure_startup_plan", return_value=model),
              patch.object(server, "TextServer"), contextlib.redirect_stderr(err)):
            assert server.main([*argv, "--engine-bin", str(fake)]) == 0, err.getvalue()
        _, actual = json.loads(log.read_text().splitlines()[-1])
        assert actual == ["--model", str(model), "--serve", "--spec", "0",
                          "--max-context", "8192", *options], actual
        if "--kv" in options:
            assert "INFO " + reported in err.getvalue()
        if "host" in options:
            assert warning in err.getvalue() and "kv-resident requested=host" in err.getvalue()

    for model, flag, value in (
        (nano, "--kv", "int8"), (nano, "--kv", "fp16"), (nano, "--kv-resident", "auto"),
        (nano, "--kv", ""), (muse, "--kv-resident", ""), (muse, "--kv-resident", "1"),
        (muse, "--kv", "bf16"), (muse, "--kv-resident", "gpu"),
    ):
        args = ["--model-dir", model, "--mock-engine", flag, value]
        for prefix in ([LAUNCH, "--check"], [sys.executable, "-B", ROOT / "text/server.py"]):
            bad = subprocess.run([*prefix, *args], text=True, capture_output=True, timeout=5)
            assert bad.returncode and flag in bad.stderr, bad
        try:
            ProcessEngine(str(fake), str(model), family="muse" if model == muse else "nano",
                          **{flag[2:].replace("-", "_"): value})
        except EngineError as exc:
            assert flag in str(exc)
        else:
            raise AssertionError((flag, value))

    info.write_text("kv=int8")
    engine = ProcessEngine(str(fake), str(muse), family="muse", kv="int8", kv_resident="auto",
                           ready_timeout=3)
    try:
        engine._restart_engine()
        previous, current = map(json.loads, log.read_text().splitlines()[-2:])
        assert previous[0] != current[0] and previous[1] == current[1]
        assert current[1][-4:] == ["--kv", "int8", "--kv-resident", "auto"]
        for report in ("", "kv=fp16"):
            info.write_text(report)
            try:
                engine._restart_engine()
            except EngineError as exc:
                assert "--kv int8" in str(exc) and (report or "kv=missing") in str(exc)
            else:
                raise AssertionError("accepted missing or mismatched INFO kv")
            assert engine.proc is None
            pid, _ = json.loads(log.read_text().splitlines()[-1])
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            raise AssertionError("failed startup left a child running")
    finally:
        engine.close()


def test_launcher_starts_mock(model_dir: Path) -> None:
    port = free_port()
    proc = start_server(model_dir, port, "hello", launcher=True)
    try:
        _, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
        })
        if body["choices"][0]["message"]["content"] != "hello":
            raise SystemExit(f"launcher Muse HTTP mismatch: {body}")
    finally:
        stop_server(proc)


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
            "max_tokens": 512,
        })
        calls = body["choices"][0]["message"].get("tool_calls") or []
        if (status != 200 or body["choices"][0]["finish_reason"] != "tool_calls"
                or not calls or calls[0]["function"]["name"] != "get_capital"):
            raise SystemExit(f"Muse tool call mismatch: {body}")
        try:
            post(port, {
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "a"}]},
                    {"role": "user", "content": "again"},
                ],
                "temperature": 0,
            })
            raise SystemExit("Muse tool_calls without tools must stay HTTP 400")
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise SystemExit(f"Muse tool_calls without tools must be HTTP 400: {e.code}")
        try:
            post(port, {
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,aaaa"}},
                ]}],
                "temperature": 0,
            })
            raise SystemExit("Muse image parts must stay HTTP 400 while vision is off")
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise SystemExit(f"Muse image parts must be HTTP 400: {e.code}")
        status, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or "choices" not in body:
            raise SystemExit(f"Muse text path broke after image refusal: {body}")
    finally:
        stop_server(proc)


def test_muse_pad_lookup() -> None:
    startup = (ROOT / "third_party/basalt/src/program/cli/startup.cpp").read_text()
    if "muse_special_id_text" not in startup:
        raise SystemExit("Muse startup must scan tokenizer.json text for specials past the JSON array keep")
    if "kJsonArrayKeep" in startup:
        raise SystemExit("Muse startup must not depend on the truncated JSON array view")


def test_vision(model_dir: Path) -> None:
    from text.muse_tok import MuseTokenizer
    from text.vision import expand_image_pads
    tok = MuseTokenizer(model_dir / "tokenizer.json", model_dir / "config.json")
    ids = encode_chat(tok, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": PNG}},
        {"type": "text", "text": "What color?"},
    ]}], allow_images=True)
    pad = tok.special_id("<|patch|>")
    if ids.count(pad) != 1:
        raise SystemExit(f"Muse vision template must place one <|patch|> placeholder: {ids}")
    expanded = expand_image_pads(ids, pad, [4], tok.special_id("<|image_start|>"),
                                 tok.special_id("<|image_end|>"))
    if expanded.count(pad) != 4:
        raise SystemExit(f"Muse vision must expand one <|patch|> to encoder rows: {expanded}")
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
        if status != 200 or "choices" not in body:
            raise SystemExit(f"Muse vision HTTP must accept image parts: {body}")
        status, body = post(port, {
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
            "max_tokens": 16,
        })
        if status != 200 or "choices" not in body:
            raise SystemExit(f"Muse text path broke after vision: {body}")
    finally:
        stop_server(proc)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        muse = base / "muse"
        write_muse_http(muse)
        dual = base / "muse-dflash"
        assistant = base / "assistant"
        write_muse_http_dflash(dual, assistant)
        test_muse_pad_lookup()
        test_template_and_tokenizer(muse)
        test_http_chat_sse_cancel(muse)
        test_muse_omitted_sampling(muse)
        test_muse_generation_config_sampling(muse)
        test_refuse_and_nano(base, muse)
        test_spec_stays_off(muse)
        test_dual_directory_default_spec(dual, assistant)
        test_engine_drafter_load_evidence(base, dual, assistant)
        test_http_refuses_spec16_without_drafter_evidence(base, dual, assistant)
        test_kv_startup(base, muse)
        test_launcher_starts_mock(muse)
        test_tools(muse)
        test_vision(muse)
        checked = subprocess.run(
            [str(LAUNCH), "--model-dir", str(muse), "--mock-engine", "--check"],
            text=True, capture_output=True)
        if checked.returncode != 0 or "Muse text service ready" not in checked.stdout:
            raise SystemExit(f"Muse --check must report the Muse HTTP service: {checked}")
        if "accepted official directory;" in checked.stdout:
            raise SystemExit(f"Muse --check must not use the Nano ready line: {checked}")
    print("muse-http cpu checks passed")


if __name__ == "__main__":
    main()
