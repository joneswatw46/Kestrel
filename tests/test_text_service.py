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

from text.plan import write_fixture_plan  # noqa: E402
from text.tekken import Tekken  # noqa: E402
from text.template import encode_single_user, render_single_user  # noqa: E402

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


def start_server(model_dir: Path, port: int, script: str, delay: float = 0.0):
    env = os.environ.copy()
    env["KESTREL_TEXT_SERVICE"] = str(ROOT / "text" / "server.py")
    proc = subprocess.Popen(
        [sys.executable, "-B", str(ROOT / "text" / "server.py"),
         "--model-dir", str(model_dir), "--mock-engine", "--host", "127.0.0.1",
         "--port", str(port), "--script", script, "--delay", str(delay), "--spec", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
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
        test_cancel_then_next(model_dir)
        test_max_context_limit(model_dir)
        test_launcher_starts_mock(model_dir)
    print("PASS text service")


if __name__ == "__main__":
    main()
