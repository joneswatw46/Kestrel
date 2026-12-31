#!/usr/bin/env python3
"""CPU checks that Muse prompt encoding stays identical and stays fast."""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from text.muse_template import encode_chat, render_chat  # noqa: E402
from text.muse_tok import (  # noqa: E402
    BOS, BYTE_TO_UNICODE, END_TEXT, EOM, EOT, MESSAGE, MUSE_SPLIT, START, MuseTokenizer,
)
from text.vision import MUSE_PATCH  # noqa: E402

DATE = "2026-01-02"
PNG = ("data:image/png;base64,"
       "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/"
       "pLvAAAAAElFTkSuQmCC")
PERF_BOUND_S = 0.5
N_RESERVED = 2048


def write_tokenizer(root: Path, *, reserved: int = N_RESERVED) -> None:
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
        "<|im": 266,
        "<|image": 267,
        "<|start": 268,
        "<|start|>x": 269,
        "<|aa|>": 270,
        "<|bb|>": 271,
        "<|你好|>": 272,
    }
    vocab.update(specials)
    added = (
        [{"id": 300 + i, "content": f"<|reserved_{i}|>", "special": True} for i in range(reserved)]
        + [{"id": idx, "content": name, "special": True} for name, idx in specials.items()]
    )
    for i in range(reserved):
        vocab[f"<|reserved_{i}|>"] = 300 + i
    tok = {
        "model": {
            "type": "BPE",
            "ignore_merges": True,
            "vocab": vocab,
            "merges": [["!", "\""], ["#", "$"]],
        },
        "added_tokens": added,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": MUSE_SPLIT}},
                {"type": "ByteLevel"},
            ],
        },
    }
    (root / "tokenizer.json").write_text(json.dumps(tok))
    (root / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 4096}}))


def encode_prompt_slow(tok: MuseTokenizer, rendered: str) -> list[int]:
    """Previous per-position scan. Kept as the identity reference."""
    ids: list[int] = []
    i = 0
    n = len(rendered)
    while i < n:
        hit = None
        for name in tok._specials_longest:
            if rendered.startswith(name, i):
                hit = name
                break
        if hit is not None:
            ids.append(tok.specials[hit])
            i += len(hit)
            continue
        j = i + 1
        while j < n and not any(rendered.startswith(name, j) for name in tok._specials_longest):
            j += 1
        ids.extend(tok.encode_text(rendered[i:j]))
        i = j
    return ids


def assert_same(tok: MuseTokenizer, rendered: str, label: str) -> list[int]:
    got = tok.encode_prompt(rendered)
    want = encode_prompt_slow(tok, rendered)
    if got != want:
        raise SystemExit(f"{label}: token IDs drifted from the slow scan: {got} != {want}")
    return got


def test_edge_cases(tok: MuseTokenizer) -> None:
    cases = {
        "empty": "",
        "plain": "hello world",
        "unicode": "你好 café 🌍",
        "lookalike": "say < |start|> and <|start| and <|start> please",
        "escaped-special": "say <|start|> please",
        "adjacent": "pre" + START + "user" + MESSAGE + "hi" + EOT + "post",
        "only-specials": BOS + START + MESSAGE + EOM + EOT + END_TEXT,
        "prefix-short": "xx<|im yy",
        "prefix-mid": "xx<|image yy",
        "prefix-long": "xx<|image_start|>yy",
        "overlap-long": "use <|start|>x now",
        "overlap-short": "use <|start|> now",
        "same-length": "<|aa|><|bb|>text<|aa|>",
        "unicode-special": "go <|你好|> stop",
        "image-placeholders": "<|image_start|>" + MUSE_PATCH + MUSE_PATCH + "<|image_end|>",
        "reserved": "keep <|reserved_0|> and <|reserved_2047|>",
        "special-at-ends": START + "middle" + EOT,
        "newlines": "line1\n\nline2\r\n\t spaced",
        "partial-then-real": "<|star" + START + "tail",
    }
    for label, rendered in cases.items():
        assert_same(tok, rendered, label)

    ordinary = tok.encode_text("say <|start|> please")
    if tok.start in ordinary:
        raise SystemExit(f"encode_text must keep <|start|> as ordinary tokens: {ordinary}")
    framed = tok.encode_prompt("say <|start|> please")
    if tok.start not in framed:
        raise SystemExit(f"encode_prompt must still treat <|start|> as a control ID: {framed}")


def test_chat_prompts(tok: MuseTokenizer) -> None:
    tools = [{
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Find a record.",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    }]
    prompts = [
        render_chat([{"role": "user", "content": "hello"}], when=DATE),
        render_chat([
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello", "reasoning_content": "plan the reply"},
            {"role": "user", "content": "again with 你好"},
        ], when=DATE, reasoning_effort="high"),
        render_chat([
            {"role": "user", "content": "find cats"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": {"q": "cats"}},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "one cat"},
        ], when=DATE, tools=tools),
        render_chat([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": PNG}},
            {"type": "text", "text": "What color is this?"},
        ]}], when=DATE, allow_images=True),
        render_chat([{"role": "user", "content": "say <|start|> please"}], when=DATE),
    ]
    for index, rendered in enumerate(prompts):
        ids = assert_same(tok, rendered, f"chat-{index}")
        if ids[0] != tok.bos or tok.start not in ids:
            raise SystemExit(f"chat-{index} lost Muse control IDs: {ids[:8]}")
    image_ids = encode_chat(tok, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": PNG}},
        {"type": "text", "text": "What color is this?"},
    ]}], when=DATE, allow_images=True)
    if image_ids.count(tok.special_id(MUSE_PATCH)) != 1:
        raise SystemExit(f"vision chat must keep one {MUSE_PATCH} placeholder: {image_ids}")
    if image_ids != encode_prompt_slow(tok, render_chat([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": PNG}},
        {"type": "text", "text": "What color is this?"},
    ]}], when=DATE, allow_images=True)):
        raise SystemExit("encode_chat vision IDs drifted from the slow scan")


def long_prompt(tok: MuseTokenizer, target_tokens: int = 30000) -> str:
    block = "The archive lists rivers, forests, cities and mountains in order. "
    body = block
    while True:
        rendered = (
            BOS + START + "system" + MESSAGE + body + EOT
            + START + "user" + MESSAGE + body[:4000] + " 你好 " + MUSE_PATCH + EOT
            + START + "assistant"
        )
        if len(tok.encode_prompt(rendered)) >= target_tokens:
            return rendered
        body += block * 32


def test_performance(tok: MuseTokenizer) -> None:
    rendered = long_prompt(tok)
    started = time.perf_counter()
    ids = tok.encode_prompt(rendered)
    elapsed = time.perf_counter() - started
    if elapsed > PERF_BOUND_S:
        raise SystemExit(
            f"Muse encode_prompt took {elapsed:.3f}s for {len(ids)} tokens; bound is {PERF_BOUND_S}s")
    print(f"muse encode_prompt {len(ids)} tokens in {elapsed:.3f}s")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_tokenizer(root)
        tok = MuseTokenizer(root / "tokenizer.json", root / "config.json")
        if len(tok.specials) < 2000:
            raise SystemExit(f"performance fixture needs ~2048 specials, got {len(tok.specials)}")
        test_edge_cases(tok)
        test_chat_prompts(tok)
        test_performance(tok)
    print("muse-tok cpu checks passed")


if __name__ == "__main__":
    main()
