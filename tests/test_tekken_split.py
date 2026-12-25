#!/usr/bin/env python3
"""CPU checks for Tekken v15 split on default Python without the regex module."""
from __future__ import annotations

import base64
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from text.tekken import OFFICIAL_TEKKEN_PATTERN, Tekken, compile_tekken_pattern  # noqa: E402


SAMPLES = [
    "Hello",
    " Hello",
    "  Hello",
    "Hello  world",
    "HELLO",
    "HelloWORLD",
    "1234567",
    "a1234567b",
    "你好",
    "a\r\nb\n\n",
    "\n \n",
    "\n\t\n",
    " \n \n",
    "café",
    "cafe\u0301",
    "H\u0301MC",
    "?好H",
    "we're",
    "[INST]",
    "a\t \u00a0b",
    "a\x1cb",
    "a\x1c\x1db",
    "\x1c ",
    "!\x1c",
    "\x1c!",
]


def pieces(pattern, text: str) -> list[str]:
    out = []
    pos = 0
    for match in pattern.finditer(text):
        assert match.start() == pos, (repr(text), pos, match.start())
        out.append(match.group(0))
        pos = match.end()
    assert pos == len(text), (repr(text), pos, len(text))
    return out


def write_tekken(path: Path, pattern: str) -> None:
    vocab = []
    for i in range(256):
        vocab.append({
            "rank": i,
            "token_bytes": base64.b64encode(bytes([i])).decode(),
            "token_str": chr(i) if 32 <= i < 127 else f"<{i}>",
        })
    names = {0: "<unk>", 1: "<s>", 2: "</s>", 34: "[THINK]", 35: "[/THINK]"}
    specials = [{"rank": i, "token_str": names.get(i, f"<SPECIAL_{i}>"), "is_control": True} for i in range(1000)]
    path.write_text(json.dumps({
        "config": {
            "pattern": pattern,
            "num_vocab_tokens": 1256,
            "default_vocab_size": 1256,
            "default_num_special_tokens": 1000,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": specials,
    }))


def main() -> None:
    compiled = compile_tekken_pattern(OFFICIAL_TEKKEN_PATTERN)
    for text in SAMPLES:
        got = pieces(compiled, text)
        assert "".join(got) == text, (repr(text), got)
    assert pieces(compiled, "a\x1c\x1db") == ["a", "\x1c\x1d", "b"]
    assert pieces(compiled, "\x1c ") == ["\x1c", " "]
    assert pieces(compiled, "!\x1c") == ["!\x1c"]
    assert pieces(compiled, "\x1c!") == ["\x1c!"]

    fixture = compile_tekken_pattern(r"(?s).+")
    assert pieces(fixture, "abc") == ["abc"]

    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "tekken.json"
        write_tekken(path, OFFICIAL_TEKKEN_PATTERN)
        tok = Tekken(path)
        ids = tok.encode_text("Hello  world\n")
        assert ids, "official Tekken split must encode on default Python"
        write_tekken(path, r"(?s).+")
        tok = Tekken(path)
        assert tok.encode_text("abc")

    print("PASS tekken-split samples=%d" % len(SAMPLES), flush=True)


if __name__ == "__main__":
    main()
