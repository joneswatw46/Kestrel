"""Tekken v15 tokenizer loaded from an official tekken.json.

Control IDs come only from the chat template. Ordinary text, including the
characters `[INST]`, stays in the byte-BPE vocabulary.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

FIRST_ID = 1000

try:
    import regex as re
except ImportError:  # pragma: no cover - product hosts install regex
    import re


class TekkenError(ValueError):
    """tekken.json cannot be used as a v15 tokenizer."""


class Utf8Stream:
    """Join Tekken byte pieces and emit only complete UTF-8 characters."""

    def __init__(self):
        self.buf = bytearray()

    def push(self, data: bytes) -> str:
        if not data:
            return ""
        self.buf.extend(data)
        for i in range(len(self.buf), 0, -1):
            try:
                text = self.buf[:i].decode("utf-8")
            except UnicodeDecodeError:
                continue
            del self.buf[:i]
            return text
        return ""

    def finish(self) -> str:
        text = self.buf.decode("utf-8", errors="replace")
        self.buf.clear()
        return text


class Tekken:
    def __init__(self, path: str | Path, *, require_official_size: bool = False):
        raw = Path(path).read_bytes()
        if require_official_size and len(raw) != 33528416:
            raise TekkenError("unexpected tekken.json size")
        data = json.loads(raw.decode("utf-8"))
        cfg = data.get("config") or {}
        if cfg.get("version") != "v15" or int(cfg.get("default_num_special_tokens", 0)) != FIRST_ID:
            raise TekkenError("unsupported Tekken configuration")
        self.pattern = re.compile(cfg["pattern"])
        self.specials: dict[str, int] = {}
        self.special_text: dict[int, str] = {}
        for item in data.get("special_tokens") or []:
            rank = int(item["rank"])
            name = item["token_str"]
            self.specials[name] = rank
            self.special_text[rank] = name
        self.pieces: list[bytes] = []
        self.ranks: dict[bytes, int] = {}
        for i, entry in enumerate(data.get("vocab") or []):
            piece = base64.b64decode(entry["token_bytes"])
            rank = int(entry["rank"])
            if rank != i:
                raise TekkenError("invalid Tekken rank")
            self.pieces.append(piece)
            self.ranks[piece] = FIRST_ID + rank
        if not self.pieces:
            raise TekkenError("tekken.json has an empty vocabulary")
        self.bos = self.specials.get("<s>", 1)
        self.eos = self.specials.get("</s>", 2)
        self.unk = self.specials.get("<unk>", 0)
        self.think = self.specials.get("[THINK]", 34)
        self.think_end = self.specials.get("[/THINK]", 35)

    def special_id(self, name: str) -> int:
        if name not in self.specials:
            raise TekkenError(f"tekken.json has no special token {name}")
        return self.specials[name]

    def encode_text(self, text: str) -> list[int]:
        """Encode ordinary text. Control-token spellings stay ordinary tokens."""
        if not text:
            return []
        ids: list[int] = []
        pos = 0
        # Match on the Unicode string, then BPE the UTF-8 bytes of each piece.
        for match in self.pattern.finditer(text):
            if match.start() != pos:
                raise TekkenError("invalid UTF-8 or unmatched Tekken input")
            piece = match.group(0).encode("utf-8")
            ids.extend(self._merge(piece))
            pos = match.end()
        if pos != len(text):
            raise TekkenError("invalid UTF-8 or unmatched Tekken input")
        return ids

    def _merge(self, word: bytes) -> list[int]:
        if word in self.ranks:
            return [self.ranks[word]]
        parts = [word[i:i + 1] for i in range(len(word))]
        if any(p not in self.ranks for p in parts):
            raise TekkenError("tekken.json is missing a byte token")
        while len(parts) > 1:
            best = None
            for i in range(len(parts) - 1):
                rank = self.ranks.get(parts[i] + parts[i + 1])
                if rank is not None and (best is None or rank < best[0]):
                    best = (rank, i)
            if best is None:
                break
            i = best[1]
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return [self.ranks[p] for p in parts]

    def token_bytes(self, token: int) -> bytes:
        if token < FIRST_ID:
            return b""
        rank = token - FIRST_ID
        if rank < 0 or rank >= len(self.pieces):
            return b""
        return self.pieces[rank]

    def decode(self, ids: list[int], *, skip_specials: bool = True) -> str:
        out = bytearray()
        for token in ids:
            if token < FIRST_ID:
                if skip_specials:
                    continue
                out.extend(self.special_text.get(token, "").encode("utf-8"))
                continue
            out.extend(self.token_bytes(token))
        return out.decode("utf-8", errors="replace")
