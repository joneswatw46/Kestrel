"""Tekken v15 tokenizer loaded from an official tekken.json.

Control IDs come only from the chat template. Ordinary text, including the
characters `[INST]`, stays in the byte-BPE vocabulary.
"""
from __future__ import annotations

import base64
import json
import unicodedata
from pathlib import Path

FIRST_ID = 1000

# Official Nano tekken.json pattern (Tekken v15 / mistral5). Product hosts
# such as Mac and RTX5000 default to Python 3.14, whose stdlib `re` cannot
# compile `\p{...}`. The scanner below implements this pattern without the
# third-party `regex` module.
OFFICIAL_TEKKEN_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
    r"|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

try:
    import regex as _regex
except ImportError:  # pragma: no cover - default product Python has no regex
    _regex = None

import re as _stdlib_re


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


def _category(ch: str) -> str:
    return unicodedata.category(ch)


def _is_letter(ch: str) -> bool:
    return _category(ch).startswith("L")


def _is_number(ch: str) -> bool:
    return _category(ch).startswith("N")


def _is_mark(ch: str) -> bool:
    return _category(ch).startswith("M")


def _is_upper_class(ch: str) -> bool:
    return _category(ch) in {"Lu", "Lt", "Lm", "Lo"} or _is_mark(ch)


def _is_lower_class(ch: str) -> bool:
    return _category(ch) in {"Ll", "Lm", "Lo"} or _is_mark(ch)


def _is_space(ch: str) -> bool:
    # Match the `regex` module's Unicode `\s`. Python `str.isspace()` also
    # treats U+001C..U+001F as whitespace, which the official pattern does not.
    return ch.isspace() and ch not in "\x1c\x1d\x1e\x1f"


def _can_word_prefix(text: str, i: int) -> bool:
    if i >= len(text):
        return False
    ch = text[i]
    return ch not in "\r\n" and not _is_letter(ch) and not _is_number(ch)


def _take_while(text: str, i: int, pred) -> int:
    n = len(text)
    while i < n and pred(text[i]):
        i += 1
    return i


def _word_alt_lower(text: str, start: int) -> int:
    """Greedy upper* then lower+, with backtracking because Lm/Lo/M sit in both classes."""
    n = len(text)
    upper_end = _take_while(text, start, _is_upper_class)
    for pos in range(upper_end, start - 1, -1):
        if pos < n and _is_lower_class(text[pos]):
            return _take_while(text, pos, _is_lower_class)
    return start


def _word_alt_upper(text: str, start: int) -> int:
    """Greedy upper+ then lower*. lower* needs no backtracking after a maximal upper run."""
    upper_end = _take_while(text, start, _is_upper_class)
    if upper_end == start:
        return start
    return _take_while(text, upper_end, _is_lower_class)


def _match_word(text: str, i: int) -> int:
    prefixes = (True, False) if _can_word_prefix(text, i) else (False,)
    for use_prefix in prefixes:
        start = i + 1 if use_prefix else i
        end = _word_alt_lower(text, start)
        if end > start:
            return end
    for use_prefix in prefixes:
        start = i + 1 if use_prefix else i
        end = _word_alt_upper(text, start)
        if end > start:
            return end
    return i


def _match_official(text: str, i: int) -> int:
    """Return the end of the official Tekken piece starting at i, or i if none."""
    n = len(text)
    if i >= n:
        return i

    word = _match_word(text, i)
    if word > i:
        return word

    # \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): right-aligned groups of three.
    if _is_number(text[i]):
        run = _take_while(text, i, _is_number)
        length = run - i
        rem = length % 3
        take = rem if rem else min(3, length)
        return i + take

    # \p{N}{1,2}
    if _is_number(text[i]):
        take = 1
        if i + 1 < n and _is_number(text[i + 1]):
            take = 2
        return i + take

    #  ?[^\s\p{L}\p{N}]+[\r\n/]*
    j = i
    if text[j] == " ":
        j += 1
    k = j
    while k < n and not _is_space(text[k]) and not _is_letter(text[k]) and not _is_number(text[k]):
        k += 1
    if k > j:
        while k < n and text[k] in "\r\n/":
            k += 1
        return k

    # \s*[\r\n]+: optional whitespace, then the match must end on a newline run.
    # `\s` includes newlines, so a later newline in the same whitespace span stays
    # in this piece (`\n \n` is one match).
    last_nl_end = 0
    j = i
    while j < n and _is_space(text[j]):
        j += 1
        if text[j - 1] in "\r\n":
            last_nl_end = j
    if last_nl_end:
        return last_nl_end

    # \s+(?!\S): keep the last space of a run for the following word.
    if _is_space(text[i]):
        run = _take_while(text, i, _is_space)
        if run == n:
            return run
        if run - i >= 2:
            return run - 1

    # \s+
    if _is_space(text[i]):
        return _take_while(text, i, _is_space)

    return i


class _OfficialPattern:
    def finditer(self, text: str):
        pos = 0
        n = len(text)
        while pos < n:
            end = _match_official(text, pos)
            if end <= pos:
                return
            yield _Match(text, pos, end)
            pos = end


class _Match:
    def __init__(self, text: str, start: int, end: int):
        self._text = text
        self._start = start
        self._end = end

    def start(self) -> int:
        return self._start

    def end(self) -> int:
        return self._end

    def group(self, _idx: int = 0) -> str:
        return self._text[self._start:self._end]


def compile_tekken_pattern(pattern: str):
    """Compile a Tekken split pattern without requiring the regex module."""
    if pattern == OFFICIAL_TEKKEN_PATTERN:
        return _OfficialPattern()
    if _regex is not None:
        return _regex.compile(pattern)
    try:
        return _stdlib_re.compile(pattern)
    except _stdlib_re.error as exc:
        raise TekkenError(
            "Tekken pattern needs Unicode properties that this Python cannot "
            "compile; install the regex module or use the official Tekken v15 "
            f"pattern ({exc})"
        ) from exc


class Tekken:
    def __init__(self, path: str | Path, *, require_official_size: bool = False):
        raw = Path(path).read_bytes()
        if require_official_size and len(raw) != 33528416:
            raise TekkenError("unexpected tekken.json size")
        data = json.loads(raw.decode("utf-8"))
        cfg = data.get("config") or {}
        if cfg.get("version") != "v15" or int(cfg.get("default_num_special_tokens", 0)) != FIRST_ID:
            raise TekkenError("unsupported Tekken configuration")
        self.pattern = compile_tekken_pattern(cfg["pattern"])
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
        self.tool_calls = self.specials.get("[TOOL_CALLS]")
        self.tool_args = self.specials.get("[ARGS]")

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
