"""Official Muse HuggingFace tokenizer.json for the Kestrel HTTP text server.

Control IDs come only from the chat template. Ordinary text, including a
spelling such as `<|start|>`, stays in the byte-level BPE vocabulary after the
template escapes `<|`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from text.tekken import (
    Utf8Stream,
    _can_word_prefix,
    _is_letter,
    _is_lower_class,
    _is_number,
    _is_space,
    _is_upper_class,
    _take_while,
    _word_alt_lower,
    _word_alt_upper,
)

# Official Muse Glimmer tokenizer.json split (OpenAI o200k / museglimmer).
MUSE_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

BOS = "<|begin_of_text|>"
START = "<|start|>"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
END_TEXT = "<|end_of_text|>"
REQUIRED_SPECIALS = (BOS, START, MESSAGE, EOM, EOT, END_TEXT)


class MuseTokenizerError(ValueError):
    """tokenizer.json cannot be used as the official Muse tokenizer."""


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}


def _take_contraction(text: str, i: int) -> int:
    if i >= len(text) or text[i] != "'":
        return i
    rest = text[i:i + 3].lower()
    for suffix in ("'re", "'ve", "'ll", "'s", "'t", "'m", "'d"):
        if rest.startswith(suffix):
            return i + len(suffix)
    return i


def _match_muse_word(text: str, i: int) -> int:
    prefixes = (True, False) if _can_word_prefix(text, i) else (False,)
    for use_prefix in prefixes:
        start = i + 1 if use_prefix else i
        end = _word_alt_lower(text, start)
        if end > start:
            return _take_contraction(text, end)
    for use_prefix in prefixes:
        start = i + 1 if use_prefix else i
        end = _word_alt_upper(text, start)
        if end > start:
            return _take_contraction(text, end)
    return i


def _match_muse(text: str, i: int) -> int:
    n = len(text)
    if i >= n:
        return i

    word = _match_muse_word(text, i)
    if word > i:
        return word

    if _is_number(text[i]):
        run = _take_while(text, i, _is_number)
        return i + min(3, run - i)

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

    last_nl_end = 0
    j = i
    while j < n and _is_space(text[j]):
        j += 1
        if text[j - 1] in "\r\n":
            last_nl_end = j
    if last_nl_end:
        return last_nl_end

    if _is_space(text[i]):
        run = _take_while(text, i, _is_space)
        if run == n:
            return run
        if run - i >= 2:
            return run - 1
        return run

    return i


class _MusePattern:
    def finditer(self, text: str):
        pos = 0
        n = len(text)
        while pos < n:
            end = _match_muse(text, pos)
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


def _split_regex(pre) -> str:
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        raise MuseTokenizerError("tokenizer.json pre_tokenizer is not a Sequence")
    items = pre.get("pretokenizers")
    if not isinstance(items, list):
        raise MuseTokenizerError("tokenizer.json pre_tokenizer is not a Sequence")
    splits = []
    for item in items:
        if not isinstance(item, dict) or item.get("type") != "Split":
            continue
        pattern = item.get("pattern")
        regex = pattern.get("Regex") if isinstance(pattern, dict) else None
        if not isinstance(regex, str):
            raise MuseTokenizerError("tokenizer.json Split has no Regex")
        splits.append(regex)
    if len(splits) != 1 or splits[0] != MUSE_SPLIT:
        raise MuseTokenizerError("tokenizer.json: the pre-tokenizer is not the museglimmer split")
    return splits[0]


def _merge_pair(item) -> tuple[str, str]:
    if isinstance(item, str):
        left, sep, right = item.partition(" ")
        if not sep or not left or not right or " " in right:
            raise MuseTokenizerError("tokenizer.json merge is not a pair")
        return left, right
    if isinstance(item, list) and len(item) == 2 and all(isinstance(x, str) for x in item):
        return item[0], item[1]
    raise MuseTokenizerError("tokenizer.json merge is not a pair")


class MuseTokenizer:
    family = "muse"

    def __init__(self, path: str | Path, config_path: str | Path | None = None):
        raw = Path(path).read_bytes()
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MuseTokenizerError(f"tokenizer.json: {exc}") from exc
        if not isinstance(data, dict):
            raise MuseTokenizerError("tokenizer.json is not an object")
        model = data.get("model")
        if not isinstance(model, dict) or model.get("type") != "BPE":
            raise MuseTokenizerError("tokenizer.json: only byte-level BPE is converted")
        if model.get("ignore_merges") is not True:
            raise MuseTokenizerError("tokenizer.json: Muse BPE requires ignore_merges")
        _split_regex(data.get("pre_tokenizer"))
        vocab = model.get("vocab")
        if not isinstance(vocab, dict) or not vocab:
            raise MuseTokenizerError("tokenizer.json vocab is missing")

        n_vocab = None
        if config_path is not None:
            try:
                cfg = json.loads(Path(config_path).read_bytes().decode("utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise MuseTokenizerError(f"config.json: {exc}") from exc
            text_cfg = cfg.get("text_config") if isinstance(cfg, dict) else None
            source = text_cfg if isinstance(text_cfg, dict) else cfg
            n_vocab = source.get("vocab_size") if isinstance(source, dict) else None
            if not isinstance(n_vocab, int) or n_vocab <= 0:
                raise MuseTokenizerError("config.json vocab_size is missing")

        self.ids: dict[str, int] = {}
        self.pieces: dict[int, str] = {}
        max_id = -1
        for token, idx in vocab.items():
            if not isinstance(token, str) or not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
                raise MuseTokenizerError("tokenizer.json vocab id is not an integer")
            self.ids[token] = idx
            self.pieces[idx] = token
            if idx > max_id:
                max_id = idx

        self.specials: dict[str, int] = {}
        self.special_text: dict[int, str] = {}
        added = data.get("added_tokens") or []
        if not isinstance(added, list):
            raise MuseTokenizerError("tokenizer.json added_tokens is not an array")
        for item in added:
            if not isinstance(item, dict):
                raise MuseTokenizerError("tokenizer.json added_tokens entry is not an object")
            idx = item.get("id")
            content = item.get("content")
            if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or not isinstance(content, str):
                raise MuseTokenizerError("tokenizer.json added_tokens entry is incomplete")
            special = bool(item.get("special")) or (
                content.startswith("<|") and content.endswith("|>") and len(content) >= 4)
            self.ids[content] = idx
            self.pieces[idx] = content
            if special:
                self.specials[content] = idx
                self.special_text[idx] = content
            if idx > max_id:
                max_id = idx

        if n_vocab is not None and max_id >= n_vocab:
            raise MuseTokenizerError(
                f"tokenizer.json: id {max_id} is beyond the vocabulary of {n_vocab}")
        for name in REQUIRED_SPECIALS:
            if name not in self.specials:
                raise MuseTokenizerError(f"tokenizer.json is missing {name}")

        merges = model.get("merges")
        if not isinstance(merges, list) or not merges:
            raise MuseTokenizerError("tokenizer.json merges are missing")
        self.ranks: dict[tuple[str, str], int] = {}
        for rank, item in enumerate(merges):
            pair = _merge_pair(item)
            self.ranks[pair] = rank

        self.pattern = _MusePattern()
        self.bos = self.specials[BOS]
        self.eot = self.specials[EOT]
        self.eom = self.specials[EOM]
        self.start = self.specials[START]
        self.message = self.specials[MESSAGE]
        self.end_text = self.specials[END_TEXT]
        self.eos = self.eot
        self.stop_ids = {self.eot, self.end_text}
        # Longest-first so prefix-sharing specials keep the old greedy match.
        self._specials_longest = sorted(self.specials, key=len, reverse=True)
        self._special_re = (
            re.compile("|".join(re.escape(name) for name in self._specials_longest))
            if self._specials_longest else None
        )

    def special_id(self, name: str) -> int:
        if name not in self.specials:
            raise MuseTokenizerError(f"tokenizer.json has no special token {name}")
        return self.specials[name]

    def encode_text(self, text: str) -> list[int]:
        """Encode ordinary text. Control-token spellings stay ordinary tokens."""
        if not text:
            return []
        ids: list[int] = []
        pos = 0
        for match in self.pattern.finditer(text):
            if match.start() != pos:
                raise MuseTokenizerError("invalid UTF-8 or unmatched Muse input")
            ids.extend(self._encode_piece(match.group(0)))
            pos = match.end()
        if pos != len(text):
            raise MuseTokenizerError("invalid UTF-8 or unmatched Muse input")
        return ids

    def encode_prompt(self, rendered: str) -> list[int]:
        """Encode a rendered template. Special spellings become control IDs."""
        if not rendered:
            return []
        if self._special_re is None:
            return self.encode_text(rendered)
        ids: list[int] = []
        pos = 0
        for match in self._special_re.finditer(rendered):
            start = match.start()
            if start > pos:
                ids.extend(self.encode_text(rendered[pos:start]))
            ids.append(self.specials[match.group()])
            pos = match.end()
        if pos < len(rendered):
            ids.extend(self.encode_text(rendered[pos:]))
        return ids

    def _encode_piece(self, piece: str) -> list[int]:
        mapped = "".join(BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
        whole = self.ids.get(mapped)
        if whole is not None and mapped not in self.specials:
            return [whole]
        parts = list(mapped)
        if any(p not in self.ids for p in parts):
            raise MuseTokenizerError("tokenizer.json is missing a byte token")
        while len(parts) > 1:
            best = None
            for i in range(len(parts) - 1):
                rank = self.ranks.get((parts[i], parts[i + 1]))
                if rank is not None and (best is None or rank < best[0]):
                    best = (rank, i)
            if best is None:
                break
            i = best[1]
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        ids = []
        for part in parts:
            idx = self.ids.get(part)
            if idx is None:
                raise MuseTokenizerError("BPE produced a token outside the vocabulary")
            ids.append(idx)
        return ids

    def token_bytes(self, token: int) -> bytes:
        if token in self.special_text:
            return b""
        piece = self.pieces.get(token)
        if not piece:
            return b""
        try:
            return bytes(UNICODE_TO_BYTE[ch] for ch in piece)
        except KeyError:
            return b""

    def decode_piece(self, token: int) -> str:
        if token in self.special_text:
            return self.special_text[token]
        return self.token_bytes(token).decode("utf-8", errors="replace")
