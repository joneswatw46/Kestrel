"""Mistral 5 / Tekken v15 chat template for default single-user text.

The rendered prompt is:

    <s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST]

Control IDs come only from those template markers. User text is encoded as
ordinary tokens, so a message that contains `[INST]` does not open a turn.
"""
from __future__ import annotations

from text.tekken import Tekken, Utf8Stream

SETTINGS = '{"reasoning_effort": "high"}'
BOS, INST, INST_END = "<s>", "[INST]", "[/INST]"
MODEL_SETTINGS, MODEL_SETTINGS_END = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
THINK, THINK_END = "[THINK]", "[/THINK]"


def render_single_user(content: str) -> str:
    return f"{BOS}{MODEL_SETTINGS}{SETTINGS}{MODEL_SETTINGS_END}{INST}{content}{INST_END}"


def encode_single_user(tokenizer: Tekken, content: str) -> list[int]:
    ids = [tokenizer.special_id(BOS), tokenizer.special_id(MODEL_SETTINGS)]
    ids.extend(tokenizer.encode_text(SETTINGS))
    ids.append(tokenizer.special_id(MODEL_SETTINGS_END))
    ids.append(tokenizer.special_id(INST))
    ids.extend(tokenizer.encode_text(content))
    ids.append(tokenizer.special_id(INST_END))
    return ids


def user_text(messages: list[dict]) -> str:
    if len(messages) != 1 or messages[0].get("role") != "user":
        raise ValueError("Phase 4 accepts one user text message")
    content = messages[0].get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                raise ValueError("Phase 4 accepts text content only")
            parts.append(part["text"])
        return "".join(parts)
    raise ValueError("user content must be text")


def visible_reply(text: str) -> str:
    """Drop a leading thinking block so `message.content` is the answer text."""
    if THINK in text and THINK_END in text:
        after = text.split(THINK_END, 1)[1]
        return after.lstrip("\n")
    if text.startswith(THINK):
        return ""
    return text


class ReplyAssembler:
    """Turn generated IDs into visible answer text.

    Official Tekken replies open thinking with ID 34 and close it with ID 35.
    Those markers are control tokens, so they must be read by ID rather than
    recovered from a decode that drops specials.
    """

    def __init__(self, tokenizer: Tekken):
        self.tok = tokenizer
        self.thinking = False
        self.seen_think = False
        self.skip_answer_prefix = False
        self.answer = Utf8Stream()
        self.parts: list[str] = []

    def push(self, token: int) -> str:
        if token == self.tok.eos:
            return ""
        if token == self.tok.think:
            self.thinking = True
            self.seen_think = True
            return ""
        if token == self.tok.think_end:
            self.thinking = False
            self.skip_answer_prefix = True
            return ""
        if token < 1000:
            return ""
        if self.thinking:
            return ""
        return self._emit(self.answer.push(self.tok.token_bytes(token)))

    def _emit(self, piece: str) -> str:
        if not piece:
            return ""
        if self.skip_answer_prefix:
            piece = piece.lstrip("\n")
            if not piece:
                return ""
            self.skip_answer_prefix = False
        self.parts.append(piece)
        return piece

    def finish(self) -> str:
        if self.thinking:
            self.answer.finish()
            return ""
        return self._emit(self.answer.finish())
