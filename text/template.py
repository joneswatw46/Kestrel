"""Mistral 5 / Tekken v15 chat template for text conversations.

A single user turn renders as:

    <s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST]

Multi-turn follows the v15 instruct dialect: optional `[SYSTEM_PROMPT]`, then
settings, then `[INST]user[/INST]answer</s>` before the next user turn.
Control IDs come only from those template markers. Message text is encoded as
ordinary tokens, so a spelling such as `[INST]` does not open a turn.
"""
from __future__ import annotations

from text.tekken import Tekken, Utf8Stream

SETTINGS = '{"reasoning_effort": "high"}'
BOS, EOS, INST, INST_END = "<s>", "</s>", "[INST]", "[/INST]"
MODEL_SETTINGS, MODEL_SETTINGS_END = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
SYSTEM, SYSTEM_END = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
THINK, THINK_END = "[THINK]", "[/THINK]"
TURN_JOIN = "\n\n"


def text_content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                raise ValueError("text content only")
            parts.append(part["text"])
        return "".join(parts)
    raise ValueError("message content must be text")


def _require_chat(messages: list[dict]) -> None:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        if message.get("tool_calls"):
            raise ValueError("tools stay out of V1 Phase 4")
    if not any(m.get("role") == "user" for m in messages):
        raise ValueError("chat must include a user message")
    if messages[-1].get("role") != "user":
        raise ValueError("chat must end with a user message")


def render_single_user(content: str) -> str:
    return render_chat([{"role": "user", "content": content}])


def encode_single_user(tokenizer: Tekken, content: str) -> list[int]:
    return encode_chat(tokenizer, [{"role": "user", "content": content}])


def user_text(messages: list[dict]) -> str:
    _require_chat(messages)
    if len(messages) != 1:
        raise ValueError("user_text expects one user text message")
    return text_content(messages[0].get("content"))


def render_chat(messages: list[dict]) -> str:
    return "".join(text for text, _special in _chat_spans(messages))


def encode_chat(tokenizer: Tekken, messages: list[dict]) -> list[int]:
    ids: list[int] = []
    for text, special in _chat_spans(messages):
        if special:
            ids.append(tokenizer.special_id(text))
        else:
            ids.extend(tokenizer.encode_text(text))
    return ids


def _chat_spans(messages: list[dict]) -> list[tuple[str, bool]]:
    _require_chat(messages)
    spans: list[tuple[str, bool]] = [(BOS, True)]

    def ctl(token: str) -> None:
        spans.append((token, True))

    def data(text: str) -> None:
        if text:
            spans.append((text, False))

    head_done = False
    i = 0
    while i < len(messages):
        message = messages[i]
        role = message.get("role")
        end = i + 1
        while (role in ("user", "assistant") and end < len(messages)
               and messages[end].get("role") == role):
            end += 1
        run = messages[i:end]
        i = end
        if role == "system":
            ctl(SYSTEM)
            data(text_content(message.get("content")))
            ctl(SYSTEM_END)
        elif role == "user":
            if not head_done:
                ctl(MODEL_SETTINGS)
                data(SETTINGS)
                ctl(MODEL_SETTINGS_END)
                head_done = True
            pieces = [text_content(item.get("content")) for item in run]
            joined = TURN_JOIN.join(piece for piece in pieces if piece)
            ctl(INST)
            data(joined)
            ctl(INST_END)
        elif role == "assistant":
            raw: list[str | tuple[str]] = []
            for item in run:
                reasoning = item.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    raw.append((reasoning,))
                body = text_content(item.get("content"))
                if body:
                    raw.append(body)
            pieces: list[str | tuple[str]] = []
            pending: list[str] = []
            for piece in raw:
                if isinstance(piece, str):
                    pending.append(piece)
                    continue
                if pending:
                    pieces.append(TURN_JOIN.join(pending))
                    pending.clear()
                pieces.append(piece)
            if pending:
                pieces.append(TURN_JOIN.join(pending))
            if pieces and isinstance(pieces[-1], str):
                pieces[-1] = pieces[-1].rstrip(" ")
            for piece in pieces:
                if isinstance(piece, tuple):
                    ctl(THINK)
                    data(piece[0])
                    ctl(THINK_END)
                else:
                    data(piece)
            ctl(EOS)
        elif role == "tool":
            raise ValueError("tools stay out of V1 Phase 4")
        else:
            raise ValueError(f"unknown role {role!r}")
    if not head_done:
        raise ValueError("chat must include a user message")
    return spans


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
