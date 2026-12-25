"""Official Muse Glimmer chat template for text conversations.

The rendered prompt starts with `<|begin_of_text|>` and ends with
`<|start|>assistant`. Control IDs come only from those template markers.
Message text is escaped so a spelling such as `<|start|>` cannot open a turn.
"""
from __future__ import annotations

import os
import re
from datetime import date

from text.muse_tok import (
    BOS,
    EOM,
    EOT,
    MESSAGE,
    START,
    MuseTokenizer,
)
from text.tekken import Utf8Stream

CUTOFF = "2026-02-28"
DEFAULT_EFFORT = "xhigh"
EFFORTS = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
SYSTEM_LEAD = "You are an open source large language model trained by Meta Superintelligence Labs"
_RECIPIENT = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*(?:\.[A-Za-z0-9_\-]+)*")
_EFFORT_WORD = re.compile(r"reasoning effort", re.IGNORECASE)


def _rewrite_effort(match: re.Match[str]) -> str:
    words = []
    for src, dst in zip(match.group(0).split(), ("reasoning", "strength")):
        if src.isupper():
            words.append(dst.upper())
        elif src[:1].isupper():
            words.append(dst.capitalize())
        else:
            words.append(dst)
    return " ".join(words)
RECIPIENTS = (
    "Use the appropriate recipient for each message:\n\n"
    '- "self": private reasoning and tool planning.\n'
    '- "commentary": user-visible intermediate updates while the assistant will '
    "continue working, including messages sent to the user before or between tool calls.\n"
    '- "user": messages that end the assistant turn, such as a completed response or '
    "clarification question that waits for the user's reply; do not use for pre-tool "
    "updates or partial responses.\n\n"
    '# Valid recipients: "self", "commentary", "user".'
)


def current_date() -> str:
    named = os.environ.get("KESTREL_MUSE_DATE")
    if named:
        return date.fromisoformat(named).isoformat()
    return date.today().isoformat()


def escape_text(value: str) -> str:
    return (value.replace("<|", "< |")
            .replace("<image>", "< image>")
            .replace("<video>", "< video>"))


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


def _system_block(instructions: str | None, *, when: str | None,
                  reasoning_effort: str) -> str:
    if reasoning_effort not in EFFORTS:
        raise ValueError(f"Unsupported reasoning_effort: {reasoning_effort}")
    day = when or current_date()
    parts = [
        SYSTEM_LEAD,
        f"Knowledge cutoff: {CUTOFF}.",
        f"Current date: {day}.",
    ]
    if instructions:
        parts.append(instructions)
    if "reasoning strength:" not in (instructions or "").lower():
        parts.append(f"Reasoning strength: {EFFORTS[reasoning_effort]}.")
    parts.append(RECIPIENTS)
    return "\n\n".join(parts)


def render_single_user(content: str, *, when: str | None = None,
                       reasoning_effort: str = DEFAULT_EFFORT) -> str:
    return render_chat([{"role": "user", "content": content}], when=when,
                       reasoning_effort=reasoning_effort)


def encode_single_user(tokenizer: MuseTokenizer, content: str, *, when: str | None = None) -> list[int]:
    return encode_chat(tokenizer, [{"role": "user", "content": content}], when=when)


def encode_chat(tokenizer: MuseTokenizer, messages: list[dict], *, when: str | None = None,
                reasoning_effort: str = DEFAULT_EFFORT) -> list[int]:
    return tokenizer.encode_prompt(render_chat(messages, when=when, reasoning_effort=reasoning_effort))


def user_text(messages: list[dict]) -> str:
    _require_chat(messages)
    if len(messages) != 1:
        raise ValueError("user_text expects one user text message")
    return text_content(messages[0].get("content"))


def render_chat(messages: list[dict], *, when: str | None = None,
                reasoning_effort: str = DEFAULT_EFFORT) -> str:
    _require_chat(messages)
    rest = list(messages)
    instructions = None
    first = rest[0]
    if isinstance(first, dict) and first.get("role") in ("system", "developer"):
        instructions = _EFFORT_WORD.sub(_rewrite_effort,
                                        escape_text(text_content(first.get("content"))))
        rest = rest[1:]
    out = [BOS, START, "system", MESSAGE, _system_block(instructions, when=when,
                                                       reasoning_effort=reasoning_effort), EOT]
    i = 0
    while i < len(rest):
        message = rest[i]
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        if role in ("system", "developer"):
            out.extend((START, role, MESSAGE, escape_text(text_content(message.get("content"))), EOT))
        elif role == "user":
            out.extend((START, "user", MESSAGE, escape_text(text_content(message.get("content"))), EOT))
        elif role == "assistant":
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            body = escape_text(text_content(message.get("content")))
            if isinstance(reasoning, str) and reasoning:
                out.extend((START, "assistant to=self", MESSAGE, escape_text(reasoning), EOM))
            if body or not reasoning:
                recipient = message.get("recipient") or "user"
                if not isinstance(recipient, str) or not _RECIPIENT.fullmatch(recipient):
                    raise ValueError("assistant recipient must be a name")
                turn_end = EOT if recipient == "user" else EOM
                out.extend((START, f"assistant to={recipient}", MESSAGE, body, turn_end))
        elif role == "tool":
            raise ValueError("tools stay out of V1 Phase 4")
        else:
            raise ValueError(f"unknown role {role!r}")
        i += 1
    out.extend((START, "assistant"))
    return "".join(out)


class ReplyAssembler:
    """Turn generated Muse IDs into visible answer text.

    The prompt already ends at `<|start|>assistant`. Reasoning is the `self`
    recipient; the HTTP `message.content` is the `user` recipient.
    """

    def __init__(self, tokenizer: MuseTokenizer):
        self.tok = tokenizer
        self.state = "header"
        self.header = "assistant"
        self.recipient = ""
        self.thinking = False
        self.seen_think = False
        self.skip_answer_prefix = False
        self.answer = Utf8Stream()
        self.parts: list[str] = []
        self.buf = ""

    def push(self, token: int) -> str:
        if token in self.tok.stop_ids:
            return ""
        if token == self.tok.start:
            self._flush_text()
            self.state = "header"
            self.header = ""
            self.recipient = ""
            return ""
        if token == self.tok.message:
            self._open_message()
            return ""
        if token == self.tok.eom:
            self._flush_text()
            self.state = "header"
            self.header = ""
            return ""
        if token in self.tok.special_text:
            return ""
        piece = self.tok.token_bytes(token)
        if self.state == "header":
            self.header += piece.decode("utf-8", errors="replace")
            return ""
        if self.thinking:
            return ""
        return self._emit(self.answer.push(piece))

    def _open_message(self) -> None:
        head = self.header.strip()
        if head.startswith("assistant"):
            head = head[len("assistant"):].strip()
        recipient = head[3:].split(" constrain=", 1)[0].strip() if head.startswith("to=") else head
        self.recipient = recipient
        self.header = ""
        if recipient == "self":
            self.thinking = True
            self.seen_think = True
            self.state = "reasoning"
            return
        if recipient not in ("", "user"):
            # commentary, tools, and any other recipient stay out of HTTP content.
            self.thinking = True
            self.state = "reasoning"
            return
        self.thinking = False
        self.skip_answer_prefix = True
        self.state = "content"

    def _flush_text(self) -> None:
        if self.state == "content" and not self.thinking:
            self._emit(self.answer.finish())
        else:
            self.answer.finish()
        self.thinking = False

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
        if self.state == "header" and self.header.strip() and not self.header.strip().startswith(("to=", "assistant")):
            self.state = "content"
            leftover = self.header
            self.header = ""
            return self._emit(leftover)
        self._flush_text()
        return ""
