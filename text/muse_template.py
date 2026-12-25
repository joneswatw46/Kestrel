"""Official Muse Glimmer chat template for default single-user text.

The rendered prompt starts with `<|begin_of_text|>` and ends with
`<|start|>assistant`. Control IDs come only from those template markers.
User text is escaped so a spelling such as `<|start|>` cannot open a turn.
"""
from __future__ import annotations

import os
from datetime import date

from text.muse_tok import (
    BOS,
    END_TEXT,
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


def render_single_user(content: str, *, when: str | None = None,
                       reasoning_effort: str = DEFAULT_EFFORT) -> str:
    if reasoning_effort not in EFFORTS:
        raise ValueError(f"Unsupported reasoning_effort: {reasoning_effort}")
    day = when or current_date()
    system = "\n\n".join((
        SYSTEM_LEAD,
        f"Knowledge cutoff: {CUTOFF}.",
        f"Current date: {day}.",
        f"Reasoning strength: {EFFORTS[reasoning_effort]}.",
        RECIPIENTS,
    ))
    user = escape_text(content)
    return (
        f"{BOS}{START}system{MESSAGE}{system}{EOT}"
        f"{START}user{MESSAGE}{user}{EOT}"
        f"{START}assistant"
    )


def encode_single_user(tokenizer: MuseTokenizer, content: str, *, when: str | None = None) -> list[int]:
    return tokenizer.encode_prompt(render_single_user(content, when=when))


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
