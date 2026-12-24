"""Mistral 5 / Tekken v15 chat template for default single-user text.

The rendered prompt is:

    <s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST]

Control IDs come only from those template markers. User text is encoded as
ordinary tokens, so a message that contains `[INST]` does not open a turn.
"""
from __future__ import annotations

from text.tekken import Tekken

SETTINGS = '{"reasoning_effort": "high"}'
BOS, INST, INST_END = "<s>", "[INST]", "[/INST]"
MODEL_SETTINGS, MODEL_SETTINGS_END = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"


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
    start, end = "[THINK]", "[/THINK]"
    if start in text and end in text:
        after = text.split(end, 1)[1]
        return after.lstrip("\n")
    return text
