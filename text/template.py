"""Mistral 5 / Tekken v15 chat template for text conversations.

A single user turn renders as:

    <s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST]

Multi-turn follows the v15 instruct dialect: optional `[SYSTEM_PROMPT]`, then
settings, then `[INST]user[/INST]answer</s>` before the next user turn.
Control IDs come only from those template markers. Message text is encoded as
ordinary tokens, so a spelling such as `[INST]` does not open a turn.
"""
from __future__ import annotations

import json

from text.tekken import Tekken, Utf8Stream
from text.vision import NANO_IMAGE, content_parts

SETTINGS = '{"reasoning_effort": "high"}'
BOS, EOS, INST, INST_END = "<s>", "</s>", "[INST]", "[/INST]"
MODEL_SETTINGS, MODEL_SETTINGS_END = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
SYSTEM, SYSTEM_END = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
THINK, THINK_END = "[THINK]", "[/THINK]"
TOOLS, TOOLS_END = "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]"
RESULTS, RESULTS_END = "[TOOL_RESULTS]", "[/TOOL_RESULTS]"
CALL, ARGS = "[TOOL_CALLS]", "[ARGS]"
IMG = NANO_IMAGE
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


def _tool_defs(tools: list[dict] | None) -> list[dict]:
    if not tools:
        return []
    if not isinstance(tools, list):
        raise ValueError("tools must be an array")
    out = []
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError("each tool must be an object")
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("each tool needs a function name")
        out.append({
            "type": "function",
            "function": {
                "name": name,
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {}),
            },
        })
    return out


def _call_function(call: dict) -> tuple[str, object]:
    if not isinstance(call, dict):
        raise ValueError("each tool call must be an object")
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("each tool call needs a function name")
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args) if args else {}
        except json.JSONDecodeError as exc:
            raise ValueError("tool call arguments must be JSON") from exc
    if not isinstance(args, dict):
        raise ValueError("tool call arguments must be an object")
    return name, args


def next_call_index(messages: list[dict] | None) -> int:
    used: set[str] = set()
    nxt = 0
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            cid = call.get("id")
            if not isinstance(cid, str) or not cid:
                continue
            used.add(cid)
            suffix = cid[5:] if cid.startswith("call_") else ""
            if suffix.isascii() and suffix.isdigit() and len(suffix) <= 9:
                nxt = max(nxt, int(suffix) + 1)
    while f"call_{nxt}" in used:
        nxt += 1
    return nxt


def _order_tool_results(messages: list[dict], start: int, results: list[dict]) -> list[dict]:
    run_start = start
    while run_start > 0 and messages[run_start - 1].get("role") == "assistant":
        run_start -= 1
    calls: list[dict] = []
    for message in messages[run_start:start]:
        if message.get("role") != "assistant":
            continue
        calls.extend(call for call in message.get("tool_calls") or [] if isinstance(call, dict))
    if not calls:
        return results
    by_id = {}
    unused = []
    for item in results:
        cid = item.get("tool_call_id")
        if isinstance(cid, str) and cid and cid not in by_id:
            by_id[cid] = item
        else:
            unused.append(item)
    ordered = []
    for call in calls:
        cid = call.get("id")
        if isinstance(cid, str) and cid in by_id:
            ordered.append(by_id.pop(cid))
        elif unused:
            ordered.append(unused.pop(0))
    ordered.extend(by_id.values())
    ordered.extend(unused)
    return ordered or results


def _require_chat(messages: list[dict], tools: list[dict] | None = None) -> None:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    enabled = bool(_tool_defs(tools))
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        if message.get("tool_calls") and not enabled:
            raise ValueError("tools stay out of V1 Phase 4")
        if message.get("role") == "tool" and not enabled:
            raise ValueError("tools stay out of V1 Phase 4")
    if not any(m.get("role") == "user" for m in messages):
        raise ValueError("chat must include a user message")
    last = messages[-1].get("role")
    if enabled:
        if last not in ("user", "tool"):
            raise ValueError("chat must end with a user or tool message")
    elif last != "user":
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


def render_chat(messages: list[dict], tools: list[dict] | None = None,
                offer_tools: bool = True, allow_images: bool = False) -> str:
    return "".join(text for text, _special in _chat_spans(messages, tools, offer_tools, allow_images))


def encode_chat(tokenizer: Tekken, messages: list[dict], tools: list[dict] | None = None,
                offer_tools: bool = True, allow_images: bool = False) -> list[int]:
    ids: list[int] = []
    for text, special in _chat_spans(messages, tools, offer_tools, allow_images):
        if special:
            ids.append(tokenizer.special_id(text))
        else:
            ids.extend(tokenizer.encode_text(text))
    return ids


def _chat_spans(messages: list[dict], tools: list[dict] | None = None,
                offer_tools: bool = True, allow_images: bool = False) -> list[tuple[str, bool]]:
    _require_chat(messages, tools)
    tool_defs = _tool_defs(tools) if offer_tools else []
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
        start = i
        i = end
        if role == "system":
            ctl(SYSTEM)
            data(text_content(message.get("content")))
            ctl(SYSTEM_END)
        elif role == "user":
            if not head_done:
                if tool_defs:
                    ctl(TOOLS)
                    data(json.dumps(tool_defs, ensure_ascii=False))
                    ctl(TOOLS_END)
                ctl(MODEL_SETTINGS)
                data(SETTINGS)
                ctl(MODEL_SETTINGS_END)
                head_done = True
            ctl(INST)
            if not allow_images:
                pieces = [text_content(item.get("content")) for item in run]
                data(TURN_JOIN.join(piece for piece in pieces if piece))
            else:
                first = True
                for item in run:
                    parts = content_parts(item.get("content"), allow_images=True)
                    if not first:
                        data(TURN_JOIN)
                    first = False
                    for kind, value in parts:
                        if kind == "image":
                            ctl(IMG)
                        else:
                            data(value)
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
            for item in run:
                for call in item.get("tool_calls") or []:
                    name, args = _call_function(call)
                    ctl(CALL)
                    data(name)
                    ctl(ARGS)
                    data(json.dumps(args, ensure_ascii=False))
            ctl(EOS)
        elif role == "tool":
            end = start + 1
            while end < len(messages) and messages[end].get("role") == "tool":
                end += 1
            for item in _order_tool_results(messages, start, messages[start:end]):
                ctl(RESULTS)
                data(text_content(item.get("content")))
                ctl(RESULTS_END)
            i = end
            continue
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

    def __init__(self, tokenizer: Tekken, tools: list[dict] | None = None,
                 messages: list[dict] | None = None):
        self.tok = tokenizer
        self.tools = _tool_defs(tools)
        self.thinking = False
        self.seen_think = False
        self.skip_answer_prefix = False
        self.answer = Utf8Stream()
        self.reason = Utf8Stream()
        self.parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.emit_field = "content"
        self.tool_calls: list[dict] = []
        self._call_name = bytearray()
        self._call_args = bytearray()
        self._in_call = False
        self._in_args = False
        self._call_index = next_call_index(messages)

    def push(self, token: int) -> str:
        if token == self.tok.eos:
            return ""
        if token == self.tok.think:
            self.thinking = True
            self.seen_think = True
            return ""
        if token == self.tok.think_end:
            leftover = self.reason.finish()
            if leftover:
                self.reasoning_parts.append(leftover)
            self.thinking = False
            self.skip_answer_prefix = True
            self.emit_field = "reasoning_content"
            return leftover
        if self.tools and token == self.tok.tool_calls:
            self._close_call()
            self._in_call = True
            self._in_args = False
            self._call_name = bytearray()
            self._call_args = bytearray()
            return ""
        if self.tools and token == self.tok.tool_args and self._in_call:
            self._in_args = True
            return ""
        if token < 1000:
            return ""
        if self.thinking:
            piece = self.reason.push(self.tok.token_bytes(token))
            if piece:
                self.reasoning_parts.append(piece)
            self.emit_field = "reasoning_content"
            return piece
        piece = self.tok.token_bytes(token)
        if self._in_call:
            if self._in_args:
                self._call_args.extend(piece)
            else:
                self._call_name.extend(piece)
            return ""
        return self._emit(self.answer.push(piece))

    def _close_call(self) -> None:
        if not self._in_call:
            return
        name = self._call_name.decode("utf-8", "replace").strip()
        raw = self._call_args.decode("utf-8", "replace").strip() or "{}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            args = None
        if name and isinstance(args, dict):
            self.tool_calls.append({
                "id": f"call_{self._call_index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            })
            self._call_index += 1
        elif name or raw:
            leftover = CALL + name + ARGS + raw
            self.parts.append(leftover)
        self._in_call = False
        self._in_args = False

    def _emit(self, piece: str) -> str:
        if not piece:
            return ""
        if self.skip_answer_prefix:
            piece = piece.lstrip("\n")
            if not piece:
                return ""
            self.skip_answer_prefix = False
        self.parts.append(piece)
        self.emit_field = "content"
        return piece

    @property
    def reasoning_content(self) -> str:
        return "".join(self.reasoning_parts)

    def finish(self) -> str:
        self._close_call()
        if self.thinking:
            leftover = self.reason.finish()
            if leftover:
                self.reasoning_parts.append(leftover)
            self.answer.finish()
            self.emit_field = "reasoning_content"
            return leftover
        self.emit_field = "content"
        return self._emit(self.answer.finish())
