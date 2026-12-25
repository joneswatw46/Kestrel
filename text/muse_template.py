"""Official Muse Glimmer chat template for text conversations.

The rendered prompt starts with `<|begin_of_text|>` and ends with
`<|start|>assistant`. Control IDs come only from those template markers.
Message text is escaped so a spelling such as `<|start|>` cannot open a turn.
"""
from __future__ import annotations

import json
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
from text.template import next_call_index
from text.vision import MUSE_PATCH, content_parts

CUTOFF = "2026-02-28"
DEFAULT_EFFORT = "xhigh"
EFFORTS = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
SYSTEM_LEAD = "You are an open source large language model trained by Meta Superintelligence Labs"
_RECIPIENT = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*(?:\.[A-Za-z0-9_\-]+)*")
_EFFORT_WORD = re.compile(r"reasoning effort", re.IGNORECASE)
_INVOKE = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)">')
_PARAM = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>(.*?)</atem:parameter>', re.S)
CALLS, CALLS_END = "<atem:function_calls>", "</atem:function_calls>"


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
        if not isinstance(name, str) or not name or not _RECIPIENT.fullmatch(name):
            raise ValueError("each tool needs a function name")
        params = fn.get("parameters", {})
        if not isinstance(params, dict):
            raise ValueError("tool parameters must be an object")
        out.append({
            "name": name,
            "description": fn.get("description", "") if isinstance(fn.get("description", ""), str) else "",
            "parameters": params,
        })
    return out


def _call_function(call: dict) -> tuple[str, dict]:
    if not isinstance(call, dict):
        raise ValueError("each tool call must be an object")
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    name = fn.get("name")
    if not isinstance(name, str) or not name or not _RECIPIENT.fullmatch(name):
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


def _esc_attr(value: str) -> str:
    return (escape_text(value).replace("\r", " ").replace("\n", " ")
            .replace("&", "&amp;").replace('"', "&quot;").replace("'", "&#39;")
            .replace("<", "&lt;").replace(">", "&gt;"))


def _atem_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return escape_text(json.dumps(value, ensure_ascii=False))
    return escape_text(str(value))


def render_atem(name: str, args: dict) -> str:
    parts = [CALLS, "\n", f'<atem:invoke name="{_esc_attr(name)}">', "\n"]
    for key, value in args.items():
        parts.append(f'<atem:parameter name="{_esc_attr(str(key))}">')
        parts.append(_atem_value(value))
        parts.append("</atem:parameter>\n")
    parts.append("</atem:invoke>\n")
    parts.append(CALLS_END)
    return "".join(parts)


def parse_atem(body: str) -> list[tuple[str, dict]]:
    calls = []
    for match in _INVOKE.finditer(body):
        name = match.group(1)
        start = match.end()
        end = body.find("</atem:invoke>", start)
        chunk = body[start:end if end >= 0 else None]
        args = {}
        for key, raw in _PARAM.findall(chunk):
            text = raw
            try:
                args[key] = json.loads(text)
            except json.JSONDecodeError:
                args[key] = text
        calls.append((name, args))
    return calls


def _tool_schema_line(tool: dict) -> str:
    params = dict(tool["parameters"])
    if not params:
        params = {"type": "object", "properties": {}, "additionalProperties": False}
    elif "additionalProperties" not in params:
        params = {**params, "additionalProperties": False}
    return ('{"name": ' + json.dumps(tool["name"], ensure_ascii=False)
            + ', "description": ' + json.dumps(escape_text(str(tool["description"])), ensure_ascii=False)
            + ', "parameters": ' + escape_text(json.dumps(params, ensure_ascii=False)) + "}")


def _render_tool_defs(tools: list[dict]) -> str:
    lines = [
        "In this environment you have access to a set of tools you can use to answer the user's question.",
        "",
        'You can invoke a function by writing a "<atem:function_calls>" block like the following:',
        "<atem:function_calls>",
        '<atem:invoke name="$FUNCTION_NAME">',
        '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>',
        "...",
        "</atem:invoke>",
        "</atem:function_calls>",
        "",
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.",
        "Here are the functions available in JSONSchema format:",
        "// Tool metadata",
        '{"name": "", "description": ""}',
        "// Function schemas",
    ]
    lines.extend(_tool_schema_line(tool) for tool in tools)
    lines.extend([
        "",
        "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:",
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)",
        "",
        "to=example_tool_name_1.example_function_name_1",
        "",
        "<atem:function_calls>",
        '<atem:invoke name="example_tool_name_1.example_function_name_1">',
        '<atem:parameter name="example_parameter_1">value_1</atem:parameter>',
        "</atem:invoke>",
        "</atem:function_calls>",
        "",
        "to=example_tool_name_2.example_function_name_2",
        "",
        "<atem:function_calls>",
        '<atem:invoke name="example_tool_name_2.example_function_name_2">',
        '<atem:parameter name="example_parameter_2">This is the value for the second parameter',
        "that can span",
        '"multiple" lines',
        "</atem:parameter>",
        '<atem:parameter name="example_parameter_3">value_3</atem:parameter>',
        "</atem:invoke>",
        "</atem:function_calls>",
        "",
        "Tool Use Constraints:",
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
    ])
    return "\n".join(lines)


def _recipients_block(tools: list[dict]) -> str:
    if not tools:
        return RECIPIENTS
    first = tools[0]["name"]
    names = [f"[func_name] (e.g., {first})"]
    quoted = ['"self"', '"commentary"'] + [f'"{name}"' for name in names] + ['"user"']
    return (
        "Use the appropriate recipient for each message:\n\n"
        '- "self": private reasoning and tool planning.\n'
        '- "commentary": user-visible intermediate updates while the assistant will '
        "continue working, including messages sent to the user before or between tool calls.\n"
        '- "tool" or "[tool name]": the name of the tool to call.\n'
        '- "user": messages that end the assistant turn, such as a completed response or '
        "clarification question that waits for the user's reply; do not use for pre-tool "
        "updates or partial responses.\n\n"
        "# Valid recipients: " + ", ".join(quoted) + "."
    )


def _tool_name(messages: list[dict], message: dict) -> str:
    named = message.get("name")
    if isinstance(named, str) and named:
        if not _RECIPIENT.fullmatch(named):
            raise ValueError("tool message name must be a name")
        return named
    call_id = message.get("tool_call_id")
    if call_id is not None:
        for item in messages:
            for call in item.get("tool_calls") or []:
                if isinstance(call, dict) and call.get("id") == call_id:
                    name, _args = _call_function(call)
                    return name
    raise ValueError("tool message has no name and no matching tool_call_id")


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


def _system_block(instructions: str | None, *, when: str | None,
                  reasoning_effort: str, tools: list[dict] | None = None) -> str:
    if reasoning_effort not in EFFORTS:
        raise ValueError(f"Unsupported reasoning_effort: {reasoning_effort}")
    day = when or current_date()
    tool_defs = _tool_defs(tools)
    parts = [
        SYSTEM_LEAD,
        f"Knowledge cutoff: {CUTOFF}.",
        f"Current date: {day}.",
    ]
    if instructions:
        parts.append(instructions)
    if tool_defs:
        parts.append(_render_tool_defs(tool_defs))
    if "reasoning strength:" not in (instructions or "").lower():
        parts.append(f"Reasoning strength: {EFFORTS[reasoning_effort]}.")
    parts.append(_recipients_block(tool_defs))
    return "\n\n".join(parts)


def render_single_user(content: str, *, when: str | None = None,
                       reasoning_effort: str = DEFAULT_EFFORT) -> str:
    return render_chat([{"role": "user", "content": content}], when=when,
                       reasoning_effort=reasoning_effort)


def encode_single_user(tokenizer: MuseTokenizer, content: str, *, when: str | None = None) -> list[int]:
    return encode_chat(tokenizer, [{"role": "user", "content": content}], when=when)


def encode_chat(tokenizer: MuseTokenizer, messages: list[dict], *, when: str | None = None,
                reasoning_effort: str = DEFAULT_EFFORT, tools: list[dict] | None = None,
                offer_tools: bool = True, allow_images: bool = False) -> list[int]:
    return tokenizer.encode_prompt(render_chat(messages, when=when, reasoning_effort=reasoning_effort,
                                               tools=tools, offer_tools=offer_tools,
                                               allow_images=allow_images))


def user_text(messages: list[dict]) -> str:
    _require_chat(messages)
    if len(messages) != 1:
        raise ValueError("user_text expects one user text message")
    return text_content(messages[0].get("content"))


def _user_body(content, allow_images: bool) -> str:
    if not allow_images:
        return escape_text(text_content(content))
    pieces = []
    for kind, value in content_parts(content, allow_images=True):
        pieces.append(MUSE_PATCH if kind == "image" else escape_text(value))
    return "".join(pieces)


def render_chat(messages: list[dict], *, when: str | None = None,
                reasoning_effort: str = DEFAULT_EFFORT, tools: list[dict] | None = None,
                offer_tools: bool = True, allow_images: bool = False) -> str:
    _require_chat(messages, tools)
    rest = list(messages)
    instructions = None
    first = rest[0]
    if isinstance(first, dict) and first.get("role") in ("system", "developer"):
        instructions = _EFFORT_WORD.sub(_rewrite_effort,
                                        escape_text(text_content(first.get("content"))))
        rest = rest[1:]
    out = [BOS, START, "system", MESSAGE, _system_block(instructions, when=when,
                                                       reasoning_effort=reasoning_effort,
                                                       tools=tools if offer_tools else None), EOT]
    i = 0
    while i < len(rest):
        message = rest[i]
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        if role in ("system", "developer"):
            out.extend((START, role, MESSAGE, escape_text(text_content(message.get("content"))), EOT))
        elif role == "user":
            out.extend((START, "user", MESSAGE, _user_body(message.get("content"), allow_images), EOT))
        elif role == "assistant":
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            body = escape_text(text_content(message.get("content")))
            calls = message.get("tool_calls") or []
            if isinstance(reasoning, str) and reasoning:
                out.extend((START, "assistant to=self", MESSAGE, escape_text(reasoning), EOM))
            if calls:
                if body:
                    out.extend((START, "assistant to=commentary", MESSAGE, body, EOM))
                for index, call in enumerate(calls):
                    name, args = _call_function(call)
                    turn_end = EOT if index == len(calls) - 1 else EOM
                    out.extend((START, f"assistant to={name}", MESSAGE, render_atem(name, args), turn_end))
            elif body or not reasoning:
                recipient = message.get("recipient") or "user"
                if not isinstance(recipient, str) or not _RECIPIENT.fullmatch(recipient):
                    raise ValueError("assistant recipient must be a name")
                turn_end = EOT if recipient == "user" else EOM
                out.extend((START, f"assistant to={recipient}", MESSAGE, body, turn_end))
        elif role == "tool":
            name = _tool_name(messages, message)
            out.extend((START, f"tool {name}", MESSAGE,
                        f'<tool_output name="{_esc_attr(name)}">\n',
                        escape_text(text_content(message.get("content"))),
                        "\n</tool_output>", EOT))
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

    def __init__(self, tokenizer: MuseTokenizer, tools: list[dict] | None = None,
                 messages: list[dict] | None = None):
        self.tok = tokenizer
        self.tools = {item["name"] for item in _tool_defs(tools)}
        self.state = "header"
        self.header = "assistant"
        self.recipient = ""
        self.thinking = False
        self.seen_think = False
        self.skip_answer_prefix = False
        self.answer = Utf8Stream()
        self.reason = Utf8Stream()
        self.parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.emit_field = "content"
        self.buf = ""
        self.tool_calls: list[dict] = []
        self._tool_body = Utf8Stream()
        self._tool_parts: list[str] = []
        self._in_tool = False
        self._call_index = next_call_index(messages)

    def push(self, token: int) -> str:
        if token in self.tok.stop_ids:
            return ""
        if token == self.tok.start:
            leftover = self._flush_text()
            self.state = "header"
            self.header = ""
            self.recipient = ""
            return leftover
        if token == self.tok.message:
            self._open_message()
            return ""
        if token == self.tok.eom:
            leftover = self._flush_text()
            self.state = "header"
            self.header = ""
            return leftover
        if token in self.tok.special_text:
            return ""
        piece = self.tok.token_bytes(token)
        if self.state == "header":
            self.header += piece.decode("utf-8", errors="replace")
            return ""
        if self._in_tool:
            text = self._tool_body.push(piece)
            if text:
                self._tool_parts.append(text)
            return ""
        if self.thinking:
            if self.recipient != "self":
                return ""
            text = self.reason.push(piece)
            if text:
                self.reasoning_parts.append(text)
            self.emit_field = "reasoning_content"
            return text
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
        if recipient in self.tools:
            self._in_tool = True
            self.thinking = False
            self.state = "tool"
            self._tool_body = Utf8Stream()
            self._tool_parts = []
            return
        if recipient not in ("", "user"):
            # commentary and any other recipient stay out of HTTP content.
            self.thinking = True
            self.state = "reasoning"
            return
        self.thinking = False
        self.skip_answer_prefix = True
        self.state = "content"

    def _close_tool(self) -> None:
        if not self._in_tool:
            return
        body = "".join(self._tool_parts) + self._tool_body.finish()
        parsed = parse_atem(body)
        for name, args in parsed:
            self.tool_calls.append({
                "id": f"call_{self._call_index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            })
            self._call_index += 1
        self._in_tool = False

    def _flush_text(self) -> str:
        leftover = ""
        if self._in_tool:
            self._close_tool()
        elif self.state == "content" and not self.thinking:
            leftover = self._emit(self.answer.finish())
        elif self.thinking:
            if self.recipient == "self":
                leftover = self.reason.finish()
                if leftover:
                    self.reasoning_parts.append(leftover)
                    self.emit_field = "reasoning_content"
            else:
                self.reason.finish()
            self.answer.finish()
        else:
            self.answer.finish()
        self.thinking = False
        return leftover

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
        if self.state == "header" and self.header.strip() and not self.header.strip().startswith(("to=", "assistant")):
            self.state = "content"
            leftover = self.header
            self.header = ""
            return self._emit(leftover)
        return self._flush_text()
