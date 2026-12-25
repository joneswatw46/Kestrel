"""Image parts for the Kestrel HTTP text service.

Vision stays off unless the server is started with --vision. Data URLs only:
the service never fetches a remote picture. Nano places one [IMG] per encoder
row. Muse wraps each picture as <|image_start|>, one <|patch|> per row, then
<|image_end|>.
"""
from __future__ import annotations

import base64
import re
from pathlib import Path

MAX_IMAGES = 8
MAX_IMAGE_BYTES = 20 * 1024 * 1024
_DATA_URL = re.compile(
    r"^data:(image/(?:png|jpeg|jpg|webp|gif));base64,([A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE,
)
_IMAGE_TYPES = {"image_url", "image", "input_image"}
NANO_IMAGE = "[IMG]"
MUSE_PATCH = "<|patch|>"
MUSE_IMAGE_START = "<|image_start|>"
MUSE_IMAGE_END = "<|image_end|>"


def content_parts(content, allow_images: bool = False) -> list[tuple[str, str]]:
    """Split message content into text and image URLs.

    Vision off keeps the text-only refusal so existing 400 checks stay put.
    """
    if content is None:
        return []
    if isinstance(content, str):
        return [("text", content)] if content else []
    if not isinstance(content, list):
        raise ValueError("message content must be text")
    parts: list[tuple[str, str]] = []
    for part in content:
        if not isinstance(part, dict):
            raise ValueError("text content only" if not allow_images else "each content part must be an object")
        kind = part.get("type")
        if kind == "text":
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("text content only" if not allow_images else "text parts need a string")
            if text:
                parts.append(("text", text))
            continue
        if allow_images and kind in _IMAGE_TYPES:
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if not isinstance(url, str) or not url:
                raise ValueError("image parts need an image_url")
            parts.append(("image", url))
            continue
        raise ValueError("text content only" if not allow_images else f"unsupported content part {kind!r}")
    return parts


def collect_images(messages: list[dict], allow_images: bool) -> list[str]:
    urls: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        for kind, value in content_parts(message.get("content"), allow_images=allow_images):
            if kind != "image":
                continue
            if role != "user":
                raise ValueError("image parts belong on user messages")
            urls.append(value)
    if len(urls) > MAX_IMAGES:
        raise ValueError(f"at most {MAX_IMAGES} images")
    return urls


def decode_data_url(url: str) -> tuple[str, bytes]:
    match = _DATA_URL.fullmatch(url.strip())
    if not match:
        raise ValueError("images must be data:image/...;base64 URLs")
    mime = match.group(1).lower()
    if mime == "image/jpg":
        mime = "image/jpeg"
    try:
        raw = base64.b64decode(match.group(2), validate=False)
    except Exception as exc:
        raise ValueError("image base64 is invalid") from exc
    if not raw:
        raise ValueError("image is empty")
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("image is too large")
    if mime == "image/png" and not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("PNG image is truncated")
    if mime == "image/jpeg" and not raw.startswith(b"\xff\xd8"):
        raise ValueError("JPEG image is truncated")
    suffix = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif"}[mime]
    return suffix, raw


def expand_image_pads(ids: list[int], pad_id: int, rows: list[int],
                      start_id: int | None = None, end_id: int | None = None) -> list[int]:
    """Replace each placeholder pad with one encoder-row run."""
    out: list[int] = []
    pending = list(rows)
    for token in ids:
        if token != pad_id:
            out.append(token)
            continue
        if not pending:
            raise ValueError("the prompt and its images do not match")
        n = pending.pop(0)
        if n < 1:
            raise ValueError("image encoder returned no rows")
        if start_id is not None:
            out.append(start_id)
        out.extend([pad_id] * n)
        if end_id is not None:
            out.append(end_id)
    if pending:
        raise ValueError("the prompt and its images do not match")
    return out


def concat_embeddings(paths: list[Path], dest: Path) -> None:
    with dest.open("wb") as out:
        for path in paths:
            out.write(path.read_bytes())


def parse_enc_ok(line: str) -> int:
    fields = line.split()
    if len(fields) < 3 or fields[0] != "ENC" or fields[1] != "OK":
        raise ValueError(line[4:] if line.startswith("ENC ") else line)
    n = int(fields[2])
    if n < 1:
        raise ValueError("image encoder returned no rows")
    return n
