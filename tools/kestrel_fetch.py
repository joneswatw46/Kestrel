#!/usr/bin/env python3
"""Download a Hugging Face model repo, verify hashes, and record official sampling params.

Stdlib only. huggingface_hub is not a Kestrel dependency.

    python3 -B tools/kestrel-fetch download --repo ORG/NAME --dir DIR [--revision REV]
    python3 -B tools/kestrel-fetch verify --dir DIR

HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) is read from the environment for gated repos
and is never logged. HF_ENDPOINT may name a mirror. Target directories are always
arguments; this tool never hard-codes a machine path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SCHEMA_NAME = "kestrel-source"
SCHEMA_VERSION = 1
SIDECAR_NAME = "kestrel-source.json"
PARTIAL_SUFFIX = ".kestrel-partial"
UPSTREAM_DIR = "upstream"
UPSTREAM_GEN_NAME = "generation_config.json"
USER_AGENT = "kestrel-fetch/1"
CHUNK = 8 << 20
MAX_CHAIN = 12
SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")

SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "eos_token_id",
    "bos_token_id",
    "pad_token_id",
    "max_new_tokens",
)

NON_OFFICIAL_RELATIONS = {
    "quantized",
    "finetune",
    "fine-tune",
    "fine_tune",
    "merge",
    "adapter",
    "lora",
}

NAME_MARKERS = (
    ("uncensored", "uncensored"),
    ("abliterat", "abliterated"),
    ("exl3", "exl3"),
    ("gguf", "gguf"),
    ("gptq", "gptq"),
    ("awq", "awq"),
    ("-merge", "merge"),
    ("merge-", "merge"),
)

README_KEY_PATTERNS = (
    ("temperature", re.compile(r"(?i)\btemperature\b\s*[=:]\s*([0-9]*\.?[0-9]+)")),
    ("top_p", re.compile(r"(?i)\btop[_\s-]?p\b\s*[=:]\s*([0-9]*\.?[0-9]+)")),
    ("top_k", re.compile(r"(?i)\btop[_\s-]?k\b\s*[=:]\s*([0-9]+)")),
    ("min_p", re.compile(r"(?i)\bmin[_\s-]?p\b\s*[=:]\s*([0-9]*\.?[0-9]+)")),
    ("repetition_penalty", re.compile(
        r"(?i)\b(?:repetition[_\s-]?penalty|repeat[_\s-]?penalty)\b\s*[=:]\s*([0-9]*\.?[0-9]+)")),
    ("presence_penalty", re.compile(
        r"(?i)\bpresence[_\s-]?penalty\b\s*[=:]\s*([0-9]*\.?[0-9]+)")),
    ("frequency_penalty", re.compile(
        r"(?i)\bfrequency[_\s-]?penalty\b\s*[=:]\s*([0-9]*\.?[0-9]+)")),
    ("max_new_tokens", re.compile(
        r"(?i)\bmax[_\s-]?new[_\s-]?tokens\b\s*[=:]\s*([0-9]+)")),
)

INT_KEYS = {"top_k", "max_new_tokens", "eos_token_id", "bos_token_id", "pad_token_id"}

WEIGHT_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".gguf",
    ".ggml",
    ".npz",
    ".h5",
    ".msgpack",
    ".onnx",
    ".engine",
    ".basalt",
    ".exl3",
)
MAX_RUNTIME_BYTES = 64 << 20
RUNTIME_EXACT = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "image_processor_config.json",
    "preprocessor.json",
    "tekken.json",
    "params.json",
}


class FetchError(Exception):
    """A download, verification, or metadata error that should fail the command."""


def require(ok, message):
    if not ok:
        raise FetchError(message)


def redact(text, token):
    if not text:
        return text
    out = str(text)
    if token:
        out = out.replace(token, "<redacted>")
    out = re.sub(r"(?i)(authorization:\s*bearer\s+)\S+", r"\1<redacted>", out)
    out = re.sub(r"(?i)(hf_token=)\S+", r"\1<redacted>", out)
    return out


def hf_token():
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return ""


def hf_endpoint(override=None):
    raw = (override or os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/")
    return raw or "https://huggingface.co"


def encode_json(obj):
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_text(path, text):
    atomic_write_bytes(path, text.encode("utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1_file(path):
    size = Path(path).stat().st_size
    digest = hashlib.sha1()
    digest.update(b"blob %d\0" % size)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1_bytes(data):
    digest = hashlib.sha1()
    digest.update(b"blob %d\0" % len(data))
    digest.update(data)
    return digest.hexdigest()


def normalize_sha256(value):
    text = str(value or "").strip().lower()
    if text.startswith("sha256:"):
        text = text[7:]
    return text


def normalize_etag(value):
    text = str(value or "").strip()
    if text.startswith("W/"):
        text = text[2:].strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1]
    if text.startswith("sha256:"):
        text = text[7:]
    return text.lower()


def safe_relpath(path):
    text = str(path or "").replace("\\", "/")
    require(text and not text.startswith("/"), f"refusing absolute path: {path}")
    parts = []
    for part in text.split("/"):
        require(part not in ("", ".", ".."), f"refusing unsafe path: {path}")
        parts.append(part)
    return "/".join(parts)


def dest_path(root, rel):
    rel = safe_relpath(rel)
    path = Path(root) / rel
    resolved_root = Path(root).resolve()
    resolved = path.resolve()
    require(resolved == resolved_root or resolved_root in resolved.parents,
            f"path escapes target dir: {rel}")
    return path


def parse_front_matter(text):
    """Minimal YAML front matter: scalars and `- item` lists. No PyYAML."""
    out = {}
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return out
    key = None
    for line in lines[1:]:
        if line.strip() == "---":
            break
        stripped = line.strip()
        if stripped.startswith("- ") and key:
            current = out.get(key)
            item = stripped[2:].strip().strip("'\"")
            if isinstance(current, list):
                current.append(item)
            elif current in (None, ""):
                out[key] = [item]
            else:
                out[key] = [current, item]
        elif ":" in line and not line.startswith(" "):
            key, value = (part.strip() for part in line.split(":", 1))
            value = value.strip().strip("'\"")
            out[key] = value if value else []
            if value == "":
                out[key] = []
    return out


def as_repo_list(value):
    if value is None or value == "":
        return []
    if isinstance(value, str):
        text = value.strip().strip("'\"")
        return [text] if text else []
    if isinstance(value, (list, tuple)):
        repos = []
        for item in value:
            repos.extend(as_repo_list(item))
        return repos
    return []


def looks_like_repo_id(value):
    text = str(value or "").strip()
    if text.count("/") != 1:
        return False
    org, name = text.split("/", 1)
    return bool(org) and bool(name) and " " not in text


def file_names(files):
    return [entry["path"] for entry in files]


def classify_repo(repo, card, files, tags):
    reasons = []
    relation = str((card or {}).get("base_model_relation") or "").strip().lower()
    bases = as_repo_list((card or {}).get("base_model"))
    # Listing a base model is normal for an official publisher checkpoint.
    # Only a derivative relation or a packaging marker makes the repo unofficial.
    if relation in NON_OFFICIAL_RELATIONS:
        reasons.append(f"base_model_relation:{relation}")
    elif bases and relation:
        reasons.append("base_model")
    blob = " ".join([
        repo.lower(),
        " ".join(str(tag).lower() for tag in (tags or [])),
        " ".join(name.lower() for name in file_names(files)),
    ])
    for needle, label in NAME_MARKERS:
        if needle in blob and label not in reasons:
            reasons.append(label)
    if any(name.lower().endswith(".gguf") for name in file_names(files)) and "gguf" not in reasons:
        reasons.append("gguf")
    official = not reasons
    kind = "official"
    if not official:
        if relation in NON_OFFICIAL_RELATIONS:
            kind = "finetune" if relation.startswith("fine") else relation
        elif "gguf" in reasons or "exl3" in reasons or "gptq" in reasons or "awq" in reasons:
            kind = "quantized"
        elif "uncensored" in reasons:
            kind = "uncensored"
        elif "abliterated" in reasons:
            kind = "abliterated"
        elif "merge" in reasons:
            kind = "merge"
        elif bases:
            kind = "derivative"
        else:
            kind = "unknown_derivative"
    return {
        "official": official,
        "kind": kind,
        "reasons": reasons,
        "base_model": bases,
        "base_model_relation": relation or None,
    }


def coerce_number(key, raw):
    if key in ("eos_token_id", "bos_token_id", "pad_token_id"):
        return raw
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        if key in INT_KEYS and isinstance(raw, float) and raw.is_integer():
            return int(raw)
        return raw
    text = str(raw).strip()
    try:
        if key in INT_KEYS or re.fullmatch(r"-?[0-9]+", text):
            return int(text)
        return float(text)
    except ValueError:
        return None


def extract_generation_params(config, repo, commit, file_name):
    values = {}
    if not isinstance(config, dict):
        return values
    for key in SAMPLING_KEYS:
        if key not in config:
            continue
        raw = config[key]
        if raw is None:
            continue
        value = raw if key in ("eos_token_id", "bos_token_id", "pad_token_id") else coerce_number(key, raw)
        if value is None:
            continue
        values[key] = {
            "value": value,
            "source": "generation_config",
            "file": file_name,
            "repo": repo,
            "commit": commit,
        }
    return values


def _preset_for_context(context):
    text = context.lower()
    if re.search(r"non[- ]thinking|no[- ]thinking|instruct mode", text):
        return "non-thinking"
    if re.search(r"\bthinking\b", text):
        return "thinking"
    return "default"


def extract_readme_params(text, repo, commit, file_name="README.md"):
    """Best-effort extraction. Only records values that appear next to a known key."""
    if not text:
        return []
    lines = text.splitlines()
    presets = {}
    heading = ""
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
        window = " ".join(lines[max(0, index - 2):index + 1])
        context = f"{heading} {window}"
        found = {}
        quote_bits = []
        for key, pattern in README_KEY_PATTERNS:
            match = pattern.search(line)
            if not match:
                continue
            value = coerce_number(key, match.group(1))
            if value is None:
                continue
            found[key] = value
            quote_bits.append(stripped)
        if not found:
            continue
        preset = _preset_for_context(context)
        bucket = presets.setdefault(preset, {"values": {}, "quotes": []})
        for key, value in found.items():
            bucket["values"].setdefault(key, value)
        quote = stripped[:240]
        if quote and quote not in bucket["quotes"]:
            bucket["quotes"].append(quote)
    results = []
    for preset, bucket in presets.items():
        if not bucket["values"]:
            continue
        results.append({
            "preset": preset,
            "source": "readme",
            "repo": repo,
            "commit": commit,
            "file": file_name,
            "quote": " | ".join(bucket["quotes"])[:500],
            "values": {
                key: {
                    "value": value,
                    "source": "readme",
                    "file": file_name,
                    "repo": repo,
                    "commit": commit,
                    "quote": " | ".join(bucket["quotes"])[:500],
                }
                for key, value in bucket["values"].items()
            },
        })
    return results


def values_equal(left, right):
    if isinstance(left, list) or isinstance(right, list):
        return left == right
    if isinstance(left, float) or isinstance(right, float):
        try:
            return float(left) == float(right)
        except (TypeError, ValueError):
            return left == right
    return left == right


def diff_generation_params(local, upstream):
    differences = []
    keys = sorted(set(local) | set(upstream))
    for key in keys:
        if key not in local or key not in upstream:
            differences.append({
                "key": key,
                "downloaded": None if key not in local else local[key]["value"],
                "official": None if key not in upstream else upstream[key]["value"],
            })
            continue
        if not values_equal(local[key]["value"], upstream[key]["value"]):
            differences.append({
                "key": key,
                "downloaded": local[key]["value"],
                "official": upstream[key]["value"],
            })
    return differences


class HubRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow Hub redirects, keep the Hub ETag, and drop Authorization off-host."""

    def __init__(self):
        super().__init__()
        self.linked_etag = ""

    def reset(self):
        self.linked_etag = ""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        linked = headers.get("X-Linked-Etag") or ""
        if linked and not self.linked_etag:
            self.linked_etag = linked
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = urllib.parse.urlsplit(req.full_url).netloc
        new_host = urllib.parse.urlsplit(newurl).netloc
        if old_host != new_host and new_req.has_header("Authorization"):
            new_req.remove_header("Authorization")
        return new_req


class HuggingFaceHub:
    def __init__(self, endpoint=None, token=None, opener=None):
        self.endpoint = hf_endpoint(endpoint)
        self.token = hf_token() if token is None else token
        self.redirects = HubRedirectHandler()
        self.opener = opener or urllib.request.build_opener(self.redirects)

    def _headers(self, extra=None):
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        if extra:
            headers.update(extra)
        return headers

    def _request(self, url, extra_headers=None, method="GET"):
        request = urllib.request.Request(url, headers=self._headers(extra_headers), method=method)
        try:
            return self.opener.open(request, timeout=120)
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")[:300]
            except Exception:
                body = ""
            message = f"HTTP {exc.code} for {self._safe_url(url)}"
            if body:
                message += f": {body}"
            raise FetchError(redact(message, self.token)) from None
        except urllib.error.URLError as exc:
            raise FetchError(redact(f"request failed for {self._safe_url(url)}: {exc.reason}", self.token)) from None

    def _safe_url(self, url):
        parsed = urllib.parse.urlsplit(url)
        return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))

    def _read_json(self, url):
        with self._request(url) as response:
            raw = response.read()
            link = response.headers.get("Link")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise FetchError(f"invalid JSON from {self._safe_url(url)}: {exc}") from None
        return payload, link

    def model_info(self, repo, revision=None):
        repo = repo.strip()
        require(looks_like_repo_id(repo), f"repo id must be ORG/NAME, got {repo!r}")
        quoted = urllib.parse.quote(repo, safe="/")
        if revision:
            rev = urllib.parse.quote(str(revision), safe="")
            url = f"{self.endpoint}/api/models/{quoted}/revision/{rev}"
        else:
            url = f"{self.endpoint}/api/models/{quoted}"
        payload, _ = self._read_json(url)
        sha = str(payload.get("sha") or "").lower()
        require(COMMIT_RE.match(sha), f"could not resolve commit sha for {repo}")
        card = payload.get("cardData") or {}
        if not isinstance(card, dict):
            card = {}
        tags = payload.get("tags") or []
        return {
            "repo": payload.get("id") or repo,
            "commit": sha,
            "card": card,
            "tags": tags,
            "gated": bool(payload.get("gated")),
        }

    def list_files(self, repo, commit):
        quoted = urllib.parse.quote(repo, safe="/")
        url = f"{self.endpoint}/api/models/{quoted}/tree/{commit}?recursive=true"
        files = []
        seen = set()
        while url:
            payload, link = self._read_json(url)
            require(isinstance(payload, list), f"unexpected tree listing for {repo}")
            for entry in payload:
                if not isinstance(entry, dict) or entry.get("type") != "file":
                    continue
                path = safe_relpath(entry.get("path"))
                if path in seen:
                    continue
                seen.add(path)
                lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else None
                git_oid = str(entry.get("oid") or "").lower()
                if lfs:
                    oid = normalize_sha256(lfs.get("oid"))
                    size = int(lfs.get("size") or 0)
                    require(SHA256_RE.match(oid), f"missing LFS sha256 for {path}")
                    files.append({
                        "path": path,
                        "size": size,
                        "storage": "lfs",
                        "lfs_oid": oid,
                        "git_oid": git_oid,
                    })
                else:
                    size = int(entry.get("size") or 0)
                    require(SHA1_RE.match(git_oid), f"missing git blob oid for {path}")
                    files.append({
                        "path": path,
                        "size": size,
                        "storage": "git",
                        "lfs_oid": None,
                        "git_oid": git_oid,
                    })
            url = next_link(link, url, self.endpoint)
        files.sort(key=lambda item: item["path"])
        require(files, f"no files listed for {repo}@{commit}")
        return files

    def download_file(self, repo, commit, entry, dest_root, log=None):
        rel = entry["path"]
        final = dest_path(dest_root, rel)
        partial = Path(str(final) + PARTIAL_SUFFIX)
        final.parent.mkdir(parents=True, exist_ok=True)
        if final.is_file() and verify_local_file(final, entry)["ok"]:
            if log:
                log(f"skip {rel} (already verified)")
            if partial.exists():
                partial.unlink()
            return {"path": rel, "skipped": True, "resumed": False}

        resume_from = 0
        if partial.is_file():
            resume_from = partial.stat().st_size
            if resume_from > entry["size"]:
                partial.unlink()
                resume_from = 0
            elif resume_from == entry["size"]:
                result = verify_local_file(partial, entry)
                if result["ok"]:
                    os.replace(partial, final)
                    if log:
                        log(f"resumed {rel} sha256={result['sha256']}")
                    return {"path": rel, "skipped": False, "resumed": True, **result}
                partial.unlink()
                resume_from = 0

        quoted_repo = urllib.parse.quote(repo, safe="/")
        quoted_path = urllib.parse.quote(rel, safe="/")
        url = f"{self.endpoint}/{quoted_repo}/resolve/{commit}/{quoted_path}"
        extra = {"Accept": "*/*"}
        if resume_from:
            extra["Range"] = f"bytes={resume_from}-"

        resumed = False
        etag = ""
        self.redirects.reset()
        with self._request(url, extra_headers=extra) as response:
            status = getattr(response, "status", None) or response.getcode()
            if self.redirects.linked_etag:
                etag = normalize_etag(self.redirects.linked_etag)
            else:
                final_host = urllib.parse.urlsplit(response.geturl()).netloc
                hub_host = urllib.parse.urlsplit(self.endpoint).netloc
                if final_host == hub_host:
                    etag = normalize_etag(
                        response.headers.get("X-Linked-Etag") or response.headers.get("ETag") or "")
            mode = "ab" if resume_from and status == 206 else "wb"
            if resume_from and status == 206:
                resumed = True
            elif resume_from and status == 200:
                resume_from = 0
                mode = "wb"
            elif resume_from and status not in (200, 206):
                raise FetchError(f"unexpected HTTP {status} while resuming {rel}")
            with open(partial, mode) as handle:
                while True:
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())

        result = verify_local_file(partial, entry, etag=etag)
        if not result["ok"]:
            try:
                partial.unlink()
            except OSError:
                pass
            raise FetchError(f"verification failed for {rel}: {result['error']}")
        os.replace(partial, final)
        if log:
            action = "resumed" if resumed else "downloaded"
            log(f"{action} {rel} sha256={result['sha256']}")
        return {"path": rel, "skipped": False, "resumed": resumed, **result}

    def read_bytes(self, repo, commit, path):
        quoted_repo = urllib.parse.quote(repo, safe="/")
        quoted_path = urllib.parse.quote(safe_relpath(path), safe="/")
        url = f"{self.endpoint}/{quoted_repo}/resolve/{commit}/{quoted_path}"
        with self._request(url, extra_headers={"Accept": "*/*"}) as response:
            return response.read()

    def try_read_bytes(self, repo, commit, path):
        try:
            return self.read_bytes(repo, commit, path)
        except FetchError as exc:
            if "HTTP 404" in str(exc):
                return None
            raise


def next_link(link_header, current_url=None, endpoint=None):
    if not link_header:
        return None
    for part in link_header.split(","):
        section = part.strip()
        if 'rel="next"' not in section and "rel=next" not in section:
            continue
        start = section.find("<")
        end = section.find(">")
        if start != -1 and end != -1:
            target = section[start + 1:end]
            if current_url:
                target = urllib.parse.urljoin(current_url, target)
            if endpoint:
                hub_host = urllib.parse.urlsplit(endpoint).netloc
                next_host = urllib.parse.urlsplit(target).netloc
                require(next_host == hub_host, "tree pagination left the Hub host")
            return target
    return None


def verify_local_file(path, entry, etag=""):
    path = Path(path)
    if not path.is_file():
        return {"ok": False, "error": "missing file", "sha256": None, "size": None}
    size = path.stat().st_size
    sha256 = sha256_file(path)
    if size != entry["size"]:
        return {"ok": False, "error": f"size {size} != expected {entry['size']}", "sha256": sha256, "size": size}
    if entry["storage"] == "lfs":
        expected = normalize_sha256(entry["lfs_oid"])
        if sha256 != expected:
            return {"ok": False, "error": f"sha256 {sha256} != LFS oid {expected}", "sha256": sha256, "size": size}
        if etag and SHA256_RE.match(etag) and etag != expected:
            return {"ok": False, "error": f"etag {etag} != LFS oid {expected}", "sha256": sha256, "size": size}
        return {"ok": True, "error": None, "sha256": sha256, "size": size, "git_oid": entry.get("git_oid")}
    blob = git_blob_sha1_file(path)
    expected = str(entry.get("git_oid") or "").lower()
    if blob != expected:
        return {"ok": False, "error": f"git blob {blob} != expected {expected}", "sha256": sha256, "size": size}
    if etag:
        cleaned = etag.lower()
        if SHA1_RE.match(cleaned) and cleaned != expected:
            return {"ok": False, "error": f"etag {cleaned} != git blob {expected}", "sha256": sha256, "size": size}
        if SHA256_RE.match(cleaned) and cleaned != sha256:
            return {"ok": False, "error": f"etag {cleaned} != sha256 {sha256}", "sha256": sha256, "size": size}
    return {"ok": True, "error": None, "sha256": sha256, "size": size, "git_oid": blob}


def load_card(hub, info, files):
    card = dict(info.get("card") or {})
    names = set(file_names(files))
    readme_name = "README.md" if "README.md" in names else None
    readme_text = ""
    if readme_name:
        raw = hub.try_read_bytes(info["repo"], info["commit"], readme_name)
        if raw is not None:
            readme_text = raw.decode("utf-8", "replace")
            parsed = parse_front_matter(readme_text)
            if not card.get("base_model") and parsed.get("base_model"):
                card["base_model"] = parsed.get("base_model")
            if not card.get("base_model_relation") and parsed.get("base_model_relation"):
                card["base_model_relation"] = parsed.get("base_model_relation")
    return card, readme_text


def load_generation_config_bytes(hub, repo, commit, files=None, local_dir=None):
    if local_dir is not None:
        path = Path(local_dir) / UPSTREAM_GEN_NAME
        if path.is_file():
            return path.read_bytes()
    if files is not None and UPSTREAM_GEN_NAME not in file_names(files):
        return None
    return hub.try_read_bytes(repo, commit, UPSTREAM_GEN_NAME)


def parse_generation_config(raw):
    if raw is None:
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FetchError(f"invalid generation_config.json: {exc}") from None
    require(isinstance(payload, dict), "generation_config.json must be an object")
    return payload


def canonical_repo_id(repo, aliases):
    seen = set()
    while repo in aliases and aliases[repo] != repo and repo not in seen:
        seen.add(repo)
        repo = aliases[repo]
    return repo


def find_ancestry_cycle(start_repo, edges, aliases=None):
    aliases = aliases or {}
    visiting = set()
    visited = set()

    def dfs(node):
        node = canonical_repo_id(node, aliases)
        if node in visiting:
            return node
        if node in visited or node not in edges:
            return None
        visiting.add(node)
        for nxt in edges.get(node) or []:
            if not looks_like_repo_id(nxt):
                continue
            found = dfs(nxt)
            if found:
                return found
        visiting.remove(node)
        visited.add(node)
        return None

    return dfs(start_repo)


def walk_upstream(hub, start_repo, start_commit, start_card, start_class):
    chain = [{
        "repo": start_repo,
        "commit": start_commit,
        "relation": None,
        "official": start_class["official"],
    }]
    if start_class["official"]:
        return {
            "resolved": True,
            "reason": None,
            "chain": chain,
            "official_repo": start_repo,
            "official_commit": start_commit,
        }

    seen = {start_repo}
    aliases = {start_repo: start_repo}
    relation = start_class.get("base_model_relation")
    bases = list(start_class.get("base_model") or [])
    if not bases:
        return {
            "resolved": False,
            "reason": "missing base_model",
            "chain": chain,
            "official_repo": None,
            "official_commit": None,
        }

    hops = 0
    official = None
    unresolved_reasons = []
    pending = [(base, relation or "derivative") for base in bases]
    edges = {start_repo: list(bases)}
    # Breadth first so direct parents are visited before a deeper ancestor of an earlier parent.
    while pending:
        parent, rel = pending.pop(0)
        if not looks_like_repo_id(parent):
            unresolved_reasons.append(f"base_model is not an HF repo id: {parent}")
            chain.append({"repo": parent, "commit": None, "relation": rel, "official": False})
            continue
        parent_key = canonical_repo_id(parent, aliases)
        if parent in seen or parent_key in seen:
            continue
        hops += 1
        if hops > MAX_CHAIN:
            unresolved_reasons.append("upstream chain exceeded hop limit")
            break
        seen.add(parent)
        try:
            info = hub.model_info(parent)
            canonical = info["repo"]
            aliases[parent] = canonical
            aliases[canonical] = canonical
            if canonical in seen and canonical != parent:
                seen.add(canonical)
                continue
            seen.add(canonical)
            files = hub.list_files(canonical, info["commit"])
            card, _ = load_card(hub, info, files)
        except FetchError as exc:
            unresolved_reasons.append(f"could not resolve {parent}: {exc}")
            chain.append({"repo": parent, "commit": None, "relation": rel, "official": False})
            continue
        classification = classify_repo(canonical, card, files, info.get("tags"))
        next_bases = list(classification.get("base_model") or [])
        # An official publisher checkpoint is the end of this branch, even if it lists a base.
        edges[canonical] = [] if classification["official"] else next_bases
        chain.append({
            "repo": canonical,
            "commit": info["commit"],
            "relation": rel,
            "official": classification["official"],
        })
        if classification["official"] and (official is None or not official[2]["official"]):
            official = (canonical, info["commit"], classification, card, files)
        elif not classification["base_model"] and official is None:
            official = (canonical, info["commit"], classification, card, files)
        if not classification["official"]:
            next_rel = classification.get("base_model_relation") or "derivative"
            for base in next_bases:
                pending.append((base, next_rel))

    cycle_at = find_ancestry_cycle(start_repo, edges, aliases)
    if cycle_at:
        unresolved_reasons.append(f"cycle at {cycle_at}")

    unresolved_reason = "; ".join(dict.fromkeys(unresolved_reasons)) or None
    if official is None:
        return {
            "resolved": False,
            "reason": unresolved_reason or "upstream chain could not be resolved",
            "chain": chain,
            "official_repo": None,
            "official_commit": None,
        }

    official_repo, official_commit, classification, card, files = official
    # If the terminal repo still has derivative markers but no base_model, treat it as the
    # furthest reachable publisher and record that it is not classified official.
    resolved = unresolved_reason is None
    reason = unresolved_reason
    if not classification["official"] and classification["base_model"]:
        resolved = False
        reason = reason or "terminal repo still lists base_model"
    elif not classification["official"] and reason is None:
        reason = "terminal repo has no base_model but is not classified official"
        resolved = True
    return {
        "resolved": resolved,
        "reason": reason,
        "chain": chain,
        "official_repo": official_repo,
        "official_commit": official_commit,
        "_card": card,
        "_files": files,
        "_classification": classification,
    }


def is_weight_file(path):
    name = str(path).lower()
    return any(name.endswith(suffix) for suffix in WEIGHT_SUFFIXES)


def is_runtime_file(path, size):
    if is_weight_file(path):
        return False
    if size is not None and int(size) > MAX_RUNTIME_BYTES:
        return False
    name = Path(path).name.lower()
    if name in RUNTIME_EXACT:
        return True
    if name.startswith("tokenizer"):
        return True
    if "chat_template" in name:
        return True
    if "preprocessor" in name or name.endswith("processor_config.json"):
        return True
    return False


def sampling_values_present(params):
    return bool(params)


def provenance_plain(params):
    return {key: entry["value"] for key, entry in params.items()}


def merge_found_params(primary, fallback):
    """Keep primary values; fill missing keys from fallback. Never invent keys."""
    merged = dict(primary)
    for key, entry in fallback.items():
        merged.setdefault(key, entry)
    return merged


def readme_params_for_create(readme_blocks):
    """Use README values only when they do not conflict across documented presets."""
    if not readme_blocks:
        return {}
    by_preset = {block["preset"]: block.get("values") or {} for block in readme_blocks}
    if "default" in by_preset and by_preset["default"]:
        return dict(by_preset["default"])
    keys = set()
    for values in by_preset.values():
        keys.update(values)
    agreed = {}
    for key in keys:
        seen = []
        source = None
        for values in by_preset.values():
            if key not in values:
                continue
            seen.append(values[key]["value"])
            source = values[key]
        if seen and all(values_equal(seen[0], item) for item in seen):
            agreed[key] = source
    return agreed


def created_generation_payload(params):
    payload = {}
    for key in SAMPLING_KEYS:
        if key in params:
            payload[key] = params[key]["value"]
    return payload


def collect_sampling(hub, repo, commit, files, local_dir, readme_text):
    gen_raw = None
    local_gen = Path(local_dir) / UPSTREAM_GEN_NAME if local_dir is not None else None
    repo_has_gen = files is None or UPSTREAM_GEN_NAME in file_names(files)
    if repo_has_gen and local_gen is not None and local_gen.is_file():
        gen_raw = local_gen.read_bytes()
    elif repo_has_gen:
        gen_raw = load_generation_config_bytes(hub, repo, commit, files=files)
    else:
        gen_raw = None
    config = parse_generation_config(gen_raw) if gen_raw is not None else None
    params = extract_generation_params(config or {}, repo, commit, UPSTREAM_GEN_NAME) if config else {}
    readme = extract_readme_params(readme_text, repo, commit)
    return gen_raw, config, params, readme


def build_sidecar(
    *,
    repo,
    requested_revision,
    commit,
    classification,
    files_manifest,
    verification,
    upstream,
    downloaded_sampling,
    official_sampling,
    generation_config_differs,
    differences,
    supplements,
    created_generation_config,
):
    preferred = "downloaded"
    preferred_block = downloaded_sampling
    official_repo = (official_sampling or {}).get("repo")
    official_hop = next(
        (hop for hop in (upstream.get("chain") or []) if hop.get("repo") == official_repo),
        None,
    )
    if (not classification["official"] and official_repo and official_hop
            and official_hop.get("official")):
        preferred = "official_upstream"
        preferred_block = official_sampling
    flat_sampling = {}
    preferred_params = (preferred_block or {}).get("generation_config") or {}
    for key, entry in preferred_params.items():
        if isinstance(entry, dict) and "value" in entry:
            flat_sampling[key] = entry["value"]
    sidecar = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "tool": "kestrel-fetch",
        "repo": repo,
        "requested_revision": requested_revision,
        "commit": commit,
        "official": classification["official"],
        "classification": {
            "kind": classification["kind"],
            "reasons": classification["reasons"],
            "base_model": classification["base_model"],
            "base_model_relation": classification["base_model_relation"],
        },
        "files": files_manifest,
        "verification": verification,
        "upstream": {
            "resolved": upstream["resolved"],
            "reason": upstream["reason"],
            "chain": upstream["chain"],
            "official_repo": upstream.get("official_repo"),
            "official_commit": upstream.get("official_commit"),
            "generation_config_path": (
                f"{UPSTREAM_DIR}/{UPSTREAM_GEN_NAME}"
                if official_sampling and official_sampling.get("generation_config_saved")
                else None
            ),
        },
        "sampling": {
            **flat_sampling,
            "packer_preference": preferred,
            "packer_note": (
                "Follow sampling.packer_preference. The flat sampling fields come from "
                "sampling.official only when packer_preference is official_upstream; "
                "otherwise they come from sampling.downloaded. A non-official terminal "
                "is not an official sampling source. README presets are advisory and "
                "marked source=readme."
            ),
            "downloaded": downloaded_sampling,
            "official": official_sampling,
            "preferred": preferred_block,
            "generation_config_differs": generation_config_differs,
            "differences": differences,
            "created_generation_config": created_generation_config,
        },
        "supplements": supplements,
    }
    return sidecar


def fill_missing_runtime_files(hub, dest, local_files, official_info, official_files, chain, log=None):
    """Copy missing small runtime files from the official upstream repo. Never overwrite."""
    dest = Path(dest)
    supplements = []
    local_names = {entry["path"] for entry in local_files}
    sources = []
    if official_info and official_files:
        sources.append((official_info, official_files))

    needed = []
    for info, files in sources:
        for entry in files:
            if not is_runtime_file(entry["path"], entry["size"]):
                continue
            if entry["path"] in local_names:
                continue
            if entry["path"] == UPSTREAM_GEN_NAME:
                # generation_config.json is created separately from traced values.
                continue
            needed.append((info, entry))
            local_names.add(entry["path"])

    for info, entry in needed:
        local = dest_path(dest, entry["path"])
        if local.is_file():
            checked = verify_local_file(local, entry)
            require(checked["ok"], f"existing {entry['path']} does not match upstream: {checked['error']}")
            if log:
                log(f"kept existing {entry['path']} from {info['repo']}@{info['commit']}")
        else:
            if log:
                log(f"filling missing {entry['path']} from {info['repo']}@{info['commit']}")
            hub.download_file(info["repo"], info["commit"], entry, dest, log=log)
            checked = verify_local_file(local, entry)
            require(checked["ok"], f"supplement verify failed for {entry['path']}: {checked['error']}")
        supplements.append({
            "path": entry["path"],
            "size": checked["size"],
            "sha256": checked["sha256"],
            "storage": entry["storage"],
            "lfs_oid": entry["lfs_oid"],
            "git_oid": checked.get("git_oid") or entry["git_oid"],
            "repo": info["repo"],
            "commit": info["commit"],
            "file": entry["path"],
            "action": "copied_from_upstream",
            "verified": True,
        })
    return supplements


def ensure_generation_config(
    dest,
    downloaded_cfg,
    downloaded_params,
    downloaded_readme,
    official_sampling,
    log=None,
    previous=None,
    repo_shipped=True,
):
    """Create generation_config.json only when the downloaded repo did not ship one.

    Existing files are never overwritten. Values are copied only from traced sources.
    """
    dest = Path(dest)
    path = dest / UPSTREAM_GEN_NAME
    official_params = (official_sampling or {}).get("generation_config") or {}
    official_readme = (official_sampling or {}).get("readme") or []
    record = {
        "written": False,
        "reason": None,
        "sha256": None,
        "values": {},
        "kept_existing": path.is_file(),
    }
    if path.is_file():
        previous = previous or {}
        if not repo_shipped and previous.get("written"):
            current = sha256_file(path)
            require(current == previous.get("sha256"),
                    "previously created generation_config.json changed")
            record.update({
                "written": True,
                "reason": "previously created generation_config.json kept",
                "sha256": current,
                "values": previous.get("values") or {},
                "kept_existing": True,
                "file": UPSTREAM_GEN_NAME,
            })
        elif downloaded_cfg is not None and not sampling_values_present(downloaded_params):
            record["reason"] = "existing generation_config.json lacks sampling values; left unchanged"
        else:
            record["reason"] = "existing generation_config.json kept"
        if log and record["reason"]:
            log(record["reason"])
        return record

    found = {}
    if official_params:
        found = dict(official_params)
    if downloaded_params:
        found = merge_found_params(downloaded_params, found)
    if not found:
        found = merge_found_params(
            readme_params_for_create(official_readme),
            readme_params_for_create(downloaded_readme),
        )
    else:
        found = merge_found_params(found, readme_params_for_create(official_readme))
        found = merge_found_params(found, readme_params_for_create(downloaded_readme))

    payload = created_generation_payload(found)
    if not payload:
        record["reason"] = "no generation_config.json and no traced sampling values found"
        if log:
            log(record["reason"])
        return record

    atomic_write_text(path, encode_json(payload))
    record.update({
        "written": True,
        "reason": "created from traced upstream or model-card values",
        "sha256": sha256_file(path),
        "values": found,
        "kept_existing": False,
        "file": UPSTREAM_GEN_NAME,
    })
    if log:
        log(f"created {UPSTREAM_GEN_NAME} from traced sources")
    return record


def download_repo(
    hub,
    repo,
    dest,
    revision=None,
    with_upstream_weights=False,
    log=None,
):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    previous_sidecar = None
    previous_path = dest / SIDECAR_NAME
    if previous_path.is_file():
        try:
            previous_sidecar = json.loads(previous_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous_sidecar = None
    info = hub.model_info(repo, revision)
    files = hub.list_files(info["repo"], info["commit"])
    card, readme_text = load_card(hub, info, files)
    classification = classify_repo(info["repo"], card, files, info.get("tags"))
    if log:
        log(f"repo {info['repo']} commit {info['commit']} official={classification['official']}")

    manifest = []
    for entry in files:
        hub.download_file(info["repo"], info["commit"], entry, dest, log=log)
        local = dest_path(dest, entry["path"])
        checked = verify_local_file(local, entry)
        require(checked["ok"], f"post-download verify failed for {entry['path']}: {checked['error']}")
        manifest.append({
            "path": entry["path"],
            "size": checked["size"],
            "sha256": checked["sha256"],
            "storage": entry["storage"],
            "lfs_oid": entry["lfs_oid"],
            "git_oid": checked.get("git_oid") or entry["git_oid"],
            "verified": True,
        })

    downloaded_raw, downloaded_cfg, downloaded_params, downloaded_readme = collect_sampling(
        hub, info["repo"], info["commit"], files, dest, readme_text)
    downloaded_sampling = {
        "repo": info["repo"],
        "commit": info["commit"],
        "generation_config": downloaded_params,
        "generation_config_present": downloaded_cfg is not None,
        "readme": downloaded_readme,
    }

    upstream = walk_upstream(hub, info["repo"], info["commit"], card, classification)
    official_sampling = None
    differences = []
    differs = False
    official_raw = None

    official_repo = upstream.get("official_repo")
    official_commit = upstream.get("official_commit")
    official_files = files
    official_info = info
    official_hop = next(
        (hop for hop in (upstream.get("chain") or []) if hop.get("repo") == official_repo),
        None,
    )
    use_official_upstream = bool(
        official_repo and official_commit and official_hop and official_hop.get("official")
    )
    if classification["official"]:
        official_sampling = {
            **downloaded_sampling,
            "generation_config_saved": False,
        }
        official_raw = downloaded_raw
    elif use_official_upstream:
        off_info = hub.model_info(official_repo, official_commit)
        off_files = hub.list_files(off_info["repo"], off_info["commit"])
        _, off_readme = load_card(hub, off_info, off_files)
        official_raw = load_generation_config_bytes(hub, off_info["repo"], off_info["commit"], files=off_files)
        official_cfg = parse_generation_config(official_raw) if official_raw is not None else None
        official_params = extract_generation_params(
            official_cfg or {}, off_info["repo"], off_info["commit"],
            f"{UPSTREAM_DIR}/{UPSTREAM_GEN_NAME}") if official_cfg else {}
        official_readme = extract_readme_params(off_readme, off_info["repo"], off_info["commit"])
        saved = False
        if official_raw is not None:
            atomic_write_bytes(dest / UPSTREAM_DIR / UPSTREAM_GEN_NAME, official_raw)
            saved = True
        official_sampling = {
            "repo": off_info["repo"],
            "commit": off_info["commit"],
            "generation_config": official_params,
            "generation_config_present": official_cfg is not None,
            "generation_config_saved": saved,
            "readme": official_readme,
        }
        if downloaded_cfg is None:
            differences = []
            differs = False
        else:
            differences = diff_generation_params(downloaded_params, official_params)
            differs = bool(differences)
        if with_upstream_weights:
            up_dir = dest / UPSTREAM_DIR / "weights"
            if log:
                log(f"downloading upstream weights for {off_info['repo']}@{off_info['commit']}")
            for entry in off_files:
                hub.download_file(off_info["repo"], off_info["commit"], entry, up_dir, log=log)
        official_files = off_files
        official_info = off_info
    else:
        official_sampling = {
            "repo": None,
            "commit": None,
            "generation_config": {},
            "generation_config_present": False,
            "generation_config_saved": False,
            "readme": [],
        }
        official_files = []
        official_info = None

    if classification["official"] and downloaded_raw is not None:
        atomic_write_bytes(dest / UPSTREAM_DIR / UPSTREAM_GEN_NAME, downloaded_raw)
        official_sampling["generation_config_saved"] = True

    supplements = fill_missing_runtime_files(
        hub, dest, files, official_info, official_files, upstream.get("chain") or [], log=log)
    previous_created = ((previous_sidecar or {}).get("sampling") or {}).get("created_generation_config")
    created_generation_config = ensure_generation_config(
        dest,
        downloaded_cfg,
        downloaded_params,
        downloaded_readme,
        official_sampling,
        log=log,
        previous=previous_created,
        repo_shipped=UPSTREAM_GEN_NAME in file_names(files),
    )
    sidecar = build_sidecar(
        repo=info["repo"],
        requested_revision=revision,
        commit=info["commit"],
        classification=classification,
        files_manifest=manifest,
        verification={
            "ok": True,
            "method": "download",
            "failed": [],
            "files_ok": len(manifest),
        },
        upstream=upstream,
        downloaded_sampling=downloaded_sampling,
        official_sampling=official_sampling,
        generation_config_differs=differs,
        differences=differences,
        supplements=supplements,
        created_generation_config=created_generation_config,
    )
    atomic_write_text(dest / SIDECAR_NAME, encode_json(sidecar))
    if log:
        if not classification["official"] and not upstream["resolved"]:
            log(f"upstream chain unresolved: {upstream['reason']}")
        if differs:
            log("downloaded generation_config differs from official upstream")
        log(f"wrote {SIDECAR_NAME}")
    return sidecar


def verify_dir(dest, log=None):
    dest = Path(dest)
    sidecar_path = dest / SIDECAR_NAME
    require(sidecar_path.is_file(), f"missing {SIDECAR_NAME} in target dir")
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FetchError(f"invalid {SIDECAR_NAME}: {exc}") from None
    require(sidecar.get("schema") == SCHEMA_NAME, f"{SIDECAR_NAME} schema mismatch")
    require(sidecar.get("schema_version") == SCHEMA_VERSION,
            f"unsupported schema_version {sidecar.get('schema_version')}")
    failed = []
    files_ok = 0
    for entry in sidecar.get("files") or []:
        path = dest_path(dest, entry["path"])
        probe = {
            "path": entry["path"],
            "size": entry["size"],
            "storage": entry["storage"],
            "lfs_oid": entry.get("lfs_oid") or entry.get("sha256"),
            "git_oid": entry.get("git_oid"),
        }
        checked = verify_local_file(path, probe)
        if not checked["ok"]:
            failed.append({"path": entry["path"], "error": checked["error"]})
            if log:
                log(f"FAIL {entry['path']}: {checked['error']}")
            continue
        if checked["sha256"] != entry.get("sha256"):
            failed.append({"path": entry["path"], "error": "sha256 drifted from manifest"})
            if log:
                log(f"FAIL {entry['path']}: sha256 drifted from manifest")
            continue
        files_ok += 1
        if log:
            log(f"ok {entry['path']}")
    for entry in sidecar.get("supplements") or []:
        path = dest_path(dest, entry["path"])
        if not path.is_file():
            failed.append({"path": entry["path"], "error": "missing supplement"})
            if log:
                log(f"FAIL {entry['path']}: missing supplement")
            continue
        sha256 = sha256_file(path)
        size = path.stat().st_size
        if size != entry.get("size") or sha256 != entry.get("sha256"):
            failed.append({"path": entry["path"], "error": "supplement hash or size mismatch"})
            if log:
                log(f"FAIL {entry['path']}: supplement hash or size mismatch")
            continue
        files_ok += 1
        if log:
            log(f"ok {entry['path']}")
    created = ((sidecar.get("sampling") or {}).get("created_generation_config") or {})
    if created.get("written"):
        path = dest / UPSTREAM_GEN_NAME
        if not path.is_file():
            failed.append({"path": UPSTREAM_GEN_NAME, "error": "created generation_config.json missing"})
        else:
            sha256 = sha256_file(path)
            if sha256 != created.get("sha256"):
                failed.append({"path": UPSTREAM_GEN_NAME, "error": "created generation_config.json hash mismatch"})
            else:
                files_ok += 1
    sidecar["verification"] = {
        "ok": not failed,
        "method": "offline",
        "failed": failed,
        "files_ok": files_ok,
    }
    atomic_write_text(sidecar_path, encode_json(sidecar))
    if failed:
        raise FetchError(f"offline verify failed for {len(failed)} file(s)")
    return sidecar


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser("download", help="download a Hugging Face repo and write kestrel-source.json")
    download.add_argument("--repo", required=True, help="Hugging Face repo id ORG/NAME")
    download.add_argument("--dir", required=True, type=Path, help="target directory")
    download.add_argument("--revision", default=None, help="branch, tag, or commit; default is the repo default")
    download.add_argument("--with-upstream-weights", action="store_true",
                          help="also download the official upstream weight files")
    download.add_argument("--endpoint", default=None, help="override HF_ENDPOINT")

    verify = sub.add_parser("verify", help="re-check an existing directory against kestrel-source.json")
    verify.add_argument("--dir", required=True, type=Path, help="directory that already contains the sidecar")
    return parser


def main(argv=None, hub=None, log=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    logger = log or (lambda message: print(message, file=sys.stderr))
    token = hf_token()
    try:
        if args.command == "download":
            client = hub or HuggingFaceHub(endpoint=args.endpoint, token=token)
            sidecar = download_repo(
                client,
                args.repo,
                args.dir,
                revision=args.revision,
                with_upstream_weights=args.with_upstream_weights,
                log=lambda message: logger(redact(message, token)),
            )
            print(encode_json({
                "repo": sidecar["repo"],
                "commit": sidecar["commit"],
                "official": sidecar["official"],
                "upstream_resolved": sidecar["upstream"]["resolved"],
                "sidecar": SIDECAR_NAME,
            }), end="")
            return 0
        sidecar = verify_dir(args.dir, log=lambda message: logger(redact(message, token)))
        print(encode_json({
            "ok": sidecar["verification"]["ok"],
            "files_ok": sidecar["verification"]["files_ok"],
            "commit": sidecar.get("commit"),
        }), end="")
        return 0
    except FetchError as exc:
        print(redact(str(exc), token), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
