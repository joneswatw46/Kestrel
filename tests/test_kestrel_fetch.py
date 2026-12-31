"""CPU tests for tools/kestrel-fetch. Hugging Face is mocked; no network."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kestrel_fetch as kf  # noqa: E402


OFFICIAL_SHA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
FINETUNE_SHA = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
QUANT_SHA = "cccccccccccccccccccccccccccccccccccccccc"
BARE_SHA = "dddddddddddddddddddddddddddddddddddddddd"
MERGE_SHA = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
OTHER_SHA = "ffffffffffffffffffffffffffffffffffffffff"
NVFP4_SHA = "1111111111111111111111111111111111111111"
INDENT_SHA = "2222222222222222222222222222222222222222"
TOKEN = "hf_test_token_do_not_log"
CDN_AUTH = []


def git_blob(data: bytes) -> str:
    digest = hashlib.sha1()
    digest.update(b"blob %d\0" % len(data))
    digest.update(data)
    return digest.hexdigest()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeHub:
    def __init__(self):
        self.repos = {}
        self.aliases = {}
        self.range_hits = []
        self.auth_headers = []
        self.corrupt = set()
        self.redirect_lfs = False
        self.double_redirect = False
        self.paginate = ""
        self.cdn_base = ""

    def resolve(self, repo):
        return self.aliases.get(repo, repo)

    def add_alias(self, alias, canonical):
        self.aliases[alias] = canonical

    def add_repo(self, repo, sha, files, card=None, tags=None):
        stored = {}
        for path, payload in files.items():
            data = payload if isinstance(payload, bytes) else payload.encode("utf-8")
            stored[path] = data
        self.repos[repo] = {
            "sha": sha,
            "files": stored,
            "card": card or {},
            "tags": tags or [],
        }

    def info(self, repo):
        repo = self.resolve(repo)
        item = self.repos[repo]
        return {
            "id": repo,
            "sha": item["sha"],
            "cardData": item["card"],
            "tags": item["tags"],
        }

    def tree(self, repo):
        repo = self.resolve(repo)
        item = self.repos[repo]
        listing = []
        for path, data in sorted(item["files"].items()):
            if path.endswith(".safetensors") or path.endswith(".gguf") or len(data) > 64:
                listing.append({
                    "type": "file",
                    "path": path,
                    "oid": git_blob(b"pointer"),
                    "size": 120,
                    "lfs": {"oid": sha256(data), "size": len(data), "pointerSize": 120},
                })
            else:
                listing.append({
                    "type": "file",
                    "path": path,
                    "oid": git_blob(data),
                    "size": len(data),
                })
        return listing


HUB = FakeHub()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _auth(self):
        header = self.headers.get("Authorization") or ""
        HUB.auth_headers.append(header)
        return header

    def _send(self, code, body, content_type="application/json", extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._auth()
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path.startswith("/api/models/"):
            rest = path[len("/api/models/"):]
            if "/tree/" in rest:
                repo, _, commit = rest.partition("/tree/")
                repo = HUB.resolve(repo)
                if repo not in HUB.repos or HUB.repos[repo]["sha"] != commit:
                    self._send(404, json.dumps({"error": "not found"}))
                    return
                listing = HUB.tree(repo)
                if HUB.paginate == repo:
                    cursor = parse_qs(parsed.query).get("cursor", [""])[0]
                    if cursor != "2":
                        self._send(
                            200,
                            json.dumps(listing[:1]),
                            extra={"Link": '<?recursive=true&cursor=2>; rel="next"'},
                        )
                        return
                    self._send(200, json.dumps(listing[1:]))
                    return
                self._send(200, json.dumps(listing))
                return
            if "/revision/" in rest:
                repo, _, rev = rest.partition("/revision/")
                repo = HUB.resolve(repo)
                if repo not in HUB.repos:
                    self._send(404, json.dumps({"error": "not found"}))
                    return
                self._send(200, json.dumps(HUB.info(repo)))
                return
            repo = HUB.resolve(rest)
            if repo not in HUB.repos:
                self._send(404, json.dumps({"error": "not found"}))
                return
            self._send(200, json.dumps(HUB.info(repo)))
            return
        if path.startswith("/linked-hop/"):
            parts = path.lstrip("/").split("/")
            repo = HUB.resolve(parts[1] + "/" + parts[2])
            rel = "/".join(parts[3:])
            data = HUB.repos[repo]["files"][rel]
            location = f"{HUB.cdn_base}/cdn/{repo}/{rel}"
            self.send_response(302)
            self.send_header("Location", location)
            self.send_header("ETag", '"' + ("cd" * 32) + '"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if "/resolve/" in path:
            # /org/name/resolve/sha/file
            parts = path.lstrip("/").split("/")
            if len(parts) < 5 or parts[2] != "resolve":
                self._send(404, "bad resolve")
                return
            repo = HUB.resolve(parts[0] + "/" + parts[1])
            commit = parts[3]
            rel = "/".join(parts[4:])
            if repo not in HUB.repos or HUB.repos[repo]["sha"] != commit:
                self._send(404, "missing")
                return
            data = HUB.repos[repo]["files"].get(rel)
            if data is None:
                self._send(404, "missing file")
                return
            if HUB.double_redirect and (rel.endswith(".safetensors") or rel.endswith(".gguf") or len(data) > 64):
                location = f"/linked-hop/{repo}/{rel}"
                self.send_response(302)
                self.send_header("Location", location)
                self.send_header("X-Linked-Etag", '"' + sha256(data) + '"')
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if HUB.redirect_lfs and (rel.endswith(".safetensors") or rel.endswith(".gguf") or len(data) > 64):
                location = f"{HUB.cdn_base}/cdn/{repo}/{rel}"
                self.send_response(302)
                self.send_header("Location", location)
                self.send_header("X-Linked-Etag", '"' + sha256(data) + '"')
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if (repo, rel) in HUB.corrupt:
                data = data + b"corrupt"
            rng = self.headers.get("Range")
            extra = {}
            if rel.endswith(".safetensors") or rel.endswith(".gguf") or len(HUB.repos[repo]["files"][rel]) > 64:
                extra["ETag"] = '"' + sha256(HUB.repos[repo]["files"][rel]) + '"'
            else:
                extra["ETag"] = '"' + git_blob(HUB.repos[repo]["files"][rel]) + '"'
            if rng and rng.startswith("bytes="):
                start = int(rng.split("=", 1)[1].split("-", 1)[0] or "0")
                HUB.range_hits.append((repo, rel, start))
                chunk = data[start:]
                extra["Content-Range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
                self.send_response(206)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(chunk)))
                for key, value in extra.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(chunk)
                return
            self._send(200, data, "application/octet-stream", extra)
            return
        self._send(404, "no")


class CdnHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        auth = self.headers.get("Authorization") or ""
        CDN_AUTH.append(auth)
        if auth:
            body = b"cdn rejected authorization"
            self.send_response(403)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        # /cdn/org/name/file
        parts = path.lstrip("/").split("/", 3)
        if len(parts) < 4 or parts[0] != "cdn":
            self.send_response(404)
            self.end_headers()
            return
        repo = parts[1] + "/" + parts[2]
        rel = parts[3]
        data = HUB.repos.get(repo, {}).get("files", {}).get(rel)
        if data is None:
            self.send_response(404)
            self.end_headers()
            return
        # CDN ETag is intentionally not the LFS oid.
        fake = "ab" * 32
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("ETag", '"' + fake + '"')
        self.end_headers()
        self.wfile.write(data)


class FetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        host, port = cls.server.server_address
        cls.endpoint = f"http://{host}:{port}"
        cls.cdn = ThreadingHTTPServer(("127.0.0.1", 0), CdnHandler)
        cls.cdn_thread = threading.Thread(target=cls.cdn.serve_forever, daemon=True)
        cls.cdn_thread.start()
        cdn_host, cdn_port = cls.cdn.server_address
        cls.cdn_base = f"http://{cdn_host}:{cdn_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.cdn.shutdown()
        cls.cdn.server_close()

    def setUp(self):
        HUB.repos.clear()
        HUB.aliases.clear()
        HUB.range_hits.clear()
        HUB.auth_headers.clear()
        HUB.corrupt.clear()
        HUB.redirect_lfs = False
        HUB.double_redirect = False
        HUB.paginate = ""
        HUB.cdn_base = self.cdn_base
        CDN_AUTH.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "model"
        os.environ["HF_TOKEN"] = TOKEN
        self._seed()

    def tearDown(self):
        self.tmp.cleanup()
        os.environ.pop("HF_TOKEN", None)

    def hub(self):
        return kf.HuggingFaceHub(endpoint=self.endpoint, token=TOKEN)

    def download(self, repo, **kwargs):
        logs = []
        sidecar = kf.download_repo(self.hub(), repo, self.dir, log=logs.append, **kwargs)
        return sidecar, logs

    def _seed(self):
        official_files = {
            "config.json": json.dumps({"model_type": "demo"}),
            "generation_config.json": json.dumps({
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "eos_token_id": 2,
            }),
            "tokenizer.json": json.dumps({"version": "1.0", "model": {"type": "BPE"}}),
            "tokenizer_config.json": json.dumps({"chat_template": "{{ messages }}"}),
            "preprocessor_config.json": json.dumps({"do_resize": True}),
            "README.md": (
                "---\nlicense: apache-2.0\n---\n"
                "# Demo\n"
                "## Recommended sampling\n"
                "temperature=0.6, top_p=0.95, top_k=20\n"
                "## Thinking mode\n"
                "Thinking: temperature=0.6, top_p=0.95, top_k=20, min_p=0\n"
                "## Non-thinking mode\n"
                "Non-thinking: temperature=0.7, top_p=0.8, top_k=20, min_p=0\n"
            ),
            "model.safetensors": b"OFFICIAL-WEIGHTS-" + b"x" * 80,
        }
        HUB.add_repo("acme/Official-7B", OFFICIAL_SHA, official_files, card={"license": "apache-2.0"})
        HUB.add_repo(
            "lab/Official-7B-SFT",
            FINETUNE_SHA,
            {
                "config.json": json.dumps({"model_type": "demo"}),
                "generation_config.json": json.dumps({
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "top_k": 20,
                }),
                "README.md": (
                    "---\nbase_model: acme/Official-7B\nbase_model_relation: finetune\n---\n"
                    "# SFT\n"
                ),
                "model.safetensors": b"SFT-WEIGHTS-" + b"y" * 80,
            },
            card={"base_model": "acme/Official-7B", "base_model_relation": "finetune"},
        )
        HUB.add_repo(
            "quant/Official-7B-GGUF",
            QUANT_SHA,
            {
                "README.md": (
                    "---\nbase_model: lab/Official-7B-SFT\n"
                    "base_model_relation: quantized\n---\n# GGUF quant\n"
                ),
                "model.gguf": b"GGUF-WEIGHTS-" + b"z" * 80,
            },
            card={"base_model": "lab/Official-7B-SFT", "base_model_relation": "quantized"},
            tags=["gguf"],
        )
        HUB.add_repo(
            "solo/No-Base",
            BARE_SHA,
            {
                "README.md": "# mystery gguf\n",
                "model.gguf": b"BARE-GGUF-" + b"q" * 80,
            },
            tags=["gguf"],
        )
        HUB.add_repo(
            "meta/Official-NVFP4",
            NVFP4_SHA,
            {
                "config.json": json.dumps({"model_type": "demo"}),
                "generation_config.json": json.dumps({"temperature": 0.6, "top_p": 0.95}),
                "README.md": "# official nvfp4\n",
                "model.safetensors": b"NVFP4-WEIGHTS-" + b"n" * 80,
            },
            tags=["nvfp4"],
        )
        HUB.add_repo(
            "acme/Official-Other",
            OTHER_SHA,
            {
                "config.json": json.dumps({"model_type": "other"}),
                "generation_config.json": json.dumps({"temperature": 0.2}),
                "tokenizer.json": json.dumps({"other": True}),
                "README.md": "# other official\n",
                "model.safetensors": b"OTHER-WEIGHTS-" + b"o" * 80,
            },
        )
        HUB.add_repo(
            "merge/Two-Parents",
            MERGE_SHA,
            {
                "README.md": (
                    "---\nbase_model:\n  - acme/Official-7B\n  - acme/Official-Other\n"
                    "base_model_relation: merge\n---\n# merge\n"
                ),
                "model.safetensors": b"MERGE-WEIGHTS-" + b"m" * 80,
            },
            card={
                "base_model": ["acme/Official-7B", "acme/Official-Other"],
                "base_model_relation": "merge",
            },
        )
        HUB.add_repo(
            "lab/SFT-A",
            "3333333333333333333333333333333333333333",
            {
                "README.md": "---\nbase_model: acme/Official-7B\nbase_model_relation: finetune\n---\n# a\n",
                "model.safetensors": b"SFT-A-" + b"a" * 80,
            },
            card={"base_model": "acme/Official-7B", "base_model_relation": "finetune"},
        )
        HUB.add_repo(
            "lab/SFT-B",
            "4444444444444444444444444444444444444444",
            {
                "README.md": "---\nbase_model: acme/Official-7B\nbase_model_relation: finetune\n---\n# b\n",
                "model.safetensors": b"SFT-B-" + b"b" * 80,
            },
            card={"base_model": "acme/Official-7B", "base_model_relation": "finetune"},
        )
        HUB.add_repo(
            "lab/Shared-Mid",
            "9999999999999999999999999999999999999999",
            {
                "README.md": "---\nbase_model: acme/Official-7B\nbase_model_relation: finetune\n---\n# mid\n",
                "model.safetensors": b"MID-" + b"m" * 80,
            },
            card={"base_model": "acme/Official-7B", "base_model_relation": "finetune"},
        )
        HUB.add_repo(
            "lab/Mid-A",
            "1212121212121212121212121212121212121212",
            {
                "README.md": "---\nbase_model: lab/Shared-Mid\nbase_model_relation: finetune\n---\n# mida\n",
                "model.safetensors": b"MIDA-" + b"a" * 80,
            },
            card={"base_model": "lab/Shared-Mid", "base_model_relation": "finetune"},
        )
        HUB.add_repo(
            "lab/Mid-B",
            "3434343434343434343434343434343434343434",
            {
                "README.md": "---\nbase_model: lab/Shared-Mid\nbase_model_relation: finetune\n---\n# midb\n",
                "model.safetensors": b"MIDB-" + b"b" * 80,
            },
            card={"base_model": "lab/Shared-Mid", "base_model_relation": "finetune"},
        )
        HUB.add_repo(
            "merge/Shared-Mid",
            "5656565656565656565656565656565656565656",
            {
                "README.md": (
                    "---\nbase_model:\n  - lab/Mid-A\n  - lab/Mid-B\n"
                    "base_model_relation: merge\n---\n# shared mid\n"
                ),
                "model.safetensors": b"SHAREDMID-" + b"s" * 80,
            },
            card={"base_model": ["lab/Mid-A", "lab/Mid-B"], "base_model_relation": "merge"},
        )
        HUB.add_repo(
            "merge/Shared-Ancestor",
            "5555555555555555555555555555555555555555",
            {
                "README.md": (
                    "---\nbase_model:\n  - lab/SFT-A\n  - lab/SFT-B\n"
                    "base_model_relation: merge\n---\n# shared\n"
                ),
                "model.safetensors": b"SHARED-" + b"s" * 80,
            },
            card={"base_model": ["lab/SFT-A", "lab/SFT-B"], "base_model_relation": "merge"},
        )
        HUB.add_repo(
            "merge/Near-Official",
            "9090909090909090909090909090909090909090",
            {
                "README.md": (
                    "---\nbase_model:\n  - lab/Official-7B-SFT\n  - acme/Official-Other\n"
                    "base_model_relation: merge\n---\n# near official\n"
                ),
                "model.safetensors": b"NEAR-" + b"n" * 80,
            },
            card={
                "base_model": ["lab/Official-7B-SFT", "acme/Official-Other"],
                "base_model_relation": "merge",
            },
        )
        HUB.add_repo(
            "merge/Cycle-And-Official",
            "7878787878787878787878787878787878787878",
            {
                "README.md": (
                    "---\nbase_model:\n  - cycle/Repo-A\n  - acme/Official-7B\n"
                    "base_model_relation: merge\n---\n# cycle and official\n"
                ),
                "model.safetensors": b"CYCLEOFF-" + b"c" * 80,
            },
            card={
                "base_model": ["cycle/Repo-A", "acme/Official-7B"],
                "base_model_relation": "merge",
            },
        )
        HUB.add_repo(
            "merge/Partial-Parents",
            "6666666666666666666666666666666666666666",
            {
                "README.md": (
                    "---\nbase_model:\n  - missing/Does-Not-Exist\n  - acme/Official-7B\n"
                    "base_model_relation: merge\n---\n# partial merge\n"
                ),
                "model.safetensors": b"PARTIAL-" + b"p" * 80,
            },
            card={
                "base_model": ["missing/Does-Not-Exist", "acme/Official-7B"],
                "base_model_relation": "merge",
            },
        )
        HUB.add_repo(
            "cycle/Repo-A",
            "7777777777777777777777777777777777777777",
            {
                "README.md": "---\nbase_model: cycle/Repo-B\nbase_model_relation: finetune\n---\n# a\n",
                "model.safetensors": b"CYCLE-A-" + b"c" * 80,
            },
            card={"base_model": "cycle/Repo-B", "base_model_relation": "finetune"},
        )
        HUB.add_repo(
            "cycle/Repo-B",
            "8888888888888888888888888888888888888888",
            {
                "README.md": "---\nbase_model: cycle/Repo-A\nbase_model_relation: finetune\n---\n# b\n",
                "model.safetensors": b"CYCLE-B-" + b"d" * 80,
            },
            card={"base_model": "cycle/Repo-A", "base_model_relation": "finetune"},
        )
        HUB.add_repo(
            "lab/Indented-Base",
            INDENT_SHA,
            {
                "README.md": (
                    "---\nbase_model:\n  - acme/Official-7B\n"
                    "base_model_relation: quantized\n---\n# indented\n"
                ),
                "model.gguf": b"INDENT-GGUF-" + b"i" * 80,
            },
            tags=["gguf"],
        )

    def test_hash_mismatch_fails_and_leaves_no_final_file(self):
        HUB.corrupt.add(("acme/Official-7B", "model.safetensors"))
        with self.assertRaises(kf.FetchError) as raised:
            self.download("acme/Official-7B")
        self.assertIn("verification failed", str(raised.exception))
        self.assertFalse((self.dir / "model.safetensors").exists())
        self.assertFalse((self.dir / "model.safetensors.kestrel-partial").exists())
        self.assertFalse((self.dir / kf.SIDECAR_NAME).exists())

    def test_resume_uses_range_and_finishes(self):
        self.dir.mkdir(parents=True)
        partial = self.dir / "model.safetensors.kestrel-partial"
        payload = HUB.repos["acme/Official-7B"]["files"]["model.safetensors"]
        partial.write_bytes(payload[:10])
        sidecar, _ = self.download("acme/Official-7B")
        self.assertTrue(sidecar["verification"]["ok"])
        self.assertEqual((self.dir / "model.safetensors").read_bytes(), payload)
        self.assertTrue(any(hit[1] == "model.safetensors" and hit[2] == 10 for hit in HUB.range_hits))
        self.assertFalse(partial.exists())

    def test_upstream_chain_quantized_finetune_official(self):
        sidecar, logs = self.download("quant/Official-7B-GGUF")
        chain = sidecar["upstream"]["chain"]
        self.assertEqual([hop["repo"] for hop in chain], [
            "quant/Official-7B-GGUF",
            "lab/Official-7B-SFT",
            "acme/Official-7B",
        ])
        self.assertEqual(chain[1]["relation"], "quantized")
        self.assertEqual(chain[2]["relation"], "finetune")
        self.assertTrue(sidecar["upstream"]["resolved"])
        self.assertEqual(sidecar["upstream"]["official_repo"], "acme/Official-7B")
        self.assertFalse(sidecar["official"])
        self.assertEqual(sidecar["sampling"]["packer_preference"], "official_upstream")
        self.assertEqual(sidecar["sampling"]["temperature"], 0.6)
        self.assertEqual(sidecar["sampling"]["top_p"], 0.95)
        official = sidecar["sampling"]["official"]["generation_config"]
        self.assertEqual(official["temperature"]["value"], 0.6)
        self.assertEqual(official["temperature"]["repo"], "acme/Official-7B")
        self.assertTrue((self.dir / "upstream" / "generation_config.json").is_file())
        self.assertFalse((self.dir / "upstream" / "weights").exists())
        joined = "\n".join(logs)
        self.assertNotIn(TOKEN, joined)

    def test_missing_base_model_is_explicit(self):
        sidecar, logs = self.download("solo/No-Base")
        self.assertFalse(sidecar["official"])
        self.assertFalse(sidecar["upstream"]["resolved"])
        self.assertEqual(sidecar["upstream"]["reason"], "missing base_model")
        self.assertTrue(any("unresolved" in line for line in logs))

    def test_generation_config_diff_keeps_local_file(self):
        sidecar, _ = self.download("lab/Official-7B-SFT")
        local = json.loads((self.dir / "generation_config.json").read_text(encoding="utf-8"))
        self.assertEqual(local["temperature"], 0.7)
        self.assertTrue(sidecar["sampling"]["generation_config_differs"])
        keys = {item["key"] for item in sidecar["sampling"]["differences"]}
        self.assertIn("temperature", keys)
        self.assertIn("top_p", keys)
        created = sidecar["sampling"]["created_generation_config"]
        self.assertFalse(created["written"])
        self.assertTrue(created["kept_existing"])

    def test_readme_extraction_marks_source_and_quote(self):
        sidecar, _ = self.download("acme/Official-7B")
        readme = sidecar["sampling"]["official"]["readme"]
        presets = {item["preset"]: item for item in readme}
        self.assertIn("thinking", presets)
        self.assertIn("non-thinking", presets)
        self.assertEqual(presets["thinking"]["source"], "readme")
        self.assertIn("temperature=0.6", presets["thinking"]["quote"])
        self.assertEqual(presets["thinking"]["values"]["min_p"]["value"], 0.0)
        self.assertEqual(presets["non-thinking"]["values"]["temperature"]["value"], 0.7)

    def test_missing_param_file_created_from_upstream(self):
        sidecar, _ = self.download("quant/Official-7B-GGUF")
        created_path = self.dir / "generation_config.json"
        self.assertTrue(created_path.is_file())
        payload = json.loads(created_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["temperature"], 0.6)
        self.assertEqual(payload["top_p"], 0.95)
        self.assertEqual(payload["top_k"], 20)
        self.assertNotIn("invented", payload)
        created = sidecar["sampling"]["created_generation_config"]
        self.assertTrue(created["written"])
        self.assertEqual(created["values"]["temperature"]["repo"], "acme/Official-7B")
        self.assertEqual(created["values"]["temperature"]["source"], "generation_config")
        self.assertEqual(created["values"]["temperature"]["commit"], OFFICIAL_SHA)
        self.assertEqual(created["sha256"], sha256(created_path.read_bytes()))
        self.assertFalse(sidecar["sampling"]["downloaded"]["generation_config_present"])
        self.assertEqual(sidecar["sampling"]["downloaded"]["generation_config"], {})
        self.assertFalse(sidecar["sampling"]["generation_config_differs"])
        self.assertIsNone(sidecar["requested_revision"])
        verified = kf.verify_dir(self.dir)
        self.assertTrue(verified["verification"]["ok"])

    def test_missing_runtime_files_filled_from_official(self):
        sidecar, _ = self.download("quant/Official-7B-GGUF")
        self.assertTrue((self.dir / "tokenizer.json").is_file())
        self.assertTrue((self.dir / "tokenizer_config.json").is_file())
        self.assertTrue((self.dir / "config.json").is_file())
        self.assertTrue((self.dir / "preprocessor_config.json").is_file())
        paths = {item["path"]: item for item in sidecar["supplements"]}
        self.assertIn("tokenizer.json", paths)
        self.assertEqual(paths["tokenizer.json"]["repo"], "acme/Official-7B")
        self.assertEqual(paths["tokenizer.json"]["commit"], OFFICIAL_SHA)
        self.assertEqual(
            (self.dir / "tokenizer.json").read_bytes(),
            HUB.repos["acme/Official-7B"]["files"]["tokenizer.json"],
        )
        self.assertFalse((self.dir / "model.safetensors").exists())

    def test_offline_verify_and_token_header(self):
        sidecar, logs = self.download("acme/Official-7B")
        self.assertEqual(sidecar["commit"], OFFICIAL_SHA)
        verified = kf.verify_dir(self.dir)
        self.assertTrue(verified["verification"]["ok"])
        self.assertEqual(verified["verification"]["method"], "offline")
        self.assertTrue(any(header == "Bearer " + TOKEN for header in HUB.auth_headers))
        self.assertFalse(any(TOKEN in line for line in logs))
        (self.dir / "config.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(kf.FetchError):
            kf.verify_dir(self.dir)

    def test_cli_download_and_verify(self):
        rc = kf.main([
            "download", "--repo", "acme/Official-7B", "--dir", str(self.dir),
            "--endpoint", self.endpoint,
        ])
        self.assertEqual(rc, 0)
        rc = kf.main(["verify", "--dir", str(self.dir)])
        self.assertEqual(rc, 0)

    def test_complete_partial_is_verified_without_range(self):
        self.dir.mkdir(parents=True)
        payload = HUB.repos["acme/Official-7B"]["files"]["model.safetensors"]
        partial = self.dir / "model.safetensors.kestrel-partial"
        partial.write_bytes(payload)
        sidecar, _ = self.download("acme/Official-7B")
        self.assertTrue(sidecar["verification"]["ok"])
        self.assertEqual((self.dir / "model.safetensors").read_bytes(), payload)
        self.assertFalse(partial.exists())
        self.assertFalse(any(hit[1] == "model.safetensors" for hit in HUB.range_hits))

    def test_redirect_strips_token_and_ignores_cdn_etag(self):
        HUB.redirect_lfs = True
        sidecar, _ = self.download("acme/Official-7B")
        self.assertTrue(sidecar["verification"]["ok"])
        self.assertTrue(CDN_AUTH)
        self.assertTrue(all(header == "" for header in CDN_AUTH))
        self.assertTrue((self.dir / "model.safetensors").is_file())

    def test_merge_walks_later_parents_and_shared_ancestor(self):
        sidecar, _ = self.download("merge/Two-Parents")
        repos = [hop["repo"] for hop in sidecar["upstream"]["chain"]]
        self.assertIn("acme/Official-7B", repos)
        self.assertIn("acme/Official-Other", repos)
        self.assertTrue(sidecar["upstream"]["resolved"])
        self.assertNotEqual(sidecar["upstream"]["reason"], "cycle at acme/Official-7B")
        self.dir = Path(self.tmp.name) / "shared"
        shared, _ = self.download("merge/Shared-Ancestor")
        shared_repos = [hop["repo"] for hop in shared["upstream"]["chain"]]
        self.assertIn("lab/SFT-A", shared_repos)
        self.assertIn("lab/SFT-B", shared_repos)
        self.assertIn("acme/Official-7B", shared_repos)
        self.assertTrue(shared["upstream"]["resolved"])
        self.assertEqual(shared["upstream"]["official_repo"], "acme/Official-7B")
        self.dir = Path(self.tmp.name) / "shared-mid"
        mid, _ = self.download("merge/Shared-Mid")
        mid_repos = [hop["repo"] for hop in mid["upstream"]["chain"]]
        self.assertIn("lab/Shared-Mid", mid_repos)
        self.assertIn("acme/Official-7B", mid_repos)
        self.assertTrue(mid["upstream"]["resolved"])
        self.assertIsNone(mid["upstream"]["reason"])
        self.assertEqual(mid["upstream"]["official_repo"], "acme/Official-7B")
        self.assertEqual(mid["sampling"]["packer_preference"], "official_upstream")

    def test_failed_merge_parent_is_not_reported_resolved(self):
        sidecar, _ = self.download("merge/Partial-Parents")
        self.assertEqual(sidecar["upstream"]["official_repo"], "acme/Official-7B")
        self.assertFalse(sidecar["upstream"]["resolved"])
        self.assertIn("missing/Does-Not-Exist", sidecar["upstream"]["reason"])

    def test_cycle_is_not_reported_resolved(self):
        sidecar, _ = self.download("cycle/Repo-A")
        self.assertFalse(sidecar["upstream"]["resolved"])
        self.assertIn("cycle at", sidecar["upstream"]["reason"])
        self.assertIsNone(sidecar["upstream"]["official_repo"])

    def test_cyclic_merge_branch_is_not_reported_resolved(self):
        sidecar, _ = self.download("merge/Cycle-And-Official")
        self.assertEqual(sidecar["upstream"]["official_repo"], "acme/Official-7B")
        self.assertFalse(sidecar["upstream"]["resolved"])
        self.assertIn("cycle at", sidecar["upstream"]["reason"])

    def test_renamed_base_model_cycle_is_not_reported_resolved(self):
        HUB.add_repo(
            "new/Cycle-A",
            "1212121212121212121212121212121212121212",
            {
                "README.md": "---\nbase_model: cycle/Repo-B\nbase_model_relation: finetune\n---\n# renamed a\n",
                "model.safetensors": b"RENAME-A-" + b"r" * 80,
            },
            card={"base_model": "cycle/Repo-B", "base_model_relation": "finetune"},
        )
        HUB.add_alias("old/Cycle-A", "new/Cycle-A")
        HUB.repos["cycle/Repo-B"]["card"] = {
            "base_model": "old/Cycle-A",
            "base_model_relation": "finetune",
        }
        HUB.repos["cycle/Repo-B"]["files"]["README.md"] = (
            b"---\nbase_model: old/Cycle-A\nbase_model_relation: finetune\n---\n# b\n"
        )
        HUB.add_repo(
            "merge/Renamed-Cycle",
            "3434343434343434343434343434343434343434",
            {
                "README.md": (
                    "---\nbase_model:\n  - old/Cycle-A\n  - acme/Official-7B\n"
                    "base_model_relation: merge\n---\n# renamed cycle and official\n"
                ),
                "model.safetensors": b"RENAMECYC-" + b"r" * 80,
            },
            card={
                "base_model": ["old/Cycle-A", "acme/Official-7B"],
                "base_model_relation": "merge",
            },
        )
        sidecar, _ = self.download("merge/Renamed-Cycle")
        self.assertEqual(sidecar["upstream"]["official_repo"], "acme/Official-7B")
        self.assertFalse(sidecar["upstream"]["resolved"])
        self.assertIn("cycle at", sidecar["upstream"]["reason"])
        repos = [item["repo"] for item in sidecar["upstream"]["chain"]]
        self.assertIn("new/Cycle-A", repos)

    def test_merge_prefers_later_direct_official_parent(self):
        sidecar, _ = self.download("merge/Near-Official")
        self.assertEqual(sidecar["upstream"]["official_repo"], "acme/Official-Other")
        self.assertTrue(sidecar["upstream"]["resolved"])
        self.assertEqual(sidecar["sampling"]["official"]["repo"], "acme/Official-Other")

    def test_hop_limit_still_visits_later_direct_official_parent(self):
        previous = None
        for index in range(kf.MAX_CHAIN + 2):
            repo = f"deep/Hop-{index:02d}"
            sha = f"{index + 40:040x}"
            parent = previous
            card = {}
            readme = "# hop\n"
            if parent:
                card = {"base_model": parent, "base_model_relation": "finetune"}
                readme = f"---\nbase_model: {parent}\nbase_model_relation: finetune\n---\n# hop\n"
            HUB.add_repo(
                repo,
                sha,
                {
                    "README.md": readme,
                    "model.safetensors": f"DEEP-{index}-".encode() + b"h" * 80,
                },
                card=card,
            )
            previous = repo
        HUB.add_repo(
            "merge/Deep-And-Official",
            "9191919191919191919191919191919191919191",
            {
                "README.md": (
                    f"---\nbase_model:\n  - {previous}\n  - acme/Official-Other\n"
                    "base_model_relation: merge\n---\n# deep and official\n"
                ),
                "model.safetensors": b"DEEPOFF-" + b"d" * 80,
            },
            card={
                "base_model": [previous, "acme/Official-Other"],
                "base_model_relation": "merge",
            },
        )
        sidecar, _ = self.download("merge/Deep-And-Official")
        self.assertEqual(sidecar["upstream"]["official_repo"], "acme/Official-Other")
        self.assertFalse(sidecar["upstream"]["resolved"])
        self.assertIn("hop limit", sidecar["upstream"]["reason"])

    def test_hop_limit_is_not_reported_resolved(self):
        previous = None
        for index in range(kf.MAX_CHAIN + 2):
            repo = f"chain/Hop-{index:02d}"
            sha = f"{index + 10:040x}"
            parent = previous
            card = {}
            readme = "# hop\n"
            if parent:
                card = {"base_model": parent, "base_model_relation": "finetune"}
                readme = f"---\nbase_model: {parent}\nbase_model_relation: finetune\n---\n# hop\n"
            HUB.add_repo(
                repo,
                sha,
                {
                    "README.md": readme,
                    "model.safetensors": f"HOP-{index}-".encode() + b"h" * 80,
                },
                card=card,
            )
            previous = repo
        sidecar, _ = self.download(previous)
        self.assertFalse(sidecar["upstream"]["resolved"])
        self.assertIn("hop limit", sidecar["upstream"]["reason"])

    def test_indented_readme_base_model_list(self):
        sidecar, _ = self.download("lab/Indented-Base")
        self.assertTrue(sidecar["upstream"]["resolved"])
        self.assertEqual(sidecar["upstream"]["official_repo"], "acme/Official-7B")
        self.assertEqual(sidecar["classification"]["base_model"], ["acme/Official-7B"])

    def test_official_nvfp4_name_stays_official(self):
        sidecar, _ = self.download("meta/Official-NVFP4")
        self.assertTrue(sidecar["official"])
        self.assertEqual(sidecar["classification"]["kind"], "official")
        self.assertEqual(sidecar["upstream"]["official_repo"], "meta/Official-NVFP4")
        self.assertEqual(sidecar["sampling"]["packer_preference"], "downloaded")

    def test_official_parent_with_base_model_is_kept(self):
        chat_sha = "abababababababababababababababababababab"
        HUB.add_repo(
            "acme/Official-7B-Chat",
            chat_sha,
            {
                "config.json": json.dumps({"model_type": "chat"}),
                "generation_config.json": json.dumps({"temperature": 0.3, "top_p": 0.8}),
                "tokenizer.json": json.dumps({"chat": True}),
                "README.md": "---\nbase_model: acme/Official-7B\n---\n# official chat\n",
                "model.safetensors": b"CHAT-WEIGHTS-" + b"c" * 80,
            },
            card={"base_model": "acme/Official-7B"},
        )
        HUB.add_repo(
            "quant/Chat-GGUF",
            "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd",
            {
                "README.md": (
                    "---\nbase_model: acme/Official-7B-Chat\n"
                    "base_model_relation: quantized\n---\n# chat quant\n"
                ),
                "model.gguf": b"CHAT-GGUF-" + b"g" * 80,
            },
            card={"base_model": "acme/Official-7B-Chat", "base_model_relation": "quantized"},
            tags=["gguf"],
        )
        sidecar, _ = self.download("quant/Chat-GGUF")
        self.assertEqual(sidecar["upstream"]["official_repo"], "acme/Official-7B-Chat")
        self.assertEqual(sidecar["sampling"]["temperature"], 0.3)
        self.assertEqual(sidecar["sampling"]["official"]["repo"], "acme/Official-7B-Chat")
        created = json.loads((self.dir / "generation_config.json").read_text(encoding="utf-8"))
        self.assertEqual(created["temperature"], 0.3)
        self.assertEqual(
            (self.dir / "tokenizer.json").read_bytes(),
            HUB.repos["acme/Official-7B-Chat"]["files"]["tokenizer.json"],
        )
        self.dir = Path(self.tmp.name) / "chat"
        direct, _ = self.download("acme/Official-7B-Chat")
        self.assertTrue(direct["official"])
        self.assertEqual(direct["upstream"]["official_repo"], "acme/Official-7B-Chat")

    def test_official_parent_does_not_walk_missing_deeper_base(self):
        HUB.add_repo(
            "acme/Official-7B-Chat",
            "abababababababababababababababababababab",
            {
                "generation_config.json": json.dumps({"temperature": 0.3}),
                "README.md": "---\nbase_model: missing/Gone-Base\n---\n# official chat\n",
                "model.safetensors": b"CHAT-WEIGHTS-" + b"c" * 80,
            },
            card={"base_model": "missing/Gone-Base"},
        )
        HUB.add_repo(
            "quant/Chat-GGUF",
            "cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd",
            {
                "README.md": (
                    "---\nbase_model: acme/Official-7B-Chat\n"
                    "base_model_relation: quantized\n---\n# chat quant\n"
                ),
                "model.gguf": b"CHAT-GGUF-" + b"g" * 80,
            },
            card={"base_model": "acme/Official-7B-Chat", "base_model_relation": "quantized"},
            tags=["gguf"],
        )
        sidecar, _ = self.download("quant/Chat-GGUF")
        self.assertEqual(sidecar["upstream"]["official_repo"], "acme/Official-7B-Chat")
        self.assertTrue(sidecar["upstream"]["resolved"])
        self.assertIsNone(sidecar["upstream"]["reason"])
        repos = [hop["repo"] for hop in sidecar["upstream"]["chain"]]
        self.assertNotIn("missing/Gone-Base", repos)

    def test_non_official_terminal_is_not_preferred_sampling(self):
        HUB.repos["solo/No-Base"]["files"]["generation_config.json"] = json.dumps({
            "temperature": 0.1,
        }).encode("utf-8")
        HUB.repos["solo/No-Base"]["files"]["tokenizer.json"] = json.dumps({
            "terminal": True,
        }).encode("utf-8")
        HUB.add_repo(
            "merge/Terminal-And-Missing",
            "34343434343434343434343434343434343434ab",
            {
                "README.md": (
                    "---\nbase_model:\n  - solo/No-Base\n  - missing/Does-Not-Exist\n"
                    "base_model_relation: merge\n---\n# terminal merge\n"
                ),
                "model.safetensors": b"TERM-MERGE-" + b"t" * 80,
            },
            card={
                "base_model": ["solo/No-Base", "missing/Does-Not-Exist"],
                "base_model_relation": "merge",
            },
        )
        sidecar, _ = self.download("merge/Terminal-And-Missing")
        self.assertFalse(sidecar["upstream"]["resolved"])
        self.assertEqual(sidecar["upstream"]["official_repo"], "solo/No-Base")
        self.assertEqual(sidecar["sampling"]["packer_preference"], "downloaded")
        self.assertNotIn("temperature", sidecar["sampling"])
        self.assertIn("packer_preference", sidecar["sampling"]["packer_note"])
        self.assertFalse((self.dir / "generation_config.json").exists())
        self.assertFalse((self.dir / "tokenizer.json").exists())
        self.assertFalse(sidecar["sampling"]["created_generation_config"]["written"])
        self.assertEqual(sidecar["supplements"], [])

    def test_repeat_download_keeps_created_files_verifiable(self):
        first, _ = self.download("quant/Official-7B-GGUF")
        self.assertTrue(first["sampling"]["created_generation_config"]["written"])
        self.assertTrue(first["supplements"])
        second, _ = self.download("quant/Official-7B-GGUF")
        self.assertFalse(second["sampling"]["downloaded"]["generation_config_present"])
        self.assertTrue(second["sampling"]["created_generation_config"]["written"])
        paths = {item["path"] for item in second["supplements"]}
        self.assertIn("tokenizer.json", paths)
        verified = kf.verify_dir(self.dir)
        self.assertTrue(verified["verification"]["ok"])
        (self.dir / "generation_config.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(kf.FetchError):
            kf.verify_dir(self.dir)

    def test_unresolved_chain_still_prefers_found_official_sampling(self):
        sidecar, _ = self.download("merge/Partial-Parents")
        self.assertFalse(sidecar["upstream"]["resolved"])
        self.assertEqual(sidecar["upstream"]["official_repo"], "acme/Official-7B")
        self.assertEqual(sidecar["sampling"]["packer_preference"], "official_upstream")
        self.assertEqual(sidecar["sampling"]["temperature"], 0.6)

    def test_relative_tree_pagination_is_followed(self):
        HUB.paginate = "acme/Official-7B"
        sidecar, _ = self.download("acme/Official-7B")
        paths = {item["path"] for item in sidecar["files"]}
        self.assertIn("README.md", paths)
        self.assertIn("model.safetensors", paths)
        self.assertGreater(len(paths), 1)

    def test_later_redirect_does_not_replace_hub_etag(self):
        HUB.double_redirect = True
        sidecar, _ = self.download("acme/Official-7B")
        self.assertTrue(sidecar["verification"]["ok"])
        self.assertTrue((self.dir / "model.safetensors").is_file())

    def test_supplements_stay_on_selected_official_parent(self):
        HUB.add_repo(
            "acme/Official-No-Tokenizer",
            "efefefefefefefefefefefefefefefefefefefef",
            {
                "config.json": json.dumps({"model_type": "demo"}),
                "generation_config.json": json.dumps({"temperature": 0.4}),
                "README.md": "# official without tokenizer\n",
                "model.safetensors": b"NOTOK-WEIGHTS-" + b"n" * 80,
            },
        )
        HUB.add_repo(
            "merge/Missing-Tokenizer",
            "12121212121212121212121212121212121212ab",
            {
                "README.md": (
                    "---\nbase_model:\n  - acme/Official-No-Tokenizer\n  - acme/Official-Other\n"
                    "base_model_relation: merge\n---\n# merge missing tokenizer\n"
                ),
                "model.safetensors": b"MERGENOTOK-" + b"m" * 80,
            },
            card={
                "base_model": ["acme/Official-No-Tokenizer", "acme/Official-Other"],
                "base_model_relation": "merge",
            },
        )
        sidecar, _ = self.download("merge/Missing-Tokenizer")
        self.assertEqual(sidecar["upstream"]["official_repo"], "acme/Official-No-Tokenizer")
        self.assertFalse((self.dir / "tokenizer.json").exists())
        repos = {item["repo"] for item in sidecar["supplements"]}
        self.assertNotIn("acme/Official-Other", repos)


if __name__ == "__main__":
    unittest.main()
