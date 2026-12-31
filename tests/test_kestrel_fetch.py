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
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kestrel_fetch as kf  # noqa: E402


OFFICIAL_SHA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
FINETUNE_SHA = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
QUANT_SHA = "cccccccccccccccccccccccccccccccccccccccc"
BARE_SHA = "dddddddddddddddddddddddddddddddddddddddd"
TOKEN = "hf_test_token_do_not_log"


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
        self.range_hits = []
        self.auth_headers = []
        self.corrupt = set()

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
        item = self.repos[repo]
        return {
            "id": repo,
            "sha": item["sha"],
            "cardData": item["card"],
            "tags": item["tags"],
        }

    def tree(self, repo):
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
                if repo not in HUB.repos or HUB.repos[repo]["sha"] != commit:
                    self._send(404, json.dumps({"error": "not found"}))
                    return
                self._send(200, json.dumps(HUB.tree(repo)))
                return
            if "/revision/" in rest:
                repo, _, rev = rest.partition("/revision/")
                if repo not in HUB.repos:
                    self._send(404, json.dumps({"error": "not found"}))
                    return
                self._send(200, json.dumps(HUB.info(repo)))
                return
            repo = rest
            if repo not in HUB.repos:
                self._send(404, json.dumps({"error": "not found"}))
                return
            self._send(200, json.dumps(HUB.info(repo)))
            return
        if "/resolve/" in path:
            # /org/name/resolve/sha/file
            parts = path.lstrip("/").split("/")
            if len(parts) < 5 or parts[2] != "resolve":
                self._send(404, "bad resolve")
                return
            repo = parts[0] + "/" + parts[1]
            commit = parts[3]
            rel = "/".join(parts[4:])
            if repo not in HUB.repos or HUB.repos[repo]["sha"] != commit:
                self._send(404, "missing")
                return
            data = HUB.repos[repo]["files"].get(rel)
            if data is None:
                self._send(404, "missing file")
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


class FetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        host, port = cls.server.server_address
        cls.endpoint = f"http://{host}:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        HUB.repos.clear()
        HUB.range_hits.clear()
        HUB.auth_headers.clear()
        HUB.corrupt.clear()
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


if __name__ == "__main__":
    unittest.main()
