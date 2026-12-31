"""Format-agnostic fetch, cache, metrics, and one-layer forward compare."""
from __future__ import annotations

import json
import math
import struct
import urllib.request
from pathlib import Path

import numpy as np

OFFICIAL_REPO = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/main/"
COSINE_MIN = 0.98
REL_L2_MAX = 0.20
COPY_COSINE_MIN = 0.999
COPY_REL_L2_MAX = 0.01
FORWARD_COSINE_MIN = 0.97
FORWARD_REL_L2_MAX = 0.25
# Official routed experts are MXFP4, so the compare stacks EXL3 and MXFP4 error.
MXFP4_COSINE_MIN = 0.97
MXFP4_REL_L2_MAX = 0.25


def fetch(url: str, dest: Path, start: int | None = None, end: int | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and start is None:
        return
    req = urllib.request.Request(url)
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def header_of(url: str, cache: Path) -> dict:
    if cache.is_file():
        raw = cache.read_bytes()
    else:
        req = urllib.request.Request(url, headers={"Range": "bytes=0-7"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            prefix = resp.read()
        n = struct.unpack("<Q", prefix)[0]
        req = urllib.request.Request(url, headers={"Range": f"bytes=8-{8 + n - 1}"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            raw = prefix + resp.read()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)
    n = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + n])
    hdr.pop("__metadata__", None)
    base = 8 + n
    for meta in hdr.values():
        meta["file_offset"] = base + meta["data_offsets"][0]
        meta["nbytes"] = meta["data_offsets"][1] - meta["data_offsets"][0]
    return hdr


def download_tensor(url: str, hdr: dict, name: str, dest: Path) -> int:
    nbytes = hdr[name]["nbytes"]
    if dest.is_file() and dest.stat().st_size == nbytes:
        return nbytes
    meta = hdr[name]
    fetch(url, dest, meta["file_offset"], meta["file_offset"] + nbytes - 1)
    if dest.stat().st_size != nbytes:
        raise SystemExit(f"short download of {name}")
    return nbytes


def load_index(url: str, dest: Path) -> dict:
    fetch(url, dest)
    return json.loads(dest.read_text())["weight_map"]


def load_headers(repo: str, shards: list[str], cache: Path) -> dict:
    headers = {}
    for shard in shards:
        headers[shard] = header_of(repo + shard, cache / (shard + ".header"))
    return headers


def bf16_to_f32(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32)


def f16_to_f32(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f2").astype(np.float32)


def metrics(got: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    g = got.astype(np.float64).ravel()
    r = ref.astype(np.float64).ravel()
    denom = np.linalg.norm(g) * np.linalg.norm(r)
    cosine = float(np.dot(g, r) / denom) if denom else 1.0
    rel = float(np.linalg.norm(g - r) / max(np.linalg.norm(r), 1e-12))
    return cosine, rel


def bf16_round(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return u.view(np.float32)


def relu2(x: np.ndarray, cap: float = 16.0) -> np.ndarray:
    v = np.maximum(cap * np.tanh(x / cap), 0.0)
    v = bf16_round(v.astype(np.float32))
    return np.where(v > 0.0, v * v, 0.0)


def dense_mlp(x: np.ndarray, norm: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    scale = 1.0 / math.sqrt(float(np.mean(x * x)) + 1e-5)
    h = x * scale * norm
    return w2 @ relu2(w1 @ h)


# 16-aligned draft-map rows, matching the runtime draft vocabulary gather.
DRAFT_MAP_IDS = np.arange(4096, dtype=np.int32)


def bf16_memmap(path: Path, rows: int, cols: int) -> np.memmap:
    raw = np.memmap(path, dtype="<u2", mode="r")
    if raw.size != rows * cols:
        raise SystemExit(f"{path.name} BF16 size {raw.size} != {rows}x{cols}")
    return raw.reshape(rows, cols)


def bf16_rows_f32(head: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
    block = head if ids is None else head[ids]
    return bf16_to_f32(np.ascontiguousarray(block).tobytes()).reshape(block.shape)


def chunked_bf16_logits(head: np.ndarray, hidden: np.ndarray, ids: np.ndarray | None = None,
                        chunk: int = 4096) -> np.ndarray:
    rows = head.shape[0] if ids is None else len(ids)
    out = np.empty(rows, dtype=np.float32)
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        take = None if ids is None else ids[start:stop]
        block = bf16_rows_f32(head[start:stop] if ids is None else head, take)
        out[start:stop] = block @ hidden
    return out


def chunked_bf16_metrics(got: np.ndarray, ref: np.ndarray, chunk: int = 4096) -> tuple[float, float]:
    dot = 0.0
    ng = 0.0
    nr = 0.0
    nd = 0.0
    rows = got.shape[0]
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        g = bf16_rows_f32(got[start:stop]).astype(np.float64)
        r = bf16_rows_f32(ref[start:stop]).astype(np.float64)
        if not np.isfinite(g).all() or not np.isfinite(r).all():
            return float("nan"), float("nan")
        dot += float(np.dot(g.ravel(), r.ravel()))
        ng += float(np.dot(g.ravel(), g.ravel()))
        nr += float(np.dot(r.ravel(), r.ravel()))
        diff = g - r
        nd += float(np.dot(diff.ravel(), diff.ravel()))
    cosine = dot / math.sqrt(ng * nr) if ng and nr else 1.0
    rel = math.sqrt(nd) / max(math.sqrt(nr), 1e-12)
    return cosine, rel


def spec_head_smoke(quant_path: Path, official_path: Path, rows: int, cols: int,
                    hidden: np.ndarray) -> list[str]:
    """CPU stand-in for MTP draft-head and verify-head setup.

    Builds the draft-map rows from the output head, scores one hidden state
    through the verify head and the gathered draft head, and compares both
    logit vectors with the official head. Heads stay BF16 memmaps so the
    262144-row vocabulary does not have to fit in RAM as float32.
    """
    failed: list[str] = []
    quant_head = bf16_memmap(quant_path, rows, cols)
    official_head = bf16_memmap(official_path, rows, cols)
    if hidden.shape != (cols,):
        return ["spec hidden width"]
    cosine, rel = chunked_bf16_metrics(quant_head, official_head)
    print(f"  {'lm_head':16s} cosine={cosine:.6f} rel_l2={rel:.6f} shape={[rows, cols]}")
    if not math.isfinite(cosine) or not math.isfinite(rel) or cosine < COSINE_MIN or rel > REL_L2_MAX:
        failed.append("lm_head")
    draft_q = bf16_rows_f32(quant_head, DRAFT_MAP_IDS)
    draft_r = bf16_rows_f32(official_head, DRAFT_MAP_IDS)
    if draft_q.shape != (len(DRAFT_MAP_IDS), cols):
        failed.append("draft-map rows")
    verify_q = chunked_bf16_logits(quant_head, hidden)
    verify_r = chunked_bf16_logits(official_head, hidden)
    draft_logits_q = draft_q @ hidden
    draft_logits_r = draft_r @ hidden
    for label, got, ref in (
        ("verify head", verify_q, verify_r),
        ("draft head", draft_logits_q, draft_logits_r),
        ("draft rows", draft_q, draft_r),
    ):
        bad = compare_pair(label, got, ref, COSINE_MIN, REL_L2_MAX)
        if bad:
            failed.append(bad)
    return failed


def compare_pair(label: str, got: np.ndarray, ref: np.ndarray, cosine_min: float, rel_max: float) -> str | None:
    if got.shape != ref.shape:
        print(f"  {label:16s} shape {list(got.shape)} != {list(ref.shape)}")
        return label
    if not np.isfinite(got).all() or not np.isfinite(ref).all():
        print(f"  {label:16s} non-finite values")
        return label
    cosine, rel = metrics(got, ref)
    print(f"  {label:16s} cosine={cosine:.6f} rel_l2={rel:.6f} shape={list(ref.shape)}")
    if not math.isfinite(cosine) or not math.isfinite(rel) or cosine < cosine_min or rel > rel_max:
        return label
    return None
