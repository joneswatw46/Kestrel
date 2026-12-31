#!/usr/bin/env python3
"""Opt-in real-weight slice check. Default CPU suites stay offline.

usage: quant_realweights.py --format exl3 --contract PATH --cache DIR
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

from quant_verify import core, exl3, official  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", default="exl3", choices=("exl3",))
    parser.add_argument("--contract", required=True)
    parser.add_argument("--cache", required=True)
    return parser.parse_args()


def download_slice(repo: str, index: dict, headers: dict, names: list[str], dest_dir: Path) -> int:
    total = 0
    for name in names:
        shard = index[name]
        total += core.download_tensor(repo + shard, headers[shard], name, dest_dir / name)
    return total


def main() -> int:
    args = parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    contract = Path(args.contract).resolve()

    ref = official.OfficialAdapter(cache)
    ref.index = core.load_index(official.OFFICIAL_REPO + ref.index_file, cache / "official.index.json")
    ref.headers = core.load_headers(official.OFFICIAL_REPO, sorted(set(ref.index.values())), cache / "official")

    quant = exl3.Exl3Adapter(cache, contract)
    quant.index = core.load_index(exl3.REPO + quant.index_file, cache / "exl3.index.json")
    quant.headers = core.load_headers(exl3.REPO, sorted(set(quant.index.values())), cache / "exl3")

    print("shape audit")
    mismatches = exl3.shape_audit(quant.headers, ref.headers, ref.index)
    if mismatches:
        print(f"shape audit found {len(mismatches)} mismatches")
        for item in mismatches[:40]:
            print(" ", item)
        return 1
    print("shape audit: slice tensors match official rows/cols")

    total = download_slice(exl3.REPO, quant.index, quant.headers, exl3.slice_tensors(), cache / "exl3")
    total += download_slice(official.OFFICIAL_REPO, ref.index, ref.headers, official.slice_tensors(), cache / "official")
    print(f"downloaded slice bytes {total}")

    downloaded = {name: cache / "exl3" / name for name in exl3.slice_tensors()}
    quant.prepare(downloaded)

    failed = []
    audit = subprocess.run(
        [str(contract), str(quant.model), "audit"], text=True, capture_output=True)
    if audit.returncode != 0:
        print(audit.stderr + audit.stdout)
        print("FAILED: spec/vision role audit")
        return 1
    print("spec/vision role audit: EXL3 adapter provides every required dest")
    print("uniform EXL3 prompt path: VRAM-tier table, not the mixed-rate v8 blob table")
    print("uniform EXL3 prompt branches: fused <=256, long host-table GEMM, experts <=24 fused vs GEMM")
    print("per-tensor dequant vs official")
    for label, prefix, official_name in exl3.matrix_pairs():
        if prefix == "lm_head":
            continue
        ref_m = ref.dequant_matrix(official_name)
        mxfp4 = ref.meta(official_name)["dtype"] == "U8"
        bad = core.compare_pair(
            label, quant.dequant_matrix(prefix).reshape(ref_m.shape), ref_m,
            core.MXFP4_COSINE_MIN if mxfp4 else core.COSINE_MIN,
            core.MXFP4_REL_L2_MAX if mxfp4 else core.REL_L2_MAX,
        )
        if bad:
            failed.append(bad)
    for label, quant_name, official_name in exl3.copy_pairs():
        bad = core.compare_pair(label, quant.load_copy(quant_name), ref.load_copy(official_name),
                                core.COPY_COSINE_MIN, core.COPY_REL_L2_MAX)
        if bad:
            failed.append(bad)

    rng = np.random.default_rng(0)
    x = rng.standard_normal(3072).astype(np.float32)
    y_q = core.dense_mlp(x, *quant.forward_weights())
    y_r = core.dense_mlp(x, *ref.forward_weights())
    bad = core.compare_pair("dense MLP fwd", y_q, y_r, core.FORWARD_COSINE_MIN, core.FORWARD_REL_L2_MAX)
    if bad:
        failed.append(bad)

    print("spec draft/verify head smoke")
    out_meta = ref.meta("output.weight")
    hidden = np.random.default_rng(1).standard_normal(out_meta["shape"][1]).astype(np.float32)
    hidden /= max(float(np.linalg.norm(hidden)), 1e-12)
    failed.extend(core.spec_head_smoke(
        quant.dequant_dir / "lm_head.bf16",
        cache / "official" / "output.weight",
        out_meta["shape"][0], out_meta["shape"][1], hidden))

    if failed:
        print("FAILED:", ", ".join(failed))
        return 1
    print("realweights check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
