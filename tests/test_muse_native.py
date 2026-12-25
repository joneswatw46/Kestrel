#!/usr/bin/env python3
"""CPU checks for the official Muse NVFP4 native loader gates."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

from test_muse_nvfp4 import write_muse_fixture  # noqa: E402
from text.plan import PlanError, ensure_startup_plan  # noqa: E402

NATIVE = Path(sys.argv[1]).resolve()

MUSE_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def run_native(model: Path, cache: Path | None = None):
    args = [NATIVE, str(model)]
    if cache is not None:
        args.append(str(cache))
    return subprocess.run(args, text=True, capture_output=True)


def run_tokenizer(model: Path):
    return subprocess.run([NATIVE, "--tokenizer", str(model)], text=True, capture_output=True)


def write_mini_tokenizer(root: Path, split: str = MUSE_SPLIT, ignore_merges: bool = True) -> None:
    vocab = {chr(33 + i): i for i in range(90)}
    vocab["<|end_of_text|>"] = 100
    vocab["<|begin_of_text|>"] = 101
    tok = {
        "model": {
            "type": "BPE",
            "ignore_merges": ignore_merges,
            "vocab": vocab,
            "merges": [["!", "\""], ["#", "$"]],
        },
        "added_tokens": [
            {"id": 100, "content": "<|end_of_text|>", "special": True},
            {"id": 101, "content": "<|begin_of_text|>", "special": True},
        ],
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": split}},
                {"type": "ByteLevel"},
            ],
        },
    }
    (root / "tokenizer.json").write_text(json.dumps(tok))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        muse = base / "muse"
        write_muse_fixture(muse)
        dest = ensure_startup_plan(muse, pin_official=False)
        kir = json.loads((dest / "model.kir").read_text())
        rec = kir["tensors"]["lm_head.weight"]
        if rec["shape"][0] != 128 or rec["dtype"] != "U8":
            raise SystemExit(f"KIR must keep live lm_head identity: {rec}")
        opened = run_native(muse)
        if opened.returncode != 0:
            raise SystemExit(f"native loader must bind the fixture: {opened.stdout}{opened.stderr}")

        missing = base / "missing"
        write_muse_fixture(missing)
        (missing / "model-00005-of-00005.safetensors").unlink()
        try:
            ensure_startup_plan(missing, pin_official=False)
        except PlanError as exc:
            if "missing official Muse NVFP4 file" not in str(exc):
                raise SystemExit(f"missing file: {exc}")
        else:
            raise SystemExit("missing official file must fail before GPU")
        gone = run_native(missing)
        if gone.returncode == 0:
            raise SystemExit("native loader must reject a directory with a missing shard")

        scales = base / "scales"
        write_muse_fixture(scales)
        shard = scales / "model-00001-of-00005.safetensors"
        raw = bytearray(shard.read_bytes())
        header_n = struct.unpack_from("<Q", raw, 0)[0]
        header = json.loads(raw[8:8 + header_n])
        rec = header["model.language_model.layers.0.self_attn.k_proj.weight_scale_2"]
        start = 8 + header_n + rec["data_offsets"][0]
        raw[start:start + 4] = struct.pack("<f", 2.0)
        shard.write_bytes(raw)
        ensure_startup_plan(scales, pin_official=False)
        bad = run_native(scales)
        if bad.returncode == 0 or "different tensor scales" not in (bad.stdout + bad.stderr):
            raise SystemExit(f"stacked attention scales must match: {bad.stdout}{bad.stderr}")

        inputs = base / "inputs"
        write_muse_fixture(inputs)
        shard = inputs / "model-00001-of-00005.safetensors"
        raw = bytearray(shard.read_bytes())
        header_n = struct.unpack_from("<Q", raw, 0)[0]
        header = json.loads(raw[8:8 + header_n])
        rec = header["model.language_model.layers.0.mlp.up_proj.input_scale"]
        start = 8 + header_n + rec["data_offsets"][0]
        raw[start:start + 4] = struct.pack("<f", 2.0)
        shard.write_bytes(raw)
        ensure_startup_plan(inputs, pin_official=False)
        bad = run_native(inputs)
        if bad.returncode == 0 or "input scales differ" not in (bad.stdout + bad.stderr):
            raise SystemExit(f"MLP gate/up input scales must match: {bad.stdout}{bad.stderr}")

        empty_tok = run_tokenizer(muse)
        if empty_tok.returncode == 0 or "BPE" not in (empty_tok.stdout + empty_tok.stderr):
            raise SystemExit(f"fixture tokenizer.json must fail closed: {empty_tok}")

        tok = base / "tok"
        write_muse_fixture(tok)
        write_mini_tokenizer(tok)
        converted = run_tokenizer(tok)
        if converted.returncode != 0:
            raise SystemExit(f"official-style tokenizer.json must convert: {converted.stdout}{converted.stderr}")
        if "bos 101" not in converted.stdout:
            raise SystemExit(f"converted tables must keep BOS as a control token: {converted.stdout}")

        nobos = base / "nobos"
        write_muse_fixture(nobos)
        write_mini_tokenizer(nobos)
        tok_json = json.loads((nobos / "tokenizer.json").read_text())
        tok_json["added_tokens"] = [row for row in tok_json["added_tokens"] if row["content"] != "<|begin_of_text|>"]
        tok_json["model"]["vocab"].pop("<|begin_of_text|>", None)
        (nobos / "tokenizer.json").write_text(json.dumps(tok_json))
        missing_bos = run_tokenizer(nobos)
        if missing_bos.returncode == 0 or "begin_of_text" not in (missing_bos.stdout + missing_bos.stderr):
            raise SystemExit(f"tokenizer without BOS must fail closed: {missing_bos}")

        nosplit = base / "nosplit"
        write_muse_fixture(nosplit)
        write_mini_tokenizer(nosplit, split="not-the-muse-split")
        bad_split = run_tokenizer(nosplit)
        if bad_split.returncode == 0 or "museglimmer split" not in (bad_split.stdout + bad_split.stderr):
            raise SystemExit(f"wrong pre-tokenizer split must fail: {bad_split}")

        merges = base / "nomergeflag"
        write_muse_fixture(merges)
        write_mini_tokenizer(merges, ignore_merges=False)
        bad_ignore = run_tokenizer(merges)
        if bad_ignore.returncode == 0 or "ignore_merges" not in (bad_ignore.stdout + bad_ignore.stderr):
            raise SystemExit(f"ignore_merges off must fail: {bad_ignore}")

    print("muse-native cpu checks passed")


if __name__ == "__main__":
    main()
