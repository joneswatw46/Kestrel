#!/usr/bin/env python3
"""CPU contracts for official Nano prefill, EXL3 MTP, and native directory recognition."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from text.spec import SpecError, nano_mtp_present, resolve_spec  # noqa: E402

SESSION = ROOT / "third_party/basalt/src/models/mistral5/session_forward.cpp"
PROGRAM = ROOT / "third_party/basalt/src/program"
PLAN = ROOT / "third_party/basalt/src/models/mistral5/memory_plan.cpp"
NATIVE_HPP = ROOT / "third_party/basalt/src/models/mistral5/native_pack.hpp"


def _fail(message: str) -> None:
    raise SystemExit(message)


def test_official_prefill_keeps_bf16_mlp() -> None:
    source = SESSION.read_text()
    ffn = source.split("const auto ffn =", 1)[1].split("const auto& blocks", 1)[0]
    bf16_at = ffn.find("if (up.bf16 || down.bf16)")
    xq_at = ffn.find("} else if (xq)")
    exl3_at = ffn.find("} else if (up.is_exl3() || down.is_exl3())")
    if bf16_at < 0 or xq_at < 0 or exl3_at < 0:
        _fail("Session::body ffn must keep BF16, window, and EXL3 branches")
    if not (bf16_at < xq_at < exl3_at):
        _fail("official Nano BF16 MLP must run before the window and EXL3 prefill paths")
    if "window_mlp(w, up, down, rows, false)" not in ffn[bf16_at:xq_at]:
        _fail("official Nano prefill must take the restored BF16 window_mlp path")
    if "prompt_->mlp(up, down, rows, w.upd, stream_)" not in ffn[exl3_at:]:
        _fail("EXL3 prefill must keep the native EXL3 prompt MLP")
    if "if (!fork && b.b.kind == Kind::Gdp && !b.gdp.in.bf16)" not in source:
        _fail("official Nano GDP prefill must keep FP32 activations, not packed MXFP8 planes")
    if "const bool scan_beside = !fork && !b.moe.sh_up.bf16 && b.b.kind == Kind::Gdp" not in source:
        _fail("official Nano shared MLP must stay off the scan-beside path")


def test_exl3_mtp_from_config() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "config.json").write_text(json.dumps({
            "text_config": {"mtp_num_hidden_layers": 1, "mtp_depth": 3},
        }))
        if not nano_mtp_present(root):
            _fail("Nano EXL3 config.json MTP fields must enable the native draft head")
        if resolve_spec("nano", root, 2) != 2:
            _fail("Nano EXL3 --spec 2 must stay on when config.json declares MTP")
        (root / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 3072}}))
        if nano_mtp_present(root):
            _fail("Nano EXL3 without MTP fields must not claim a draft head")
        try:
            resolve_spec("nano", root, 2)
        except SpecError:
            pass
        else:
            _fail("Nano --spec 2 without an MTP head must be refused")
        (root / "params.json").write_text(json.dumps({"mtp": {"n_layers": 1, "depth": 3}}))
        if not nano_mtp_present(root) or resolve_spec("nano", root, 2) != 2:
            _fail("official Nano params.json MTP must still enable --spec 2")


def test_exl3_dir_is_native_nano() -> None:
    header = NATIVE_HPP.read_text()
    if "is_native_nano_dir" not in header or "is_exl3_dir(path)" not in header:
        _fail("native Nano directory helper must accept official and EXL3 directories")
    sites = [
        PROGRAM / "cli/startup.cpp",
        PROGRAM / "generate/configure.cpp",
        PROGRAM / "generate/adapter.cpp",
        PLAN,
    ]
    leftover = []
    for path in sites:
        text = path.read_text()
        if "mistral5::is_official_dir" in text or (
            path == PLAN and "is_official_dir(req.paths.front())" in text
        ):
            leftover.append(str(path.relative_to(ROOT)))
        if path != PLAN and "is_native_nano_dir" not in text:
            _fail(f"{path.relative_to(ROOT)} must recognize a native Nano directory")
    if leftover:
        _fail("Nano EXL3 directories are still treated as packs: " + ", ".join(leftover))
    if "is_native_nano_dir(req.paths.front())" not in PLAN.read_text():
        _fail("memory_plan.cpp must open an EXL3 directory as native Nano")
    program_hits = []
    for path in PROGRAM.rglob("*.cpp"):
        text = path.read_text()
        if "mistral5::is_official_dir" in text:
            program_hits.append(str(path.relative_to(ROOT)))
    if program_hits:
        _fail("program still checks only official Nano directories: " + ", ".join(program_hits))


def main() -> int:
    test_official_prefill_keeps_bf16_mlp()
    test_exl3_mtp_from_config()
    test_exl3_dir_is_native_nano()
    print("nano serve contract: BF16 prefill, EXL3 MTP, and native EXL3 directories")
    return 0


if __name__ == "__main__":
    sys.exit(main())
