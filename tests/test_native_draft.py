#!/usr/bin/env python3
"""CPU checks for the native Nano MTP draft-head copy.

Official native load stores the verify head as BF16 and leaves Mx8.w unset.
Attach must gather BF16 rows (K * 2 bytes), not MXFP8 rows from a null pointer.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = (ROOT / "third_party/basalt/src/models/mistral5/model.cpp").read_text()
MTP = (ROOT / "third_party/basalt/src/models/mistral5/session_mtp.cpp").read_text()


def main() -> None:
    if "head_[0].K * 2" not in MODEL:
        raise SystemExit("native attach must gather BF16 draft-head rows")
    if "native draft head needs restored BF16 output-head weights" not in MODEL:
        raise SystemExit("native attach must refuse a missing BF16 head")
    if "dhead_[0].bf16 = w" not in MODEL:
        raise SystemExit("native draft vocab must allocate BF16 rows")
    if "m_.pack().native_bf16_kernel()" not in MTP or "head.bf16" not in MTP:
        raise SystemExit("native draft_chain must score the BF16 head")
    if "native_mode && !head.is_exl3()" in MTP:
        raise SystemExit("EXL3 draft_chain must not require restored BF16 rows")
    if "mx_screen_top1(m_.head_screen(), head.w" not in MTP:
        raise SystemExit("pack draft_chain must keep the MXFP8 screen path")
    print("PASS native draft head")


if __name__ == "__main__":
    main()
