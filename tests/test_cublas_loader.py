#!/usr/bin/env python3
"""Fail when Basalt calls a cuBLAS symbol that the dynamic loader does not define.

Basalt does not link libcublas. Each called function is defined in
src/platform/cublas_library.cpp and resolved from the shared library. A direct
call to a symbol missing from that list links on a machine that happens to
pull libcublas in, and fails on the product link.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASALT = ROOT / "third_party" / "basalt"
LOADER = BASALT / "src" / "platform" / "cublas_library.cpp"
HEADER = Path("/usr/local/cuda/include/cublas_v2.h")
SOURCE_SUFFIXES = {".cpp", ".hpp", ".cu", ".cuh", ".h", ".cc"}
PLATFORM_HELPERS = {"cublas_library", "cublas_missing_line", "cublas_gemm_grouped_batched_ex_available"}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//.*", "", text)


def loader_symbols(text: str) -> set[str]:
    return set(re.findall(r"X\([01],\s*(cublas\w+)", text))


def header_aliases() -> dict[str, str]:
    if not HEADER.is_file():
        return {}
    return dict(re.findall(r"#define\s+(cublas\w+)\s+(cublas\w+)", HEADER.read_text()))


def called_symbols() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for folder in (BASALT / "src", BASALT / "include"):
        for path in folder.rglob("*"):
            if path.suffix not in SOURCE_SUFFIXES or path == LOADER:
                continue
            text = strip_comments(path.read_text(errors="ignore"))
            for name in re.findall(r"\b(cublas[A-Za-z0-9_]+)\s*\(", text):
                if name in PLATFORM_HELPERS:
                    continue
                found.setdefault(name, []).append(str(path.relative_to(ROOT)))
    return found


def main() -> int:
    symbols = loader_symbols(LOADER.read_text())
    if "cublasGemmGroupedBatchedEx" not in symbols:
        print("loader does not define cublasGemmGroupedBatchedEx", file=sys.stderr)
        return 1
    aliases = header_aliases()
    missing = []
    for name, paths in sorted(called_symbols().items()):
        resolved = aliases.get(name, name)
        if name not in symbols and resolved not in symbols and f"{name}_v2" not in symbols:
            missing.append(f"{name} ({', '.join(paths[:3])})")
    if missing:
        print("cuBLAS calls not routed through the dynamic loader:", file=sys.stderr)
        for line in missing:
            print("  " + line, file=sys.stderr)
        return 1
    print("cublas loader covers every Basalt cuBLAS call")
    return 0


if __name__ == "__main__":
    sys.exit(main())
