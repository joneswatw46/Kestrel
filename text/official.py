"""Official Nano and Muse NVFP4 directory checks for the product path."""
from __future__ import annotations

import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import muse_nvfp4  # noqa: E402
from text import nano_exl3  # noqa: E402

OFFICIAL = (
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
    "consolidated.safetensors.index.json",
    "params.json",
    "tekken.json",
)


class OfficialDirError(ValueError):
    """The path is not a usable official seven-file directory."""


def refuse_basalt(path: Path) -> None:
    text = str(path)
    if text.endswith(".basalt") or ".basalt/" in text or path.name.endswith(".basalt"):
        raise OfficialDirError("refusing .basalt pack")
    if path.is_dir():
        if (path / "model.basalt").exists():
            raise OfficialDirError("refusing .basalt pack")
        for entry in path.iterdir():
            if entry.name.endswith(".basalt"):
                raise OfficialDirError("refusing .basalt pack")


def require_official_dir(path: str | Path) -> Path:
    root = Path(path)
    refuse_basalt(root)
    if not root.is_dir():
        raise OfficialDirError("model directory missing")
    from text.kestrel_pack import is_kestrel_dir, verify_kestrel_pack, KestrelPackError
    if is_kestrel_dir(root):
        try:
            verify_kestrel_pack(root, check_pin=False)
        except KestrelPackError as exc:
            raise OfficialDirError(str(exc)) from exc
        return root.resolve()
    if muse_nvfp4.looks_like_muse_dir(root):
        try:
            muse_nvfp4.require_muse_nvfp4_dir(root)
        except ValueError as exc:
            raise OfficialDirError(str(exc)) from exc
        refuse_basalt(root)
        return root.resolve()
    if nano_exl3.looks_like_nano_exl3_dir(root):
        try:
            return nano_exl3.require_nano_exl3_dir(root)
        except nano_exl3.NanoExl3Error as exc:
            raise OfficialDirError(str(exc)) from exc
    for name in OFFICIAL:
        if not (root / name).is_file():
            raise OfficialDirError(f"missing official file: {name}")
    refuse_basalt(root)
    return root.resolve()
