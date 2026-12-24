"""Official Nano directory checks for the V1 product path."""
from __future__ import annotations

from pathlib import Path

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
    for name in OFFICIAL:
        if not (root / name).is_file():
            raise OfficialDirError(f"missing official file: {name}")
    refuse_basalt(root)
    return root.resolve()
