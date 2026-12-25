"""Product HTTP speculative-decoding policy for Nano and Muse."""
from __future__ import annotations

import json
from pathlib import Path

NANO_SPEC_DEFAULT = 2
NANO_SPEC_MAX = 4  # 1 anchor + mistral5 kMaxDrafts (3)


class SpecError(ValueError):
    """The requested --spec value is not valid for this model."""


def nano_mtp_present(model_dir: Path) -> bool:
    """True when official Nano params.json declares a native MTP draft head."""
    path = Path(model_dir) / "params.json"
    try:
        params = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(params, dict):
        return False
    mtp = params.get("mtp")
    if not isinstance(mtp, dict):
        return False
    try:
        return int(mtp.get("n_layers") or 0) > 0
    except (TypeError, ValueError):
        return False


def muse_dflash_present(model_dir: Path) -> bool:
    """True when the Muse directory carries a real dflash.* drafter pack."""
    root = Path(model_dir)
    index = root / "model.safetensors.index.json"
    try:
        data = json.loads(index.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        data = None
    if isinstance(data, dict):
        weight_map = data.get("weight_map")
        keys = weight_map if isinstance(weight_map, dict) else data
        if any(str(name).startswith("dflash.") for name in keys):
            return True
    try:
        return any(path.name.startswith("dflash.") for path in root.iterdir())
    except OSError:
        return False


def resolve_spec(family: str, model_dir: Path, spec: int | None, mock_engine: bool = False) -> int:
    """Return the engine --spec value.

    `--spec 0` is the explicit off switch. Nano defaults to 2 when the native
    MTP head is present. Muse stays off until a dflash.* pack exists.
    """
    if spec is not None and (not isinstance(spec, int) or isinstance(spec, bool) or spec < 0):
        raise SpecError("--spec must be a non-negative integer")
    if family == "muse":
        if spec in (None, 0, 1):
            return 0
        if muse_dflash_present(model_dir):
            return spec
        raise SpecError("Muse speculative decoding stays off until a dflash pack exists")
    has_mtp = nano_mtp_present(model_dir)
    if spec is None:
        if mock_engine or not has_mtp:
            return 0
        return NANO_SPEC_DEFAULT
    if spec in (0, 1):
        return 0
    if spec > NANO_SPEC_MAX:
        raise SpecError(f"--spec is outside 0 .. {NANO_SPEC_MAX}")
    if not has_mtp and not mock_engine:
        raise SpecError("Nano speculative decoding needs the native MTP draft head")
    return spec
