"""Product HTTP speculative-decoding policy for Nano and Muse."""
from __future__ import annotations

import json
from pathlib import Path

NANO_SPEC_DEFAULT = 2
NANO_SPEC_MAX = 4  # 1 anchor + mistral5 kMaxDrafts (3)
MUSE_SPEC_MAX = 16
MUSE_SPEC_DEFAULT = 16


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


def muse_dflash_verified(plan: dict | None) -> bool:
    """True when the verified Muse kplan selected the implemented DFlash2 kernel."""
    if not isinstance(plan, dict):
        return False
    defaults = plan.get("defaults") or {}
    kernels = plan.get("kernels") or {}
    return (defaults.get("dflash") is True and defaults.get("spec") == MUSE_SPEC_DEFAULT
            and kernels.get("dflash") == "basalt.museglimmer.dflash2")


def resolve_spec(family: str, model_dir: Path, spec: int | None, mock_engine: bool = False,
                 plan: dict | None = None) -> int:
    """Return the engine --spec value.

    `--spec 0` is the explicit off switch. Nano defaults to 2 when the native
    MTP head is present. Muse accepts 0..16: omitted is 16 with a verified
    assistant and 0 without one. `--spec >= 2` without a verified assistant fails.
    """
    if spec is not None and (not isinstance(spec, int) or isinstance(spec, bool) or spec < 0):
        raise SpecError("--spec must be a non-negative integer")
    if family == "muse":
        if spec is not None and spec > MUSE_SPEC_MAX:
            raise SpecError(f"--spec is outside 0 .. {MUSE_SPEC_MAX}")
        verified = muse_dflash_verified(plan)
        if spec is None:
            return MUSE_SPEC_DEFAULT if verified else 0
        if spec in (0, 1):
            return 0
        if not verified:
            raise SpecError("Muse --spec >= 2 needs a verified assistant directory")
        return spec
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
