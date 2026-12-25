#!/usr/bin/env python3
"""Create the intermediate layer on first load, or verify it if it already exists."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from text.official import OfficialDirError  # noqa: E402
from text.plan import PlanError, ensure_startup_plan  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--cache")
    parser.add_argument("--inspect")
    parser.add_argument("--pin-official", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--assistant")
    args = parser.parse_args(argv)
    try:
        if args.verify:
            from text.plan import verify_startup_plan
            verify_startup_plan(args.model_dir, args.cache, pin_official=args.pin_official,
                                assistant_dir=args.assistant)
        else:
            ensure_startup_plan(args.model_dir, args.cache, pin_official=args.pin_official,
                                inspect=args.inspect, assistant_dir=args.assistant)
    except (OfficialDirError, PlanError, ValueError) as exc:
        print(f"first-load: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
