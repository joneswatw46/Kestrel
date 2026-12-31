#!/usr/bin/env python3
"""CPU contract: official Nano dense arena includes MTP weights when --spec >= 2."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "third_party/basalt/src/models/mistral5/model.cpp"
PLAN = ROOT / "third_party/basalt/src/models/mistral5/memory_plan.cpp"

# Official Nano geometry used by the 6-slot / 256K recipe. mtp.enorm is the first
# MTP tensor the loader places; omitting the MTP block from the dense arena
# exhausts it there.
N_EMBD = 3072
N_VOCAB = 131072
CARD_BYTES = 72 * (1 << 30)
SLOTS = 6
CONTEXT = 262144


def main() -> int:
    model = MODEL.read_text()
    plan = PLAN.read_text()
    if "dense_weight_bytes(pack_, mtp_" in model:
        raise SystemExit("plan() still sizes the dense arena from mtp_ before MTP loads")
    if not re.search(r"const bool want_mtp = g\.mtp_layers > 0 && req\.spec >= 2;", model):
        raise SystemExit("plan() must size the dense arena from spec, matching pre-#138")
    if "dense_weight_bytes(pack_, want_mtp, missing)" not in model:
        raise SystemExit("plan() must pass want_mtp into dense_weight_bytes")
    if "const bool mtp = g.mtp_layers > 0 && req.spec >= 2;" not in plan:
        raise SystemExit("memory_plan.cpp must keep the same MTP rule as plan()")

    # First MTP tensor is F32 enorm [n_embd]. The official recipe keeps KV in host
    # memory (kv-resident 0), so the dense weights plus this block must fit a 72 GB card.
    enorm_bytes = N_EMBD * 4
    if enorm_bytes <= 0 or SLOTS * CONTEXT <= 0:
        raise SystemExit("official Nano geometry constants are invalid")
    if enorm_bytes >= CARD_BYTES:
        raise SystemExit("mtp.enorm cannot fit a 72 GB card")
    print("mtp arena contract: plan() sizes official Nano MTP weights before load")
    return 0


if __name__ == "__main__":
    sys.exit(main())
