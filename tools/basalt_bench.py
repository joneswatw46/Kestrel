#!/usr/bin/env python3
"""Prepare same-card Basalt / Kestrel measurements. GPU runs stay closed until Phase 3."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "tests/bench/prompts.json"
FILLER = (21691, 14650, 65795, 61423, 29132, 18736, 36864, 1046)
BOS = 1

sys.path.insert(0, str(ROOT / "tests"))
from retrieval_fixture import retrieval_prompt  # noqa: E402


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_prompts(path=PROMPTS):
    data = json.loads(path.read_text())
    require(data.get("schema") == 1, "unsupported prompt schema")
    require(data.get("output_tokens") == 64, "V1 output length is 64")
    require(data.get("cases"), "missing cases")
    return data


def fill_ids(count):
    require(type(count) is int and count >= 1, "invalid fill length")
    repeats = (count - 1 + len(FILLER) - 1) // len(FILLER)
    return [BOS] + (list(FILLER) * repeats)[: count - 1]


def case_ids(case):
    kind = case["kind"]
    count = case["input_tokens"]
    if kind == "fill":
        ids = fill_ids(count)
    elif kind == "retrieval":
        raw, answer = retrieval_prompt(count, case["slot"], case["variant"])
        ids = [int(x) for x in raw.decode("ascii").split()]
        case = dict(case, answer=answer)
    else:
        raise ValueError(f"unknown case kind: {kind}")
    require(len(ids) == count, f"{case['id']}: length {len(ids)} != {count}")
    require(all(type(x) is int and x >= 0 for x in ids), f"{case['id']}: bad token id")
    digest = hashlib.sha256((" ".join(str(x) for x in ids) + "\n").encode("ascii")).hexdigest()
    return ids, digest, case


def metrics(prompt_tokens, output_tokens, load_s, ttft_s, prefill_s, decode_s):
    require(prompt_tokens > 0 and output_tokens >= 2, "need a prompt and at least two outputs")
    require(min(load_s, ttft_s, prefill_s, decode_s) > 0, "timings must be positive")
    return {
        "load_s": load_s,
        "ttft_s": ttft_s,
        "prefill_tok_s": prompt_tokens / prefill_s,
        "decode_tok_s": (output_tokens - 1) / decode_s,
        "e2e_s": ttft_s + decode_s,
    }


def engine_command(binary, pack, ids, output_tokens, spec):
    require(str(pack).endswith(".basalt"), "engine track reads a .basalt pack")
    tokens = ",".join(str(x) for x in ids)
    return [
        str(binary),
        "--model",
        str(pack),
        "--tokens",
        tokens,
        "--max-new",
        str(output_tokens),
        "--ignore-eos",
        "--greedy",
        "--spec",
        str(spec),
    ]


def product_command(binary, official_dir, ids, output_tokens):
    require(not str(official_dir).endswith(".basalt"), "product track refuses .basalt")
    tokens = ",".join(str(x) for x in ids)
    return [
        str(binary),
        "--model-dir",
        str(official_dir),
        "--tokens",
        tokens,
        "--max-new",
        str(output_tokens),
        "--ignore-eos",
        "--greedy",
        "--spec",
        "0",
    ]


def self_test():
    data = load_prompts()
    seen = set()
    for case in data["cases"]:
        require(case["id"] not in seen, "duplicate case id")
        seen.add(case["id"])
        ids, digest, resolved = case_ids(case)
        require(len(digest) == 64, "digest")
        if case["kind"] == "retrieval":
            require(resolved["answer"] in (6309, 16080, 18677), "retrieval answer")
            require(ids[0] == BOS, "retrieval bos")
    require(seen == {"short8", "mid512", "chat32", "retrieve8190"}, "case set")
    sample = metrics(8, 64, 1.0, 0.2, 0.1, 0.3)
    require(math.isclose(sample["prefill_tok_s"], 80.0), "prefill formula")
    require(math.isclose(sample["decode_tok_s"], 210.0), "decode formula")
    engine = engine_command("basalt", "nano.basalt", [1, 2, 3], 64, 0)
    require(engine[engine.index("--spec") + 1] == "0", "spec off")
    require("--ignore-eos" in engine, "decode bench keeps a fixed generated length")
    require(engine[engine.index("--max-new") + 1] == "64", "decode bench max-new is the case length")
    try:
        product_command("kestrel", "nano.basalt", [1, 2, 3], 64)
    except ValueError:
        pass
    else:
        raise ValueError("product track accepted a .basalt pack")
    print("PASS basalt_bench self-test")
    return 0


def dry_run(args):
    data = load_prompts()
    rows = []
    for case in data["cases"]:
        ids, digest, _ = case_ids(case)
        row = {
            "id": case["id"],
            "input_tokens": len(ids),
            "output_tokens": data["output_tokens"],
            "sha256": digest,
            "spec": data["spec_off"],
        }
        if args.track == "engine":
            row["command"] = engine_command(args.engine, args.pack, ids, data["output_tokens"], data["spec_off"])
        else:
            row["command"] = product_command(args.engine, args.model_dir, ids, data["output_tokens"])
        rows.append(row)
    json.dump({"track": args.track, "gpu": "closed-until-phase-3", "cases": rows}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run", action="store_true", help="refused until Phase 3")
    parser.add_argument("--track", choices=("engine", "product"), default="engine")
    parser.add_argument("--engine", default="basalt")
    parser.add_argument("--pack", default="nano.basalt")
    parser.add_argument("--model-dir", default="official-nano")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.run:
        print("GPU measurement stays closed until Phase 3", file=sys.stderr)
        return 2
    if args.dry_run:
        return dry_run(args)
    parser.error("use --self-test, --dry-run, or wait for Phase 3")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1)
