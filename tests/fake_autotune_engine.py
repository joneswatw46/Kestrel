#!/usr/bin/env python3
"""CPU-only Basalt 0.12 protocol fixture. Driven by test_autotune.py."""
import json
import os
import signal
import sys
import time
import zlib
from pathlib import Path


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


root = Path(__file__).parent
slots = int(arg("--max-running", "1"))
kv = arg("--kv", "default")
spec = arg("--spec")
ctx = arg("--max-context")
resident = arg("--kv-resident")
mode = os.environ.get("FAULT", "")
if kv == "default" and mode != "capacity":
    mode = ""
muse = (Path(arg("--model")) / "config.json").exists()
with (root / "calls").open("a") as out:
    print(json.dumps([os.getpid(), sys.argv[1:]]), file=out)
signal.signal(signal.SIGTERM, signal.SIG_IGN if mode in ("silent", "mixed", "ignore-quit") else signal.SIG_DFL)
if mode == "silent":
    time.sleep(120)
if mode == "mixed":
    mode = ("fallback" if resident == "host" else "hang" if spec == "0" else
            "oom" if spec == "3" else "different" if spec == "4" else
            "short" if slots == 2 else "slots" if slots > 1 else "")
if mode == "oom":
    sys.exit(137)
if mode == "fallback":
    print("--kv-resident host requested, but host NUMA VMM is unavailable; using VRAM KV cells",
          file=sys.stderr, flush=True)
if os.getenv("KESTREL_ASSISTANT") and int(spec) >= 2 and mode != "drafter":
    print("drafter: DFlash 2", file=sys.stderr, flush=True)
bus = "0000:02:00.0" if mode == "bus" else "0000:01:00.0"
expert = arg("--expert-cache", "auto")
workers = int(arg("--pool-workers", "0"))
if muse:
    assert "--pool-workers" not in sys.argv and "--expert-cache" not in sys.argv
else:
    layers = 28 + (int(spec) >= 2)
    per = 320 if expert in ("auto", "0") else min(512, int(expert) // layers)
    if mode != "no-pool":
        print(f"auto flags: resident 14.0 GB, pool-workers {(workers or 3) + (mode == 'workers')}")
    if mode != "no-experts":
        print(f"INFO expert_slots={per * layers + (mode == 'experts')}")
print(f"INFO context={ctx} spec={spec} batch_slots={1 if mode in ('slots', 'capacity') else slots} engine=0.12.0")
print(f"INFO kv={'wrong' if mode == 'kv' else kv} gpus={bus}")
print(f"READY {ctx} stop", flush=True)

pending = []
generated = 0
for line in sys.stdin:
    words = line.split()
    if words[0] == "QUIT":
        if mode == "ignore-quit":
            continue
        if mode == "slow-close":
            # Simulate a READY engine that is still flushing a cache image.
            time.sleep(3)
        break
    if words[0] == "ENC":
        assert "--vision" in sys.argv and not pending
        image, dest = map(Path, words[1:])
        with (root / "dirs").open("a") as out:
            print(image.parent, file=out)
        raw = image.read_bytes()
        assert raw.startswith(b"\x89PNG") and len(zlib.decompress(raw[41:-16])) == 64 * 193
        if mode == "enc-hang":
            time.sleep(120)
        if mode == "enc-error":
            print("ENC ERR simulated", flush=True)
        else:
            dest.write_bytes(b"test-embedding" if mode != "empty-emb" else b"")
            print("ENC OK 3", flush=True)
        continue
    if mode == "hang":
        time.sleep(120)
    if mode == "error":
        print("ERR generation failed", flush=True)
        continue
    assert "temperature=0.0" in words and "seed=42" in words
    image = words[0].endswith("I")
    assert words[0] == ("GEN" if slots == 1 else "BGEN") + ("I" if image else "")
    if image:
        assert "--vision" in sys.argv and Path(words[-2]).read_bytes() == b"test-embedding"
        pads = ",263,262,262,262,264," if muse else ",13,13,13,"
        assert pads in words[-1]
        if mode == "image-error":
            print("ERR generation failed", flush=True)
            continue
    with (root / "work").open("a") as out:
        print(os.getpid(), words[0], words[-1].count(",") + 1, "more=1" in words, file=out)
    n = int(words[1 if slots == 1 else 2])
    generated += 1
    # First timed round is six requests. Later rounds of the same process flip
    # a greedy near-tie, matching MTP verify jitter under --spec 2.
    flip = mode in ("near-tie-repeat", "torn-repeat") and generated > 6
    token = (0 if muse else 1000) + (66 if mode == "different" or flip else 65)
    count = {"short": n-1, "empty": 0}.get(mode, n)
    end = "stop" if mode == "stop" else "length"
    length = len(words[-1].split(",")) - (mode == "truncated")
    if mode == "cross":
        # Only the combination is fast. Either single change loses to automatic.
        fast = expert == "3712" and workers == 1
        delay = 0.0003 if fast else 0.004 if expert == "auto" and workers == 0 else 0.009
    else:
        delay = 0.001 if slots == 2 else 0.003 if slots == 1 else 0.016
    summary = f"0 0 0 0 0 0 0 0.0 {length} 0 0 1.0"
    logprobs = next((word for word in words if word.startswith("logprobs=")), "")
    top = int(logprobs.split("=", 1)[1]) if logprobs else 0
    if mode == "near-tie-repeat":
        pick_lp = "-0.290000" if flip else "-0.250000"
        other = token - 1 if flip else token + 1
        other_lp = "-0.250000" if flip else "-0.290000"
        alt = f" {other}:{other_lp}" if top >= 2 else ""
    elif mode == "torn-repeat" and flip:
        pick_lp = "-14.650000"
        alt = f" {token + 1}:-0.100000" if top >= 2 else ""
    else:
        pick_lp = "-0.250000" if expert == "auto" else "-0.310000"
        alt = f" {token + 1}:-1.250000" if top >= 2 else ""
    if slots == 1:
        time.sleep(delay)
        for _ in range(count):
            if logprobs:
                print("P", token, pick_lp + alt)
            print("T", token)
        print("DONE", count, length, "1 1", end, summary, flush=True)
    else:
        slot = int(words[1])
        print(f"DONE 0 {length} 0 0 length {summary}\nBADM {slot} 2", flush=True)
        pending.append((slot, Path(words[-2]) if image else None))
        # Wait for actual overlapping requests. Two slots are deliberately fastest.
        if "more=1" not in words or mode == "serial":
            time.sleep(delay)
            for slot, embedding in pending:
                assert embedding is None or embedding.is_file()
                if logprobs:
                    for _ in range(count):
                        print("BP", slot, token, pick_lp + alt)
                print("BT", slot, *([token] * count))
                print("BDONE", slot, count, end, "1.0", flush=True)
            pending.clear()
