#!/usr/bin/env python3
"""CPU-only Basalt 0.12 protocol fixture. Driven by test_autotune.py."""
import json
import os
import signal
import sys
import time
from pathlib import Path


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


root = Path(__file__).parent
slots = int(arg("--max-running", "1"))
kv = arg("--kv", "default")
spec = arg("--spec")
ctx = arg("--max-context")
resident = arg("--kv-resident")
mode = os.environ.get("FAULT", "") if kv != "default" else ""
muse = (Path(arg("--model")) / "config.json").exists()
with (root / "calls").open("a") as out:
    print(json.dumps([os.getpid(), sys.argv[1:]]), file=out)
signal.signal(signal.SIGTERM, signal.SIG_IGN if mode in ("silent", "mixed") else signal.SIG_DFL)
if mode == "silent":
    time.sleep(120)
if mode == "mixed":
    mode = ("fallback" if resident == "host" else "hang" if spec == "0" else
            "oom" if spec == "3" else "different" if spec == "4" else
            "short" if slots == 2 else "slots" if slots == 4 else "")
if mode == "oom":
    sys.exit(137)
if mode == "fallback":
    print("--kv-resident host requested, but host NUMA VMM is unavailable; using VRAM KV cells",
          file=sys.stderr, flush=True)
if os.getenv("KESTREL_ASSISTANT") and int(spec) >= 2 and mode != "drafter":
    print("drafter: DFlash 2", file=sys.stderr, flush=True)
bus = "0000:02:00.0" if mode == "bus" else "0000:01:00.0"
print(f"INFO context={ctx} spec={spec} batch_slots={1 if mode == 'slots' else slots} engine=0.12.0")
print(f"INFO kv={'wrong' if mode == 'kv' else kv} gpus={bus}")
print(f"READY {ctx} stop", flush=True)

pending = []
for line in sys.stdin:
    words = line.split()
    if words[0] == "QUIT":
        break
    with (root / "work").open("a") as out:
        print(os.getpid(), line.strip(), file=out)
    if mode == "hang":
        time.sleep(120)
    if mode == "error":
        print("ERR generation failed", flush=True)
        continue
    assert "temperature=0.0" in words and "seed=42" in words
    assert words[0] == ("GEN" if slots == 1 else "BGEN")
    n = int(words[1 if slots == 1 else 2])
    token = (0 if muse else 1000) + (66 if mode == "different" else 65)
    count = {"short": n-1, "empty": 0}.get(mode, n)
    end = "stop" if mode == "stop" else "length"
    length = len(words[-1].split(",")) - (mode == "truncated")
    if slots == 1:
        time.sleep(0.004)
        for _ in range(count):
            print("T", token)
        print("DONE", count, length, "1 1", end, flush=True)
    else:
        slot = int(words[1])
        print(f"DONE 0 {length} 0 0 length\nBADM {slot} 2", flush=True)
        pending.append(slot)
        # Wait for actual overlapping requests. Two slots are deliberately fastest.
        if len(pending) == slots or mode == "serial":
            time.sleep(0.001 if slots == 2 else 0.014)
            for slot in pending:
                print("BT", slot, *([token] * count))
                print("BDONE", slot, count, end, "1.0", flush=True)
            pending.clear()
