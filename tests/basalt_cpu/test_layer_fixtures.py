"""Check the bound images and the actual post-permute RAM bytes against #166."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from test_native_start import BASE, check, digest, timing, mxfp4, convert_to_kestrel, ensure_startup_plan
from text.engine import _STARTUP_EVENT

# Generated at 0d37a9f179e3bb41d979594a540046ce033b770a by applying
# mxfp4_permute_down_colmajor to each of the two 256x256 down planes.
PERMUTED = {
    "nano": "e1fc85e6062551fe786615277ce6848bce4b15987ca06d3395a3c299945afc48",
    "unpinned": "1c8aa22f960335922cd296abe345988705572149a068608a0b621e881269ca76",
}


# Measured by the same cache_sizes routine at 0d37a9f1.
BASE_BYTES = {"nano": 1745102, "unpinned": 1745102, "muse": 298294,
              "exl3": 60733381, "exl3-mixed": 60725189}


def cache_sizes(dense):
    # Include dense, experts, indices, mappings and any other engine sidecars.
    files = [p for p in dense.parent.glob(dense.name + "*")
             if p.is_file() and not p.name[len(dense.name):].startswith(".kestrel")]
    return sum(p.stat().st_size for p in files), sum(p.stat().st_blocks * 512 for p in files)


def compare(base, label):
    # The native host harness checks plan, dense and expert SHA-256, v2
    # sizes and source tamper rejection on both inputs. Reuse its realized
    # images directly, without modifying the fixtures or their bindings.
    check(base, label, sys.argv[2])
    if label in PERMUTED:
        # check() ends by damaging its source fixtures. Use pristine inputs
        # to exercise native_expert_image on the same bound cache path.
        raw = base / "clean"
        cache = base / "plan"
        cache.mkdir()
        mxfp4(raw, int(label == "unpinned"))
        ensure_startup_plan(raw, cache, pin_official=False, unpinned=True, require_inventory=False)
        pack = raw.with_suffix(".kestrel")
        convert_to_kestrel(raw, pack, pin_official=False, unpinned=label == "unpinned")
    for suffix in ("", ".kestrel"):
        name = label + suffix
        dense = base / ("dense-" + name)
        experts = Path(str(dense) + ".experts")
        row = [BASE[label][0], digest(dense)]
        if experts.exists():
            row.append(digest(experts))
        if label in PERMUTED:
            src = pack if suffix else raw
            env = dict(os.environ, HOME=str(base / "home"), KESTREL_CACHE=str(pack if suffix else cache),
                       KESTREL_UNPINNED_WEIGHTS="1" if not suffix or label == "unpinned" else "0")
            before = {p: digest(p) for p in src.iterdir() if p.is_file() and p.name != "hash.receipt"}
            run = subprocess.run([sys.argv[3], src, experts], capture_output=True, env=env)
            assert run.returncode == 0, run.stderr.decode()
            assert all(digest(p) == sha for p, sha in before.items())
            size = experts.stat().st_size
            assert len(run.stdout) == 3 * size
            for i in range(3):
                data = run.stdout[i * size:(i + 1) * size]
                assert hashlib.sha256(data).hexdigest() == PERMUTED[label]
            row.append(PERMUTED[label])
            trace = run.stderr.decode()
            assert all(_STARTUP_EVENT.fullmatch(line) for line in trace.splitlines()
                       if line.startswith('kestrel-startup ')), trace
            stages = timing(trace)
            for key in ("w_down_cache", "w_down_permute"):
                assert [e["detail"] for e in stages if e["stage"] == key] == ["build", "reuse", "build"]
            assert [e["stage"] for e in stages].count("w_down_write") == 2
            assert [e["stage"] for e in stages].count("w_down_publish") == 2
            assert [e["stage"] for e in stages].count("w_down_cleanup") == 3
            assert [e["stage"] for e in stages].count("w_down_readback") == 2
            assert digest(experts) == PERMUTED[label]
        size, allocated = cache_sizes(dense)
        # The small fixture allows only receipt growth. A second image
        # would exceed this bound even for two tiny synthetic experts.
        assert 0 <= size - BASE_BYTES[label] <= (4096 if label in PERMUTED else 0)
        print("disk", name, size, allocated)
        print(name, *row)


if __name__ == "__main__":
    os.environ["KESTREL_INSPECT"] = str(Path(sys.argv[1]).resolve())
    for label in BASE:
        with tempfile.TemporaryDirectory() as tmp:
            compare(Path(tmp), label)
