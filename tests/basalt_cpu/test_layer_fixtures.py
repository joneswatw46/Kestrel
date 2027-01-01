"""Check the bound images and the actual post-permute RAM bytes against #166."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from test_native_start import BASE, check, digest, timing
from text.engine import _STARTUP_EVENT

# Generated at 0d37a9f179e3bb41d979594a540046ce033b770a by applying
# mxfp4_permute_down_colmajor to each of the two 256x256 down planes.
PERMUTED = {
    "nano": "e1fc85e6062551fe786615277ce6848bce4b15987ca06d3395a3c299945afc48",
    "unpinned": "1c8aa22f960335922cd296abe345988705572149a068608a0b621e881269ca76",
}


def compare(base, label):
    # The native host harness checks plan, dense and expert SHA-256, v2
    # sizes and source tamper rejection on both inputs. Reuse its realized
    # images directly, without modifying the fixtures or their bindings.
    check(base, label, sys.argv[2])
    for suffix in ("", ".kestrel"):
        name = label + suffix
        dense = base / ("dense-" + name)
        experts = Path(str(dense) + ".experts")
        row = [BASE[label][0], digest(dense)]
        if experts.exists():
            row.append(digest(experts))
        if label in PERMUTED:
            run = subprocess.run([sys.argv[3], experts], capture_output=True, check=True)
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
            assert digest(experts) == BASE[label][2]
        print(name, *row)


if __name__ == "__main__":
    os.environ["KESTREL_INSPECT"] = str(Path(sys.argv[1]).resolve())
    for label in BASE:
        with tempfile.TemporaryDirectory() as tmp:
            compare(Path(tmp), label)
