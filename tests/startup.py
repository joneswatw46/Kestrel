"""SM120 + verified official checkpoint. Compare raw traces, including cache hits."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from lora import fixture


def check(exe, checkpoint, root):
    def run(*options, error=None):
        p = subprocess.run([exe, *options, checkpoint, "1", "42", "17"], capture_output=True)
        log = p.stderr.decode()
        if error:
            if p.returncode != 1 or error not in log or p.stdout:
                raise ValueError((options, p.returncode, log))
            return
        if p.returncode or len(p.stdout) != 165888 * 4:
            raise ValueError((options, p.returncode, log))
        return p.stdout, log

    def verify(expected, mode, *options, chunk=None, lora=0):
        output, log = run(*options)
        result = re.search(r"profile=(\w+) chunk_mib=(4|16|64)\n", log)
        if (output != expected or not result or result[1] != mode
                or (chunk and chunk != result[2]) or f" lora={lora} " not in log
                or log.count("probe_mib=") != (3 if mode == "measured" else 0)
                or "free_after=" not in log):
            raise ValueError((options, log))
        return result[2], log

    cache = root / "profiles"
    auto = ["--auto", cache]
    base, _ = run()
    choice, report = verify(base, "measured", *auto)
    print(report.strip())
    verify(base, "hit", *auto, chunk=choice)
    for n in ("4", "16", "64"):
        verify(base, "manual", *auto, "--chunk-mib", n, chunk=n)
    verify(base, "hit", *auto, chunk=choice)
    profile, = cache.glob("*.kprofile")
    with profile.open("ab") as f:
        f.write(b"broken")
    verify(base, "measured", *auto)
    verify(base, "measured", *auto, "--reserve-mib", "300")
    run(*auto, "--reserve-mib", "1000000", error="deficit_bytes=")
    run(*auto, "--chunk-mib", "5", error="choose --chunk-mib")
    run(*auto, *auto, error="duplicate")
    fixture(root)
    adapter = ["--lora", root]
    enabled, _ = run(*adapter)
    if enabled == base:
        raise ValueError("unchanged LoRA trace")
    choice, report = verify(enabled, "measured", *auto, *adapter, lora=73740)
    print(report.strip())
    verify(enabled, "hit", *auto, *adapter, chunk=choice, lora=73740)
    fixture(root, lora_alpha=3)
    updated, _ = run(*adapter)
    if updated == enabled:
        raise ValueError("unchanged scaled trace")
    verify(updated, "measured", *auto, *adapter, lora=73740)
    print("PASS hit manual corruption reserve deficit invalid duplicate adapter scale bitwise")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        check(*sys.argv[1:], Path(temp))
