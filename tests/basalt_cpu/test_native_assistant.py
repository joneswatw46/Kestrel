"""Host-only checks for the optional Muse assistant across the native handoff."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT), str(ROOT / "tools")]
from muse_assistant_fixture import DFLASH_TARGET_LAYERS, write_assistant_fixture
from test_muse_nvfp4 import write_muse_fixture
from text.kestrel_pack import convert_to_kestrel


def check_muse_assistant(base, binary):
    raw, pack, assistant = base / "muse", base / "muse.kestrel", base / "draft"
    write_muse_fixture(raw, layers=DFLASH_TARGET_LAYERS)
    write_assistant_fixture(assistant, target_layers=DFLASH_TARGET_LAYERS)
    convert_to_kestrel(raw, pack, assistant_dir=assistant, pin_official=False)
    env = dict(os.environ, KESTREL_CACHE=str(pack), KESTREL_UNPINNED_WEIGHTS="0",
               KESTREL_ASSISTANT=str(assistant))

    # Taking a snapshot alone must not impose a drafter requirement.
    empty = base / "unused"
    empty.mkdir()
    subprocess.run([binary, pack, "--watch"], env=dict(env, KESTREL_ASSISTANT=str(empty)),
                   check=True, capture_output=True)

    # Both valid configurations must bind and realize the same bytes.
    outputs = []
    for i, source in enumerate((pack / "assistant", assistant)):
        dest = base / f"dense-{i}"
        result = subprocess.run([binary, pack, dest], env=dict(env, KESTREL_ASSISTANT=str(source)),
                                capture_output=True)
        assert result.returncode == 0, result.stderr
        outputs.append((result.stdout, hashlib.sha256(dest.read_bytes()).digest()))
    assert outputs[0] == outputs[1]

    # The v2 manifest covers the packed assistant. An explicitly supplied
    # config lives outside it. Force an equal-size edit with the same mtime.
    config = assistant / "config.json"
    original = config.read_bytes()
    changed = original.replace(b"500000", b"400000", 1)
    assert changed != original and len(changed) == len(original)
    stamp = int(config.stat().st_mtime)
    os.utime(config, (stamp, stamp))
    with subprocess.Popen([binary, pack, "--pause"], env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        assert proc.stdout.readline() == b"prepared\n"
        config.write_bytes(changed)
        os.utime(config, (stamp, stamp))
        _, error = proc.communicate(b"\n", timeout=30)
        # The digest comparison precedes metadata checks, including ctime.
        assert proc.returncode == 1 and b"source changed during native startup: assistant configuration" in error, error


if __name__ == "__main__":
    os.environ["KESTREL_INSPECT"] = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        check_muse_assistant(Path(tmp), sys.argv[2])
