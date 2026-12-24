#!/usr/bin/env python3
"""CPU checks for first-load intermediate-layer creation. No GPU or official weights."""
from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import first_load_fixture as fixture  # noqa: E402
import text.plan as plan_mod  # noqa: E402
from text.plan import (  # noqa: E402
    PLAN_FILES, PlanError, create_startup_plan, ensure_startup_plan, verify_startup_plan,
)

INSPECT = Path(sys.argv[1]).resolve()
LAUNCH = Path(sys.argv[2]).resolve()
PLAN_NAMES = PLAN_FILES


def run_launch(args, extra_env=None):
    env = os.environ.copy()
    env["KESTREL_INSPECT"] = str(INSPECT)
    env.pop("KESTREL_PYTHON", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run([LAUNCH, *args], text=True, capture_output=True, env=env)


def run_text(args):
    env = os.environ.copy()
    env["KESTREL_INSPECT"] = str(INSPECT)
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "text" / "server.py"), *args],
        text=True, capture_output=True, env=env)


def plan_bytes(directory: Path) -> dict[str, bytes]:
    return {name: (directory / name).read_bytes() for name in PLAN_NAMES}


def has_plan(directory: Path) -> bool:
    return all((directory / name).is_file() for name in PLAN_NAMES)


def any_plan(directory: Path) -> bool:
    return any((directory / name).is_file() for name in PLAN_NAMES)


def expect_fail(result, label):
    if result.returncode == 0:
        raise SystemExit(f"{label}: {result}")


def main() -> None:
    os.environ["KESTREL_INSPECT"] = str(INSPECT)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        official = base / "official"
        fixture.write(official)

        created = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        if created.returncode != 0 or "intermediate plan verified" not in created.stdout:
            raise SystemExit(f"first load must auto-create the intermediate layer: {created}")
        if not has_plan(official):
            raise SystemExit("first load must write model.lock, model.kir, and execution.kplan")
        kir = json.loads((official / "model.kir").read_text())
        plan = json.loads((official / "execution.kplan").read_text())
        formats = {row["format"] for row in kir["tensors"].values()}
        if "MXFP4-E2M1" not in formats or "BF16+FP8-qscale" not in formats:
            raise SystemExit(f"first load must record mixed per-tensor formats: {formats}")
        if plan.get("defaults", {}).get("rewrite") != "none":
            raise SystemExit("first load must write native kplan defaults")
        first = plan_bytes(official)

        later = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        if later.returncode != 0:
            raise SystemExit(f"later load must verify the existing plan: {later}")
        if plan_bytes(official) != first:
            raise SystemExit("later load must verify only and must not rewrite the plan")
        verify_startup_plan(official, pin_official=False)

        (official / "params.json").write_bytes((official / "params.json").read_bytes() + b" ")
        mismatch = run_launch(["--model-dir", str(official), "--mock-engine", "--check"])
        expect_fail(mismatch, "hash mismatch must fail")
        if "hash mismatch" not in (mismatch.stderr + mismatch.stdout):
            raise SystemExit(f"mismatch must name the hash failure: {mismatch}")
        if plan_bytes(official) != first:
            raise SystemExit("mismatch must not silently rewrite the existing plan")

        unknown = base / "unknown-layout"
        fixture.write(unknown, params_update=lambda params: params["quantization"].update(
            nibble_pairing="split-low"))
        bad_layout = run_launch(["--model-dir", str(unknown), "--mock-engine", "--check"])
        expect_fail(bad_layout, "unknown layout must fail before GPU")
        if any_plan(unknown):
            raise SystemExit("unknown layout must not write a passing plan")
        try:
            ensure_startup_plan(unknown, pin_official=False, inspect=INSPECT)
        except PlanError:
            pass
        else:
            raise SystemExit("unknown layout must fail Python first load")
        if any_plan(unknown):
            raise SystemExit("unknown layout Python first load must not write a passing plan")

        unknown_fmt = base / "unknown-format"
        fixture.write(unknown_fmt, params_update=lambda params: params["moe"].update(
            experts_fake_quant="nvfp4"))
        bad_fmt = run_launch(["--model-dir", str(unknown_fmt), "--mock-engine", "--check"])
        expect_fail(bad_fmt, "unknown format must fail before GPU")
        if any_plan(unknown_fmt):
            raise SystemExit("unknown format must not write a passing plan")

        cached = base / "readonly"
        cache = base / "cache"
        fixture.write(cached)
        os.chmod(cached, stat.S_IREAD | stat.S_IEXEC)
        try:
            no_cache = run_launch(["--model-dir", str(cached), "--mock-engine", "--check"])
            expect_fail(no_cache, "read-only model dir without cache must fail")
            if any_plan(cached):
                raise SystemExit("read-only first load must not write into the model directory")
            cached_ok = run_launch(["--model-dir", str(cached), "--cache", str(cache),
                                    "--mock-engine", "--check"])
            if cached_ok.returncode != 0:
                raise SystemExit(f"read-only model dir must write the plan into --cache: {cached_ok}")
            if not has_plan(cache):
                raise SystemExit("first load must write the three files into --cache")
            if any_plan(cached):
                raise SystemExit("read-only model dir must stay free of plan files")
            cached_later = run_launch(["--model-dir", str(cached), "--cache", str(cache),
                                       "--mock-engine", "--check"])
            if cached_later.returncode != 0:
                raise SystemExit(f"later cached load must verify only: {cached_later}")
        finally:
            os.chmod(cached, stat.S_IRWXU)

        text_dir = base / "text"
        fixture.write(text_dir)
        sys.path.insert(0, str(ROOT / "tests"))
        from test_text_service import write_tekken  # noqa: E402
        write_tekken(text_dir / "tekken.json")
        env = os.environ.copy()
        env["KESTREL_INSPECT"] = str(INSPECT)
        proc = subprocess.Popen(
            [sys.executable, "-B", str(ROOT / "text" / "server.py"),
             "--model-dir", str(text_dir), "--mock-engine", "--port", "0"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        try:
            line = proc.stdout.readline() if proc.stdout else ""
            if "kestrel text service" not in line:
                err = proc.stderr.read() if proc.stderr else ""
                raise SystemExit(f"text service first load must create the plan and start: {line!r} {err}")
            if not has_plan(text_dir):
                raise SystemExit("text service first load must write the intermediate layer")
        finally:
            proc.terminate()
            proc.wait(timeout=5)

        pinned = base / "pinned"
        fixture.write(pinned)
        official_pin = run_launch(["--model-dir", str(pinned), "--check"])
        expect_fail(official_pin, "fixture first load must still pin official hashes")
        if "unverified copy" not in (official_pin.stderr + official_pin.stdout):
            raise SystemExit(f"official first load must pin the seven-file recipe: {official_pin}")
        if any_plan(pinned):
            raise SystemExit("unverified official copy must not write a passing plan")

        python_dir = base / "python-flag"
        fixture.write(python_dir)
        missing_py = run_launch(["--model-dir", str(python_dir), "--python",
                                 "/no/such/kestrel-python", "--mock-engine", "--check"])
        expect_fail(missing_py, "first load must honor a missing --python interpreter")
        if any_plan(python_dir):
            raise SystemExit("failed --python first load must not write a passing plan")

        wrapper = base / "python-wrapper"
        log = base / "python-wrapper.log"
        wrapper.write_text(
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            f"open({str(log)!r}, 'a').write(' '.join(sys.argv) + '\\n')\n"
            f"os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n"
        )
        wrapper.chmod(0o755)
        honored = run_launch(["--model-dir", str(python_dir), "--python", str(wrapper),
                              "--mock-engine", "--check"])
        if honored.returncode != 0:
            raise SystemExit(f"first load must run with --python: {honored}")
        recorded = log.read_text() if log.is_file() else ""
        if "first_load.py" not in recorded:
            raise SystemExit(f"--python must start the first-load helper: {recorded!r}")
        if not has_plan(python_dir):
            raise SystemExit("--python first load must write the intermediate layer")

        partial = base / "partial"
        fixture.write(partial)
        (partial / "model.lock").write_text("{}\n")
        blocked = run_launch(["--model-dir", str(partial), "--mock-engine", "--check"])
        expect_fail(blocked, "incomplete plan must fail later verify")
        if (partial / "model.lock").read_text() != "{}\n":
            raise SystemExit("incomplete plan must not be rewritten")
        if (partial / "model.kir").exists() or (partial / "execution.kplan").exists():
            raise SystemExit("incomplete plan must not be completed on a later startup")
        try:
            ensure_startup_plan(partial, pin_official=False, inspect=INSPECT)
        except PlanError:
            pass
        else:
            raise SystemExit("incomplete plan must fail Python verify")

        interrupted = base / "interrupted"
        fixture.write(interrupted)
        original_publish = plan_mod._publish
        calls = {"n": 0}

        def boom(path, data):
            original_publish(path, data)
            calls["n"] += 1
            if calls["n"] == 1:
                raise KeyboardInterrupt

        plan_mod._publish = boom
        try:
            try:
                create_startup_plan(interrupted, pin_official=False, inspect=INSPECT)
            except KeyboardInterrupt:
                pass
            else:
                raise SystemExit("interrupted first load must not succeed")
        finally:
            plan_mod._publish = original_publish
        if any_plan(interrupted):
            raise SystemExit("interrupted first load must not leave a partial plan in dest")
        recovered = run_launch(["--model-dir", str(interrupted), "--mock-engine", "--check"])
        if recovered.returncode != 0 or not has_plan(interrupted):
            raise SystemExit(f"later first load must recreate after an interrupted publish: {recovered}")

        leftover = base / "leftover-staging"
        fixture.write(leftover)
        staging = leftover / ".kestrel-first-load-stale"
        staging.mkdir()
        (staging / "model.kir").write_text("{}\n")
        cleaned = run_launch(["--model-dir", str(leftover), "--mock-engine", "--check"])
        if cleaned.returncode != 0 or not has_plan(leftover):
            raise SystemExit(f"leftover staging must not block first load: {cleaned}")

        eintr_dir = base / "eintr"
        fixture.write(eintr_dir)
        preload = base / "eintr_preload.so"
        built = subprocess.run(
            ["gcc", "-shared", "-fPIC", "-o", str(preload),
             str(ROOT / "tests" / "eintr_preload.c"), "-ldl"],
            text=True, capture_output=True)
        if built.returncode != 0:
            raise SystemExit(f"cannot build EINTR preload: {built.stderr}")
        slow = base / "slow_first_load.py"
        slow.write_text(
            "import runpy, sys, time\n"
            "print('first-load: measuring', file=sys.stderr, flush=True)\n"
            "time.sleep(0.2)\n"
            f"sys.argv[0] = {str(ROOT / 'tools' / 'first_load.py')!r}\n"
            f"runpy.run_path({str(ROOT / 'tools' / 'first_load.py')!r}, run_name='__main__')\n"
        )
        eintr = run_launch(
            ["--model-dir", str(eintr_dir), "--mock-engine", "--check"],
            extra_env={
                "LD_PRELOAD": str(preload),
                "KESTREL_FIRST_LOAD": str(slow),
                "KESTREL_TEST_EINTR_READ": "2",
                "KESTREL_TEST_EINTR_WAITPID": "2",
            })
        if eintr.returncode != 0 or not has_plan(eintr_dir):
            raise SystemExit(f"EINTR during first-load read/waitpid must be retried: {eintr}")

        raced = base / "raced"
        fixture.write(raced)
        first_race = run_launch(["--model-dir", str(raced), "--mock-engine", "--check"])
        if first_race.returncode != 0 or not has_plan(raced):
            raise SystemExit(f"race fixture first load must create a plan: {first_race}")
        kept = plan_bytes(raced)
        create_startup_plan(raced, pin_official=False, inspect=INSPECT)
        if plan_bytes(raced) != kept:
            raise SystemExit("a later create must verify the published plan and must not delete it")

        concurrent = base / "concurrent"
        fixture.write(concurrent)
        env = os.environ.copy()
        env["KESTREL_INSPECT"] = str(INSPECT)
        env.pop("KESTREL_PYTHON", None)
        procs = [
            subprocess.Popen(
                [LAUNCH, "--model-dir", str(concurrent), "--mock-engine", "--check"],
                text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
            for _ in range(2)
        ]
        outputs = [proc.communicate() for proc in procs]
        if any(proc.returncode != 0 for proc in procs):
            raise SystemExit(f"concurrent first load must succeed: {outputs}")
        if not has_plan(concurrent):
            raise SystemExit("concurrent first load must leave a complete published plan")
        verify_startup_plan(concurrent, pin_official=False)

        live = base / "live-staging"
        fixture.write(live)
        live_stage = live / ".kestrel-first-load-live"
        live_stage.mkdir()
        (live_stage / "model.kir").write_text("live\n")
        live_ok = run_launch(["--model-dir", str(live), "--mock-engine", "--check"])
        if live_ok.returncode != 0 or not has_plan(live):
            raise SystemExit(f"first load must succeed beside another staging directory: {live_ok}")
        if (live_stage / "model.kir").read_text() != "live\n":
            raise SystemExit("first load must not delete another live staging directory")

        def empty_private_cache(path: Path) -> Path:
            path.mkdir(mode=0o700)
            os.chmod(path, 0o700)
            return path

        def leftover_names(path: Path) -> list[str]:
            return sorted(entry.name for entry in path.iterdir()) if path.is_dir() else []

        def prepare_blocked(model: Path, cache: Path) -> bool:
            prepare = subprocess.run(
                [sys.executable, "-B", str(ROOT / "tools" / "weights.py"), "prepare", str(model),
                 "--build", str(INSPECT.parent), "--cache", str(cache)],
                text=True, capture_output=True)
            text = prepare.stderr + prepare.stdout
            return ("use an empty or previously initialized Kestrel weights cache" in text
                    or "unsafe cache entry" in text)

        pinned_model = base / "pinned-cache-model"
        pinned_cache = empty_private_cache(base / "pinned-cache")
        fixture.write(pinned_model)
        failed_pin = run_launch(["--model-dir", str(pinned_model), "--cache", str(pinned_cache),
                                 "--check"])
        expect_fail(failed_pin, "official pin mismatch with --cache must fail")
        if any_plan(pinned_cache) or any_plan(pinned_model):
            raise SystemExit("hash mismatch cached first load must not write a passing plan")
        leftover = leftover_names(pinned_cache)
        if leftover:
            raise SystemExit(f"hash mismatch cached first load must leave an empty cache: {leftover}")
        if prepare_blocked(pinned_model, pinned_cache):
            raise SystemExit("hash mismatch cached first load must not poison a later prepare cache")

        poisoned = base / "poisoned"
        poison_cache = empty_private_cache(base / "poison-cache")
        fixture.write(poisoned, params_update=lambda params: params["moe"].update(
            experts_fake_quant="nvfp4"))
        failed_cache = run_launch(["--model-dir", str(poisoned), "--cache", str(poison_cache),
                                   "--mock-engine", "--check"])
        expect_fail(failed_cache, "failed cached first load must fail")
        if any_plan(poison_cache) or any_plan(poisoned):
            raise SystemExit("failed cached first load must not write a passing plan")
        leftover = leftover_names(poison_cache)
        if leftover:
            raise SystemExit(f"failed cached first load must leave an empty cache: {leftover}")
        if prepare_blocked(poisoned, poison_cache):
            raise SystemExit("failed first load must not poison a later prepare cache")

        recover_bad = base / "recover-bad"
        recover_good = base / "recover-good"
        recover_cache = empty_private_cache(base / "recover-cache")
        fixture.write(recover_bad, params_update=lambda params: params["moe"].update(
            experts_fake_quant="nvfp4"))
        fixture.write(recover_good)
        failed_recover = run_launch(["--model-dir", str(recover_bad), "--cache", str(recover_cache),
                                     "--mock-engine", "--check"])
        expect_fail(failed_recover, "failed cached first load must fail before recovery")
        recovered = run_launch(["--model-dir", str(recover_good), "--cache", str(recover_cache),
                                "--mock-engine", "--check"])
        if recovered.returncode != 0 or not has_plan(recover_cache):
            raise SystemExit(f"later successful first load must work after a failed cache load: {recovered}")

        interrupted_cache_model = base / "interrupted-cache-model"
        interrupted_cache = empty_private_cache(base / "interrupted-cache")
        fixture.write(interrupted_cache_model)
        original_publish = plan_mod._publish
        calls = {"n": 0}

        def boom_cache(path, data):
            original_publish(path, data)
            calls["n"] += 1
            if calls["n"] == 1:
                raise KeyboardInterrupt

        plan_mod._publish = boom_cache
        try:
            try:
                create_startup_plan(interrupted_cache_model, interrupted_cache,
                                    pin_official=False, inspect=INSPECT)
            except KeyboardInterrupt:
                pass
            else:
                raise SystemExit("interrupted cached first load must not succeed")
        finally:
            plan_mod._publish = original_publish
        leftover = leftover_names(interrupted_cache)
        if leftover or any_plan(interrupted_cache):
            raise SystemExit(f"interrupted cached first load must leave an empty cache: {leftover}")
        recovered_cache = run_launch(["--model-dir", str(interrupted_cache_model),
                                      "--cache", str(interrupted_cache),
                                      "--mock-engine", "--check"])
        if recovered_cache.returncode != 0 or not has_plan(interrupted_cache):
            raise SystemExit(
                f"later first load must recreate after an interrupted cache publish: {recovered_cache}")

        parent = base / "cache-parent"
        parent.mkdir()
        nested_cache = empty_private_cache(parent / "nested-cache")
        nested_model = base / "nested-model"
        fixture.write(nested_model)
        os.chmod(parent, stat.S_IREAD | stat.S_IEXEC)
        try:
            nested = run_launch(["--model-dir", str(nested_model), "--cache", str(nested_cache),
                                 "--mock-engine", "--check"])
            if nested.returncode != 0 or not has_plan(nested_cache):
                raise SystemExit(
                    f"first load must write a writable --cache even if its parent is read-only: {nested}")
        finally:
            os.chmod(parent, stat.S_IRWXU)

        locked = base / "lock-file"
        fixture.write(locked)
        locked_ok = run_launch(["--model-dir", str(locked), "--mock-engine", "--check"])
        if locked_ok.returncode != 0 or not has_plan(locked):
            raise SystemExit(f"first load must succeed with a writable dest lock file: {locked_ok}")
        if (locked / ".kestrel-first-load.lock").exists():
            raise SystemExit("successful first load must remove the dest lock file")

        locked_cache_model = base / "lock-cache-model"
        locked_cache = empty_private_cache(base / "lock-cache")
        fixture.write(locked_cache_model, params_update=lambda params: params["moe"].update(
            experts_fake_quant="nvfp4"))
        failed_lock_cache = run_launch(["--model-dir", str(locked_cache_model),
                                        "--cache", str(locked_cache),
                                        "--mock-engine", "--check"])
        expect_fail(failed_lock_cache, "failed cached first load must fail")
        leftover = leftover_names(locked_cache)
        if leftover:
            raise SystemExit(f"failed cached first load must not leave a lock file: {leftover}")

        symlink_model = base / "lock-symlink-model"
        fixture.write(symlink_model)
        symlink_target = base / "lock-symlink-target"
        symlink_target.write_text("keep\n")
        (symlink_model / ".kestrel-first-load.lock").symlink_to(symlink_target)
        linked = run_launch(["--model-dir", str(symlink_model), "--mock-engine", "--check"])
        expect_fail(linked, "first load must refuse a dest lock symlink")
        if "Traceback" in (linked.stderr + linked.stdout):
            raise SystemExit(f"dest lock symlink must fail without a traceback: {linked}")
        if symlink_target.read_text() != "keep\n":
            raise SystemExit("first load must not follow a dest lock symlink")
        if has_plan(symlink_model):
            raise SystemExit("dest lock symlink must not publish a plan")

        held = base / "held-lock"
        held.mkdir()
        ready = held / "ready"
        release = held / "release"
        entered = held / "entered"
        third_entered = held / "third-entered"
        holder_py = held / "holder.py"
        waiter_py = held / "waiter.py"
        third_py = held / "third.py"
        holder_py.write_text(
            "import sys, time\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from text.plan import _plan_lock\n"
            f"dest = Path({str(held)!r})\n"
            "with _plan_lock(dest):\n"
            f"    Path({str(ready)!r}).write_text('held\\n')\n"
            f"    while not Path({str(release)!r}).exists():\n"
            "        time.sleep(0.05)\n"
        )
        waiter_py.write_text(
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from text.plan import _plan_lock\n"
            f"dest = Path({str(held)!r})\n"
            "try:\n"
            "    with _plan_lock(dest):\n"
            f"        Path({str(entered)!r}).write_text('entered\\n')\n"
            "except KeyboardInterrupt:\n"
            "    raise SystemExit(130)\n"
        )
        third_py.write_text(
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from text.plan import _plan_lock\n"
            f"dest = Path({str(held)!r})\n"
            "with _plan_lock(dest):\n"
            f"    Path({str(third_entered)!r}).write_text('entered\\n')\n"
        )
        holder = subprocess.Popen([sys.executable, "-B", str(holder_py)])
        third = None
        try:
            for _ in range(100):
                if ready.exists():
                    break
                time.sleep(0.05)
            else:
                raise SystemExit("lock holder did not acquire the dest lock")
            waiter = subprocess.Popen([sys.executable, "-B", str(waiter_py)])
            time.sleep(0.3)
            waiter.send_signal(signal.SIGINT)
            waiter.wait(timeout=5)
            lock_path = held / ".kestrel-first-load.lock"
            if not lock_path.exists():
                raise SystemExit("interrupted lock waiter must not unlink the holder lock")
            if entered.exists():
                raise SystemExit("interrupted lock waiter must not enter the dest lock")
            probe = os.open(lock_path, os.O_RDWR)
            try:
                import fcntl
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise SystemExit("interrupted lock waiter must leave the holder lock exclusive")
            finally:
                os.close(probe)
            third = subprocess.Popen([sys.executable, "-B", str(third_py)])
            time.sleep(0.3)
            if third_entered.exists() or third.poll() is not None:
                raise SystemExit(
                    "third process must not enter the dest lock until the holder leaves")
            if not lock_path.exists():
                raise SystemExit("holder lock must remain until the holder leaves")
            release.write_text("go\n")
            holder.wait(timeout=5)
            for _ in range(100):
                if third_entered.exists():
                    break
                time.sleep(0.05)
            else:
                raise SystemExit("third process must enter after the holder leaves")
            if third.wait(timeout=5) != 0:
                raise SystemExit("third process must leave the dest lock cleanly")
        finally:
            release.write_text("go\n")
            holder.wait(timeout=5)
            if third is not None and third.poll() is None:
                third.kill()
                third.wait(timeout=5)
        if holder.returncode != 0:
            raise SystemExit(f"lock holder must exit cleanly: {holder.returncode}")
        if (held / ".kestrel-first-load.lock").exists():
            raise SystemExit("lock holder must remove the dest lock file")

        original_flock = plan_mod._flock
        interrupt_open_cache = empty_private_cache(base / "interrupt-open-cache")
        interrupt_open_model = base / "interrupt-open-model"
        fixture.write(interrupt_open_model)
        interrupted_open = {"done": False}

        def interrupt_before_lock(fd, op):
            if not interrupted_open["done"] and op == plan_mod.fcntl.LOCK_EX:
                interrupted_open["done"] = True
                raise KeyboardInterrupt
            return original_flock(fd, op)

        plan_mod._flock = interrupt_before_lock
        try:
            try:
                with plan_mod._plan_lock(interrupt_open_cache):
                    raise SystemExit("interrupted lock open must not enter")
            except KeyboardInterrupt:
                pass
            else:
                raise SystemExit("interrupted lock open must raise")
        finally:
            plan_mod._flock = original_flock
        leftover = leftover_names(interrupt_open_cache)
        if leftover:
            raise SystemExit(f"interrupted lock open must leave an empty cache: {leftover}")
        recovered_open = run_launch(["--model-dir", str(interrupt_open_model),
                                     "--cache", str(interrupt_open_cache),
                                     "--mock-engine", "--check"])
        if recovered_open.returncode != 0 or not has_plan(interrupt_open_cache):
            raise SystemExit(
                f"later first load must succeed after an interrupted lock open: {recovered_open}")
        interrupt_open_prepare = empty_private_cache(base / "interrupt-open-prepare")
        interrupted_open["done"] = False
        plan_mod._flock = interrupt_before_lock
        try:
            try:
                with plan_mod._plan_lock(interrupt_open_prepare):
                    raise SystemExit("interrupted lock open must not enter")
            except KeyboardInterrupt:
                pass
            else:
                raise SystemExit("interrupted lock open must raise")
        finally:
            plan_mod._flock = original_flock
        leftover = leftover_names(interrupt_open_prepare)
        if leftover:
            raise SystemExit(
                f"interrupted lock open must leave an empty prepare cache: {leftover}")
        if prepare_blocked(interrupt_open_model, interrupt_open_prepare):
            raise SystemExit("interrupted lock open must not poison a later prepare cache")

        interrupt_flock_cache = empty_private_cache(base / "interrupt-flock-cache")
        interrupt_flock_model = base / "interrupt-flock-model"
        fixture.write(interrupt_flock_model)
        interrupted_flock = {"done": False}

        def interrupt_after_lock(fd, op):
            original_flock(fd, op)
            if not interrupted_flock["done"] and op == plan_mod.fcntl.LOCK_EX:
                interrupted_flock["done"] = True
                raise KeyboardInterrupt

        plan_mod._flock = interrupt_after_lock
        try:
            try:
                with plan_mod._plan_lock(interrupt_flock_cache):
                    raise SystemExit("interrupted lock acquire must not enter")
            except KeyboardInterrupt:
                pass
            else:
                raise SystemExit("interrupted lock acquire must raise")
        finally:
            plan_mod._flock = original_flock
        leftover = leftover_names(interrupt_flock_cache)
        if leftover:
            raise SystemExit(f"interrupted lock acquire must leave an empty cache: {leftover}")
        recovered_flock = run_launch(["--model-dir", str(interrupt_flock_model),
                                      "--cache", str(interrupt_flock_cache),
                                      "--mock-engine", "--check"])
        if recovered_flock.returncode != 0 or not has_plan(interrupt_flock_cache):
            raise SystemExit(
                f"later first load must succeed after an interrupted lock acquire: {recovered_flock}")
        interrupt_flock_prepare = empty_private_cache(base / "interrupt-flock-prepare")
        interrupted_flock["done"] = False
        plan_mod._flock = interrupt_after_lock
        try:
            try:
                with plan_mod._plan_lock(interrupt_flock_prepare):
                    raise SystemExit("interrupted lock acquire must not enter")
            except KeyboardInterrupt:
                pass
            else:
                raise SystemExit("interrupted lock acquire must raise")
        finally:
            plan_mod._flock = original_flock
        leftover = leftover_names(interrupt_flock_prepare)
        if leftover:
            raise SystemExit(
                f"interrupted lock acquire must leave an empty prepare cache: {leftover}")
        if prepare_blocked(interrupt_flock_model, interrupt_flock_prepare):
            raise SystemExit("interrupted lock acquire must not poison a later prepare cache")

        held_open = base / "held-open-lock"
        held_open.mkdir()
        held_open_ready = held_open / "ready"
        held_open_release = held_open / "release"
        held_open_holder_py = held_open / "holder.py"
        held_open_holder_py.write_text(
            "import sys, time\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from text.plan import _plan_lock\n"
            f"dest = Path({str(held_open)!r})\n"
            "with _plan_lock(dest):\n"
            f"    Path({str(held_open_ready)!r}).write_text('held\\n')\n"
            f"    while not Path({str(held_open_release)!r}).exists():\n"
            "        time.sleep(0.05)\n"
        )
        held_open_holder = subprocess.Popen([sys.executable, "-B", str(held_open_holder_py)])
        try:
            for _ in range(100):
                if held_open_ready.exists():
                    break
                time.sleep(0.05)
            else:
                raise SystemExit("lock holder did not acquire the dest lock")
            interrupted_open["done"] = False
            plan_mod._flock = interrupt_before_lock
            try:
                try:
                    with plan_mod._plan_lock(held_open):
                        raise SystemExit("interrupted waiter open must not enter")
                except KeyboardInterrupt:
                    pass
                else:
                    raise SystemExit("interrupted waiter open must raise")
            finally:
                plan_mod._flock = original_flock
            held_open_lock = held_open / ".kestrel-first-load.lock"
            if not held_open_lock.exists():
                raise SystemExit("interrupted lock open must not unlink the holder lock")
            probe = os.open(held_open_lock, os.O_RDWR)
            try:
                try:
                    plan_mod.fcntl.flock(probe, plan_mod.fcntl.LOCK_EX | plan_mod.fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise SystemExit(
                        "interrupted lock open must leave the holder lock exclusive")
            finally:
                os.close(probe)
        finally:
            held_open_release.write_text("go\n")
            held_open_holder.wait(timeout=5)
        if held_open_holder.returncode != 0:
            raise SystemExit(
                f"lock holder must exit cleanly after interrupted open: {held_open_holder.returncode}")

    print("PASS first load")


if __name__ == "__main__":
    main()
