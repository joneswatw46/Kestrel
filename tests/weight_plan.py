"""Offline TASK-032 tests. Only the GPU boundary and tiny recipe are substituted."""
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import fixture
import official
from budget_fixture import (duplicate_fields, excess_cache_writes, impossible_trials, inconsistent_budgets, invalid_gpu_rows,
                            invalid_memory_fields, invalid_memory_readings, invalid_preloads,
                            inactive_phase_trials, inverted_timings, scale_recovery_cases)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import weights as w

BUILD = Path(sys.argv.pop(1)).resolve().parent
GPU = dict(uuid="GPU-test", name="test", sm="12.0", driver="test")


class WeightPlan(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root, self.cache = self.base / "source", self.base / "cache"
        self.root.mkdir()
        # The general loader fixture includes an FP32 overflow stress case.
        # Keep it for rejection below and use a finite group for the happy path.
        scales = (*fixture.DATA[fixture.S][:3], bytes([0, 127, 130, 12]))
        with patch.dict(fixture.DATA, {fixture.S: scales}):
            fixture.write(self.root)
        self.binary = self.base / "kestrel-sm120"
        self.binary.write_bytes(b"fake for offline tests")
        (self.base / "kestrel-inspect").symlink_to(BUILD / "kestrel-inspect")
        self.hashes = self.hashes_now()
        self.total = sum(len(d) for _, _, _, d in fixture.DATA.values())
        substitute = patch.multiple(w, TOTAL=self.total, COUNT=len(fixture.DATA), MX=1,
                                    recipe=lambda: self.hashes)
        substitute.start()
        self.addCleanup(substitute.stop)

    def hashes_now(self):
        return {p.name: w.digest(p.read_bytes()) for p in self.root.iterdir()}

    def invoke(self, action, *extra):
        return w.main([action, str(self.root), "--build", str(self.base),
                       "--cache", str(self.cache), *extra])

    def test_recipe(self):
        self.assertEqual(w.REV, official.REV)
        self.assertIn(w.REPO, official.URL)
        self.assertEqual(len(PRODUCTION), 7)
        self.assertIn("tekken.json", PRODUCTION)
        packed = self.base / "converted.basalt"
        packed.write_bytes(b"pack")
        with self.assertRaisesRegex(ValueError, r"\.basalt"):
            w.refuse_converted(packed)
        (self.root / "extra.basalt").write_bytes(b"pack")
        with self.assertRaisesRegex(ValueError, r"\.basalt"):
            self.invoke("scan")
        (self.root / "extra.basalt").unlink()
        # Production CLI has no way to label a synthetic recipe as verified.
        r = subprocess.run([sys.executable, "-B", w.__file__, "prepare", self.root,
                            "--build", BUILD, "--cache", self.cache], capture_output=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(b"consolidated-", r.stderr)
        self.assertFalse(self.cache.exists())

    def test_ir_and_layout(self):
        self.assertEqual(self.invoke("scan")["scope"], "metadata-only")
        self.assertFalse(self.cache.exists())
        for mode in "ABC":
            result = self.invoke("prepare", "--mode", mode)
            self.assertEqual(result["samples"], [fixture.W])
            ir = json.loads((self.cache / "model.kir").read_bytes())["tensors"]
            for name, (shard, dtype, shape, data) in fixture.DATA.items():
                row = ir[name]
                start = row["offset"]
                self.assertEqual((row["dtype"], row["shape"], row["shard"]), (dtype, shape, shard))
                if name == fixture.S:
                    data = bytes([0, 127, 130, 12])
                self.assertEqual((self.root / shard).read_bytes()[start:start+row["size"]], data)
            self.assertEqual(ir[fixture.W]["scale"], fixture.S)
            self.assertEqual(ir[fixture.P]["scale"], fixture.Q)
            self.assertEqual(ir[fixture.W]["format"], "MXFP4-E2M1")
            self.assertEqual(ir[fixture.P]["format"], "BF16+FP8-qscale")
            self.assertEqual(ir[fixture.B]["format"], "BF16")
            self.assertEqual(ir[fixture.S]["format"], "UE8M0")
            self.assertEqual(ir[fixture.Q]["format"], "F32-pow2")
            plan = json.loads((self.cache / "execution.kplan").read_bytes())
            self.assertEqual((plan["index_cache"], plan["page_cache"]), (mode != "A", mode == "C"))
            self.assertEqual(plan["kernel"], "kestrel-basalt/mistral5/bf16-mxfp4")
            self.assertEqual(plan["revision"], w.REV)
            self.assertEqual(plan["sm"], 120)
            self.assertEqual(plan["rank"], 0)
            self.assertEqual(plan["kernels"]["experts"], "basalt.mistral5.mxfp4")
            self.assertEqual(plan["kernels"]["projections"], "basalt.mistral5.bf16")
            self.assertEqual(plan["kernels"]["restore"], "official.qscale_weight")
            self.assertEqual(plan["defaults"]["kernel"], plan["kernel"])
            self.assertEqual(plan["defaults"]["context"], "sm120-tp1-rank0")
            self.assertEqual(plan["defaults"]["rewrite"], "none")
            self.assertNotIn("mxfp8", plan["kernel"])
            kir = json.loads((self.cache / "model.kir").read_bytes())
            layout = kir["layout"]
            self.assertEqual(layout["group_values"], 32)
            self.assertEqual(layout["mxfp4"]["nibble_pairing"], "low-nibble-even")
            self.assertEqual(layout["mxfp4"]["scale_placement"], "sidecar")
            self.assertEqual(layout["restore"]["math"], "div-e4m3-mul")
            self.assertEqual(layout["restore"]["output"], "BF16")
            self.assertEqual(layout["rewrite"], "none")
            self.assertEqual(kir["source_order"][0], fixture.W)
            self.assertNotEqual(kir["source_order"], sorted(kir["source_order"]))
            self.assertEqual(plan["layout"], layout)
            self.assertEqual(plan["layout_id"], kir["layout_id"])
        self.assertEqual(self.hashes, self.hashes_now())

    def test_budget(self):
        self.invoke("prepare")
        options = ("--context", "262144", "--slots", "6", "--extra-bytes", "0",
                   "--reserve-bytes", "268435456")
        real = subprocess.check_output
        required = 72181364632
        report = dict(weights=63283852200, pages=8204058624, tables=393216,
                      delta=379846656, per_slot=1438179496, required=required)
        def run(cmd, **kwargs):
            if cmd[2] != "budget":
                return real(cmd, **kwargs)
            self.assertEqual(cmd[3:], ["262144", "6", "0", "268435456"])
            return raw_report
        receipt = self.cache / "validation.json"
        before = receipt.read_bytes()
        raw_report = w.encode(report)
        with patch.object(w, "hardware", return_value=GPU), patch.object(
                subprocess, "check_output", side_effect=run), patch.object(w, "free_memory") as free:
            free.return_value = (required, 4 << 20)
            result = self.invoke("budget", *options)
            self.assertEqual((result["margin_bytes"], result["scope"]), (0, "preload-estimate-only"))
            for bad in inconsistent_budgets(report, 6):
                raw_report = w.encode(bad)
                with self.subTest(report=bad), self.assertRaisesRegex(ValueError, "budget report"):
                    self.invoke("budget", *options)
            for raw_report in duplicate_fields(w.encode(report)):
                with self.subTest(raw=raw_report), self.assertRaisesRegex(ValueError, "duplicate JSON"):
                    self.invoke("budget", *options)
            raw_report = w.encode(report)
            free.return_value = (required-1, 4 << 20)
            with self.assertRaisesRegex(ValueError, "VRAM"):
                self.invoke("budget", *options)
            free.return_value = (required, (4 << 20)-1)
            with self.assertRaisesRegex(ValueError, "host staging"):
                self.invoke("budget", *options)
            with patch.object(w, "scan", return_value={}), self.assertRaisesRegex(ValueError, "KIR"):
                self.invoke("budget", *options)
            with patch.object(w, "hardware", side_effect=[GPU, dict(GPU, uuid="other")]), \
                    self.assertRaisesRegex(ValueError, "changed during budget"):
                self.invoke("budget", *options)
        self.assertEqual(receipt.read_bytes(), before)
        for extra in (("--mode", "C"), ("--slots", "0"), ("--extra-bytes", "-1"),
                      ("--context", "262145"), ("--reuse",)):
            with self.assertRaises(SystemExit):
                self.invoke("budget", *options, *extra)
        with self.assertRaises(subprocess.CalledProcessError):
            real([BUILD / "kestrel-inspect", self.root, "budget", "1", "1", "0", "0"])

    def test_budget_distinguishes_32k_from_greedy(self):
        self.invoke("prepare")
        real = subprocess.check_output
        report = dict(weights=63283852200, pages=170917888, tables=8192, delta=63307776,
                      per_slot=240779428, required=63793067084)
        def run(cmd, **kwargs):
            return w.encode(report) if cmd[2] == "budget" else real(cmd, **kwargs)
        with patch.object(w, "hardware", return_value=GPU):
            with patch.object(subprocess, "check_output", side_effect=run):
                with patch.object(w, "free_memory",
                                  return_value=(63793067088, 4 << 20)) as free:
                    args = ("budget", "--context", "32768", "--slots", "1",
                            "--extra-bytes", "0", "--reserve-bytes", "268435456")
                    with self.assertRaisesRegex(ValueError, "invalid budget report"):
                        self.invoke(*args)
                    free.assert_not_called()
                    report["per_slot"] += 4
                    report["required"] += 4
                    result = self.invoke(*args)
                    self.assertEqual(result["margin_bytes"], 0)

    def test_budget_table_growth_after_32k(self):
        self.invoke("prepare")
        receipt = (self.cache / "validation.json").read_bytes()
        report = {
            "weights": 63283852200,
            "pages": 171001344,
            "tables": 8192,
            "delta": 63307776,
            "per_slot": 240862892,
            "required": 63524715092,
        }
        real = subprocess.check_output

        def run(cmd, **kwargs):
            if cmd[2] == "budget":
                return w.encode(report)
            return real(cmd, **kwargs)

        with patch.object(w, "hardware", return_value=GPU):
            with patch.object(subprocess, "check_output", side_effect=run):
                with patch.object(w, "free_memory", return_value=(63524715348, 4 << 20)) as free:
                    with self.assertRaisesRegex(ValueError, "invalid budget report"):
                        self.invoke("budget", "--context", "32769", "--slots", "1", "--extra-bytes", "0", "--reserve-bytes", "0")
                    free.assert_not_called()
                    self.assertEqual((self.cache / "validation.json").read_bytes(), receipt)
                    report.update(tables=8448, per_slot=240863148, required=63524715348)
                    result = self.invoke("budget", "--context", "32769", "--slots", "1", "--extra-bytes", "0", "--reserve-bytes", "0")
                    self.assertEqual(result["margin_bytes"], 0)
                    free.assert_called_once()
                    self.assertEqual((self.cache / "validation.json").read_bytes(), receipt)

    def test_budget_physical_rows(self):
        self.invoke("prepare")
        receipt = self.cache / "validation.json"
        before = receipt.read_bytes()
        real = subprocess.check_output

        def run(cmd, **kwargs):
            if cmd[2] != "budget":
                return real(cmd, **kwargs)
            self.assertEqual(cmd[3:], [str(context), str(slots), "0", "0"])
            # A legacy inspector can return consistent byte totals even when
            # the shared pool cannot be addressed by the attention kernel.
            return w.encode(dict(weights=63_283_852_200, pages=slots * pages * 83_456,
                                 tables=slots * 256, delta=slots * 63_307_776,
                                 per_slot=per_slot, required=required))

        with patch.object(w, "hardware", return_value=GPU), patch.object(
                subprocess, "check_output", side_effect=run), patch.object(w, "free_memory") as free:
            # Three pages per slot leave two unused pages. Four fit exactly.
            for context, pages, last in ((33, 3, 44_739_242), (49, 4, 33_554_432)):
                per_slot = 69_722_280 + pages * 83_456 + 256
                for slots in (last + 1, last):
                    required = 63_283_852_200 + slots * per_slot
                    free.reset_mock()
                    free.return_value = (required, 4 << 20)
                    options = ("--context", str(context), "--slots", str(slots),
                               "--extra-bytes", "0", "--reserve-bytes", "0")
                    if slots > last:
                        with self.assertRaisesRegex(ValueError, "physical KV row index"):
                            self.invoke("budget", *options)
                        free.assert_not_called()
                    else:
                        self.assertEqual(self.invoke("budget", *options)["margin_bytes"], 0)
        self.assertEqual(receipt.read_bytes(), before)

    def test_budget_score_boundary(self):
        slots, extra, reserve = 2, 13, 17
        self.invoke("prepare")
        receipt = self.cache / "validation.json"
        before = receipt.read_bytes()
        staging = 4 << 20
        real = subprocess.check_output
        reports = {}
        cases = ((2047, 128, 512, 0), (2048, 128, 512, 0), (2049, 129, 768, 8196))
        raw_report = b""
        expected_tail = []

        def run(cmd, **kwargs):
            if cmd[2] != "budget":
                return real(cmd, **kwargs)
            self.assertEqual(cmd[3:], expected_tail)
            return raw_report

        with patch.object(w, "hardware", return_value=GPU), patch.object(
                subprocess, "check_output", side_effect=run), patch.object(w, "free_memory") as free:
            for context, page_count, tables_per_slot, score in cases:
                pages_per_slot = page_count * 83_456
                per_slot = (69_681_184 + 16_452 + 24_644
                            + pages_per_slot + tables_per_slot + score)
                required = 63_283_852_200 + slots * per_slot + extra + reserve
                report = dict(weights=63_283_852_200,
                              pages=slots * pages_per_slot,
                              tables=slots * tables_per_slot,
                              delta=32 * 247_296 * 8 * slots,
                              per_slot=per_slot, required=required)
                reports[context] = report
                expected_tail = [str(context), str(slots), str(extra), str(reserve)]
                raw_report = w.encode(report)
                free.return_value = (required, staging)
                result = self.invoke("budget", "--context", str(context),
                                     "--slots", str(slots),
                                     "--extra-bytes", str(extra),
                                     "--reserve-bytes", str(reserve))
                self.assertEqual((result["margin_bytes"], result["scope"]),
                                 (0, "preload-estimate-only"))

            for context, score_change in ((2049, -8196), (2048, 8192)):
                expected_tail = [str(context), str(slots), str(extra), str(reserve)]
                expected = reports[context]
                wrong_per_slot = expected["per_slot"] + score_change
                wrong_required = (63_283_852_200 + slots * wrong_per_slot
                                  + extra + reserve)
                raw_report = w.encode(dict(expected, per_slot=wrong_per_slot,
                                           required=wrong_required))
                with self.subTest(context=context, score_change=score_change):
                    with self.assertRaisesRegex(ValueError, "invalid budget report"):
                        self.invoke("budget", "--context", str(context),
                                    "--slots", str(slots),
                                    "--extra-bytes", str(extra),
                                    "--reserve-bytes", str(reserve))
                    raw_report = w.encode(expected)
                    free.return_value = (expected["required"], staging)
                    result = self.invoke("budget", "--context", str(context),
                                         "--slots", str(slots),
                                         "--extra-bytes", str(extra),
                                         "--reserve-bytes", str(reserve))
                    self.assertEqual(result["margin_bytes"], 0)
        self.assertEqual(receipt.read_bytes(), before)

    def test_budget_plan_changed_during_memory_read(self):
        self.invoke("prepare")
        receipt_path = self.cache / "validation.json"
        receipt = receipt_path.read_bytes()
        args = ("budget", "--context", "32768", "--slots", "1",
                "--extra-bytes", "0", "--reserve-bytes", "0")
        real = subprocess.check_output

        def run(cmd, **kw):
            if cmd[2] == "budget":
                return w.encode(dict(
                    weights=63283852200, pages=170917888, tables=8192,
                    delta=63307776, per_slot=240779432,
                    required=63524631632))
            return real(cmd, **kw)

        with patch.object(w, "hardware", return_value=GPU), \
                patch.object(subprocess, "check_output", side_effect=run):
            for name in ("execution.kplan", "model.kir", "model.lock"):
                path = self.cache / name
                original = path.read_bytes()
                calls = []

                def read(gpu):
                    calls.append(gpu)
                    path.write_bytes(b"{}")
                    return (63524631632, 4 << 20)

                try:
                    with patch.object(w, "free_memory", side_effect=read):
                        with self.assertRaises(ValueError):
                            self.invoke(*args)
                    self.assertEqual(len(calls), 1)
                finally:
                    path.write_bytes(original)
                self.assertEqual(receipt_path.read_bytes(), receipt)

            with patch.object(w, "free_memory",
                              return_value=(63524631632, 4 << 20)):
                result = self.invoke(*args)
            margin = result["margin_bytes"] if isinstance(result, dict) \
                else result.margin_bytes
            self.assertEqual(margin, 0)
            self.assertEqual(receipt_path.read_bytes(), receipt)

    def test_free_memory(self):
        for gpu, host in invalid_memory_readings():
            with self.subTest(gpu=gpu, host=host), patch.object(
                    subprocess, "check_output", return_value=gpu), patch.object(
                    Path, "read_text", return_value=host), self.assertRaises(ValueError):
                w.free_memory(GPU)
        with patch.object(subprocess, "check_output", return_value="42000\n") as query, \
                patch.object(Path, "read_text", return_value="MemAvailable:  1024 kB\n"):
            self.assertEqual(w.free_memory(GPU), (42000 << 20, 1024 << 10))
            self.assertIn("--id=GPU-test", query.call_args.args[0])
            query.return_value = "40\n40\n"
            with self.assertRaises(ValueError):
                w.free_memory(GPU)

    def test_bad_configuration(self):
        fixture.write(self.root, "config")
        with self.assertRaises(subprocess.CalledProcessError):
            self.invoke("scan")

    def test_invalid_scales(self):
        fixture.write(self.root)
        self.hashes = self.hashes_now()
        with self.assertRaisesRegex(ValueError, "overflow"):
            self.invoke("prepare")
        for name, raw in [(fixture.S, bytes([255, 127, 254, 12])), (fixture.Q, bytes(8))]:
            with patch.dict(fixture.DATA, {name: (*fixture.DATA[name][:3], raw)}):
                fixture.write(self.root)
                self.hashes = self.hashes_now()
                with self.assertRaisesRegex(ValueError, "NaN|invalid qscale"):
                    self.invoke("prepare")
                self.assertFalse((self.cache / "execution.kplan").exists())

    def test_bad_reorder(self):
        real = subprocess.check_output
        self.invoke("prepare")

        def bad(cmd, **kwargs):
            data = real(cmd, **kwargs)
            return bytes([data[0] ^ 1]) + data[1:] if "blocks" in cmd else data

        with patch.object(subprocess, "check_output", bad), self.assertRaisesRegex(ValueError, "roundtrip"):
            self.invoke("prepare")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.invoke("verify", "--immutable")

    def test_stale_source(self):
        self.invoke("prepare")
        shard = self.root / fixture.A
        st = shard.stat()
        raw = shard.read_bytes()
        shard.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.invoke("verify", "--immutable")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.invoke("prepare")
        shard.rename(self.base / "old")
        shard.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.invoke("verify")
        self.invoke("prepare")
        self.root = self.root.rename(self.base / "moved")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.invoke("verify")
        self.invoke("prepare")
        (self.root / fixture.A).rename(self.base / "outside")
        with self.assertRaises(FileNotFoundError):
            self.invoke("verify")
        (self.root / fixture.A).symlink_to(self.base / "outside")
        with self.assertRaisesRegex(ValueError, "regular"):
            self.invoke("prepare")

    def test_cache_isolation(self):
        self.cache = self.root / "unsafe"
        with self.assertRaisesRegex(ValueError, "separate"):
            self.invoke("prepare")
        self.assertFalse(self.cache.exists())
        self.cache = self.base / "safe"
        self.invoke("prepare")
        fd = os.open(self.cache, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.invoke("prepare")
        finally:
            os.close(fd)
        (self.cache / "foreign").symlink_to(self.root / fixture.A)
        with self.assertRaisesRegex(ValueError, "unsafe"):
            self.invoke("prepare")
        self.assertEqual(self.hashes, self.hashes_now())

    def test_busy_cache_retry(self):
        self.assertEqual(self.invoke("prepare").get("scope"), "host-deep")
        snap = {p.name: p.read_bytes() for p in self.cache.iterdir()}
        fd = os.open(self.cache, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(w, "hardware") as mock:
                with self.assertRaises(BlockingIOError):
                    self.invoke("verify", "--immutable")
                mock.assert_not_called()
                self.assertEqual(snap, {p.name: p.read_bytes() for p in self.cache.iterdir()})
                with self.assertRaises(BlockingIOError):
                    self.invoke("budget", "--context", "262144", "--slots", "6", "--extra-bytes", "0", "--reserve-bytes", "268435456")
                mock.assert_not_called()
                self.assertEqual(snap, {p.name: p.read_bytes() for p in self.cache.iterdir()})
        finally:
            os.close(fd)
        self.assertEqual(self.invoke("prepare").get("scope"), "host-deep")
        self.assertEqual(self.hashes_now(), self.hashes)

    def test_hardlinked_cache_retry(self):
        initial = self.invoke("prepare")
        self.assertEqual(initial["scope"], "host-deep")
        cache_names = (
            "model.kir",
            "model.lock",
            "execution.kplan",
            "validation.json",
        )
        for name in cache_names:
            cache_path = self.cache / name
            self.assertTrue(cache_path.is_file())

        for name in cache_names:
            with self.subTest(filename=name):
                cache_path = self.cache / name
                snapshot = {
                    entry.name: entry.read_bytes()
                    for entry in self.cache.iterdir()
                    if entry.is_file()
                }
                link_path = self.base / f"{name}.outside-link"
                try:
                    os.link(cache_path, link_path)

                    with self.assertRaisesRegex(ValueError, "unsafe cache entry"):
                        self.invoke("prepare")
                    with self.assertRaisesRegex(ValueError, "unsafe cache entry"):
                        self.invoke("verify", "--immutable")

                    self.assertEqual(link_path.read_bytes(), snapshot[name])
                    self.assertEqual(
                        {
                            entry.name: entry.read_bytes()
                            for entry in self.cache.iterdir()
                            if entry.is_file()
                        },
                        snapshot,
                    )
                finally:
                    if link_path.exists():
                        link_path.unlink()

                retry = self.invoke("prepare")
                self.assertEqual(retry["scope"], "host-deep")
                self.assertEqual(self.hashes_now(), self.hashes)

    def test_foreign_cache(self):
        self.cache.mkdir(mode=0o700)
        other = self.cache / "model.lock"
        other.write_bytes(b"unrelated")
        with self.assertRaisesRegex(ValueError, "empty"):
            self.invoke("prepare")
        self.assertEqual(other.read_bytes(), b"unrelated")

    def test_change_during_prepare(self):
        original = w.deep

        def swap(*args):
            samples = original(*args)
            (self.root / fixture.Z).rename(self.base / "old")
            (self.root / fixture.Z).write_bytes((self.base / "old").read_bytes())
            return samples

        with patch.object(w, "deep", swap), self.assertRaisesRegex(ValueError, "replaced"):
            self.invoke("prepare")
        self.assertFalse((self.cache / "execution.kplan").exists())

    def test_duplicate_lock_fields(self):
        self.invoke("prepare")
        lock = self.cache / "model.lock"
        original = lock.read_bytes()
        for bad in duplicate_fields(original):
            lock.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "duplicate JSON"):
                self.invoke("verify", "--immutable")
        nested = original.replace(b'"location":{', b'"location":{"root":null,', 1)
        self.assertNotEqual(original, nested)
        lock.write_bytes(nested)
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            self.invoke("verify", "--immutable")

    def test_corruption(self):
        for item in ["model.lock", "model.kir", "execution.kplan"]:
            self.invoke("prepare")
            (self.cache / item).write_bytes(b"{}")
            with self.assertRaises(ValueError):
                self.invoke("verify")
        self.invoke("prepare")
        with self.assertRaises(ValueError):
            self.invoke("verify", "--mode", "C")
        with patch.object(w, "REV", "different"), self.assertRaisesRegex(ValueError, "stale"):
            self.invoke("verify")

    def ready_fields(self):
        return ("hit=0 pages=0 index_ms=0.5 init_ms=1 io_ms=2 cache_ms=0 publish_ms=0 "
                f"layout_ms=0 h2d_ms=1 payload={self.total} cache_read=0 written=0 "
                "rss_kib=1024 storage_read=0")

    def test_gpu_result(self):
        ready = (f"mode=A ready_ms=7 sent={self.total} {self.ready_fields()} "
                 "free_before=900000000 free_after=100000000 capacity=1000000000")
        check = f"exact_values={w.EXACT} verified_bytes={self.total}"
        with patch.object(w, "hardware", return_value=GPU):
            self.invoke("prepare")
            with patch.object(subprocess, "check_output", return_value=ready+"\n"+check) as call:
                self.assertFalse(self.invoke("verify")["reused"])
                self.assertTrue(self.invoke("verify", "--reuse", "--immutable")["reused"])
                call.assert_called_once_with([self.binary.resolve(), self.root.resolve(),
                                              self.cache.resolve(), "A", w.REV], text=True)
            self.binary.write_bytes(b"updated")
            with self.assertRaisesRegex(ValueError, "matching"):
                self.invoke("verify", "--reuse")
            self.binary.write_bytes(b"fake for offline tests")
            with patch.object(w, "hardware", return_value=dict(GPU, driver="new")), self.assertRaises(ValueError):
                self.invoke("verify", "--reuse")
            for output in (ready, ready+"\n"+check+"0", ready.replace("7 ", "nan ")+"\n"+check,
                           ready.replace("A", "B")+"\n"+check, ready+"\nexact_values=1 verified_bytes=1",
                           ready+"\v"+check, ready.replace(" ", "\xa0", 1)+"\n"+check,
                           ready+" verified_bytes=0\n"+check, ready+" exact_values=0\n"+check,
                           ready.replace("hit=0", "hit=2")+"\n"+check,
                           ready.replace("pages=0", "pages=117")+"\n"+check,
                           ready.replace(f"payload={self.total}", "payload=0")+"\n"+check,
                           ready.replace("cache_read=0", "cache_read=-1")+"\n"+check,
                           ready.replace("rss_kib=1024", "rss_kib=0")+"\n"+check,
                           ready.replace("index_ms=0.5", "index_ms=nan")+"\n"+check,
                           ready.replace("h2d_ms=1", "h2d_ms=inf")+"\n"+check,
                           ready.replace("io_ms=2 ", "")+"\n"+check):
                with patch.object(subprocess, "check_output", return_value=output), self.assertRaises(ValueError):
                    self.invoke("verify")
                with self.assertRaisesRegex(ValueError, "matching"):
                    self.invoke("verify", "--reuse")

    def test_failed_preload_exit_retry(self):
        self.invoke("prepare")
        ok = f"mode=A ready_ms=7 sent={self.total} {self.ready_fields()} free_before=900000000 free_after=100000000 capacity=1000000000\nexact_values={w.EXACT} verified_bytes={self.total}"
        failed = subprocess.CalledProcessError(17, "binary")
        with patch.object(w, "hardware", return_value=GPU), patch.object(
            subprocess, "check_output", side_effect=[ok, failed, ok]
        ) as call:
            result = self.invoke("verify")
            self.assertFalse(result["reused"])
            with self.assertRaises(subprocess.CalledProcessError) as raised:
                self.invoke("verify")
            self.assertIs(raised.exception, failed)
            self.assertEqual(raised.exception.returncode, 17)
            validation = json.loads((self.cache / "validation.json").read_bytes())
            self.assertEqual(validation, {"status": "pending"})
            calls_before_reuse = call.call_count
            with self.assertRaisesRegex(ValueError, "matching"):
                self.invoke("verify", "--reuse")
            self.assertEqual(call.call_count, calls_before_reuse)
            with self.assertRaisesRegex(ValueError, "matching"):
                self.invoke("verify", "--reuse", "--immutable")
            self.assertEqual(call.call_count, calls_before_reuse)
            retried = self.invoke("verify")
            self.assertFalse(retried["reused"])
            reused = self.invoke("verify", "--reuse")
            self.assertTrue(reused["reused"])
            self.assertEqual(call.call_count, 3)
        self.assertEqual(self.hashes_now(), self.hashes)

    def test_exact_preload_order(self):
        fields = dict(token.split("=") for token in self.ready_fields().split())
        fields.update(mode="A", sent=self.total, ready_ms="7", free_before=900000000,
                      free_after=100000000, capacity=1000000000)
        check = f"exact_values={w.EXACT} verified_bytes={self.total}"
        for row in inverted_timings(fields):
            line = " ".join(f"{k}={v}" for k, v in row.items())
            with self.subTest(line=line), patch.object(
                    subprocess, "check_output", return_value=line+"\n"+check), \
                    self.assertRaisesRegex(ValueError, "invalid ready time"):
                w.preload(self.binary, self.root, self.cache, "A")

    def test_preload_numbers(self):
        memory = self.ready_fields() + " free_before=900000000 free_after=100000000 capacity=1000000000"
        for transcript in invalid_preloads(self.total, w.EXACT):
            transcript = transcript.replace("\n", f" {memory}\n", 1)
            with self.subTest(transcript=transcript), patch.object(
                    subprocess, "check_output", return_value=transcript), self.assertRaises(ValueError):
                w.preload(self.binary, self.root, self.cache, "A")
        for timing in ("7.25", "2.5e+01", "2E+06", "2.5e-00"):
            raw = (f"mode=A ready_ms={timing} sent={self.total} {memory}\n"
                   f"exact_values={w.EXACT} verified_bytes={self.total}\n")
            with patch.object(subprocess, "check_output", return_value=raw):
                result = w.preload(self.binary, self.root, self.cache, "A")
                self.assertEqual(result["ready"]["ready_ms"], timing)

    def test_preload_memory(self):
        def read(fields):
            first = f"mode=A ready_ms=7 sent={self.total} {self.ready_fields()}"
            raw = (f"{first}{' ' + fields if fields else ''}\n"
                   f"exact_values={w.EXACT} verified_bytes={self.total}\n")
            with patch.object(subprocess, "check_output", return_value=raw):
                return w.preload(self.binary, self.root, self.cache, "A")

        before = self.total + (64 << 20)
        after = (1 << 30) - self.total
        for fields in ["", *invalid_memory_fields(),
                       f"free_before={before} free_after=0 capacity={1 << 30}",
                       f"free_before={before+1} free_after={after+1} capacity={1 << 30}",
                       f"free_before={before+1} free_after=0 capacity={before}"]:
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "device memory"):
                read(fields)
        read(f"free_before={before+1} free_after={after} capacity={1 << 30}")

    def test_changed_during_load(self):
        self.invoke("prepare")
        with patch.object(w, "hardware", return_value=GPU), patch.object(
                w, "preload", side_effect=lambda *args: (self.root / fixture.Z).touch()):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.invoke("verify")
        self.assertEqual(json.loads((self.cache / "validation.json").read_bytes()), {"status": "pending"})

    def test_plan_changed_during_preflight(self):
        self.invoke("prepare")
        with patch.object(w, "hardware", return_value=GPU), patch.object(w, "preload", return_value={}):
            self.invoke("verify")
        receipt = self.cache / "validation.json"
        original = receipt.read_bytes()
        for name in ("model.kir", "model.lock", "execution.kplan"):
            path = self.cache / name
            saved = path.read_bytes()

            def change_plan():
                path.write_bytes(b"{}")
                return GPU

            for options in (("--reuse",), ("--reuse", "--immutable"), ()):
                with self.subTest(name=name, options=options), patch.object(
                        w, "hardware", side_effect=change_plan), patch.object(w, "preload") as preload:
                    with self.assertRaises(ValueError):
                        self.invoke("verify", *options)
                    preload.assert_not_called()
                    self.assertEqual(receipt.read_bytes(), original)
                path.write_bytes(saved)
        with patch.object(w, "hardware", return_value=GPU):
            self.assertTrue(self.invoke("verify", "--reuse")["reused"])

    def test_tools_replaced_during_load(self):
        tool = self.base / "weights.py"
        tool.write_bytes(Path(w.__file__).read_bytes())
        inspector = self.base / "kestrel-inspect"
        with patch.object(w, "__file__", str(tool)), patch.object(w, "hardware", return_value=GPU):
            for path in (tool, inspector):
                self.invoke("prepare")
                replacement = self.base / "replacement"
                replacement.write_bytes(b"new version")
                with self.subTest(path=path), patch.object(
                        w, "preload", side_effect=lambda *args: replacement.replace(path)), \
                        self.assertRaisesRegex(ValueError, "changed"):
                    self.invoke("verify")
                self.assertEqual(json.loads((self.cache / "validation.json").read_bytes()),
                                 {"status": "pending"})

    def test_unsupported_device(self):
        for raw in invalid_gpu_rows():
            with self.subTest(raw=raw), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), \
                    patch.object(subprocess, "check_output", return_value=raw), \
                    self.assertRaisesRegex(ValueError, "unsupported GPU"):
                w.hardware()
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), patch.object(
                subprocess, "check_output", return_value="GPU-0, test, 12.0, driver"):
            self.assertEqual(w.hardware()["uuid"], "GPU-0")
        for raw in ["", "GPU-0, test, 12.1, driver", "GPU-0, test, 12.0, driver\nGPU-1, test, 12.0, driver"]:
            with patch.object(subprocess, "check_output", return_value=raw), self.assertRaises(ValueError):
                w.hardware()


class HistoricalRecipe(unittest.TestCase):
    def test_preload_blob_limits(self):
        with (w.MANIFEST.parents[1] / "docs/results/t37-sm120.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        check = f"exact_values={w.EXACT} verified_bytes={w.TOTAL}"
        for row in rows:
            mode = row["mode"]
            if mode == "A":
                continue
            count = 116 if mode == "C" else 0
            pages = int(row["pages"])
            limits = {"cache_read": pages * 25165952 + (1 + count - pages) * (64 << 20)}
            if row["hit"] == "0":
                limits["written"] = count * 25165952 + (64 << 20)
            for field, limit in limits.items():
                for extra in (0, 1):
                    fields = {**row, field: str(limit + extra)}
                    ready = " ".join(f"{k}={fields[k]}" for k in list(row)[4:-2])
                    with self.subTest(mode=mode, stage=row["stage"], field=field, extra=extra), \
                            patch.object(subprocess, "check_output", return_value=ready+"\n"+check):
                        if extra:
                            with self.assertRaisesRegex(ValueError, "cache traffic"):
                                w.preload("binary", "root", "cache", mode)
                        else:
                            w.preload("binary", "root", "cache", mode)

    def test_index_only_cache_times(self):
        with (w.MANIFEST.parents[1] / "docs/results/t37-sm120.csv").open(newline="") as source:
            row = next(r for r in csv.DictReader(source) if r["mode"] == "B" and r["stage"] == "first")
        check = f"exact_values={w.EXACT} verified_bytes={w.TOTAL}"
        for phase in ("cache_ms", "publish_ms"):
            for duration in ("1e2", "100.0000000000000001"):
                fields = {**row, "index_ms": "100", phase: duration}
                ready = " ".join(f"{k}={fields[k]}" for k in list(row)[4:-2])
                with self.subTest(phase=phase, duration=duration), patch.object(
                        subprocess, "check_output", return_value=ready+"\n"+check):
                    if duration == "1e2":
                        w.preload("binary", "root", "cache", "B")
                    else:
                        with self.assertRaisesRegex(ValueError, "index_ms"):
                            w.preload("binary", "root", "cache", "B")

    def test_index_and_scale_recovery(self):
        with (w.MANIFEST.parents[1] / "docs/results/t37-sm120.csv").open(newline="") as source:
            row = next(r for r in csv.DictReader(source) if r["mode"] == "C" and r["stage"] == "cold")
        keys = list(row)[4:-2]
        check = f"exact_values={w.EXACT} verified_bytes={w.TOTAL}"
        cases = list(scale_recovery_cases(w.TOTAL))
        self.assertEqual(len(cases), 8)
        for case in cases:
            fields = {**row, **case}
            ready = " ".join(f"{k}={fields[k]}" for k in keys)
            with self.subTest(case=case), patch.object(
                    subprocess, "check_output", return_value=ready+"\n"+check):
                result = w.preload("binary", "root", "cache", "C")
                self.assertEqual(result["ready"], {k: fields[k] for k in keys})

    def test_excess_cache_writes(self):
        with (w.MANIFEST.parents[1] / "docs/results/t37-sm120.csv").open(newline="") as source:
            row = next(r for r in csv.DictReader(source) if r["mode"] == "C" and r["stage"] == "cold")
        keys = list(row)[4:-2]
        check = f"exact_values={w.EXACT} verified_bytes={w.TOTAL}"
        trials = list(excess_cache_writes(scale_recovery_cases(w.TOTAL)))
        self.assertEqual(len(trials), 8)
        for trial in trials:
            fields = {**row, **trial}
            ready = " ".join(f"{k}={fields[k]}" for k in keys)
            with self.subTest(trial=trial), patch.object(
                    subprocess, "check_output", return_value=ready+"\n"+check), self.assertRaisesRegex(
                    ValueError, "cache traffic"):
                w.preload("binary", "root", "cache", "C")

    def test_inactive_phases(self):
        with (w.MANIFEST.parents[1] / "docs/results/t37-sm120.csv").open(newline="") as source:
            header, *rows = csv.reader(source)
        for phase, trial in inactive_phase_trials(header, rows):
            changed, = (r for r, original in zip(trial, rows) if r != original)
            row = dict(zip(header, changed))
            ready = " ".join(f"{k}={row[k]}" for k in header[4:-2])
            check = f"exact_values={row['exact_values']} verified_bytes={row['verified_bytes']}"
            with self.subTest(mode=row["mode"], stage=row["stage"], phase=phase), patch.object(
                    subprocess, "check_output", return_value=ready+"\n"+check), \
                    self.assertRaisesRegex(ValueError, phase):
                w.preload("binary", "root", "cache", row["mode"])

    def test_partial_cache(self):
        def replay(read, written, ready="10"):
            raw = (f"mode=C hit=1 pages=1 index_ms=1 init_ms=2 io_ms=3 cache_ms=1 publish_ms=0 "
                   f"layout_ms=0 h2d_ms=1 ready_ms={ready} payload={w.TOTAL-25165824} "
                   f"cache_read={read} written={written} sent={w.TOTAL} rss_kib=1000 "
                   "free_before=75991547904 free_after=12705792000 capacity=76368052224 storage_read=0\n"
                   f"exact_values={w.EXACT} verified_bytes={w.TOTAL}\n")
            with patch.object(subprocess, "check_output", return_value=raw):
                w.preload("binary", "root", "cache", "C")
        read = 128 + 25165952
        written = 115 * 25165952
        replay(read + 5856451, written)
        for args in ((read-1, written), (read, written-1), (read, written, "1.5")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                replay(*args)

    def test_capacity_at_each_stage(self):
        with (w.MANIFEST.parents[1] / "docs/results/t37-sm120.csv").open(newline="") as source:
            header, *rows = csv.reader(source)
        for i, trial in enumerate(impossible_trials(header, rows)):
            row = dict(zip(header, trial[i // 3]))
            check = f"exact_values={row['exact_values']} verified_bytes={row['verified_bytes']}"
            ready = " ".join(f"{k}={row[k]}" for k in header[4:-2])
            with self.subTest(mode=row["mode"], stage=row["stage"], fault=i % 3), patch.object(
                    subprocess, "check_output", return_value=ready+"\n"+check), \
                    self.assertRaisesRegex(ValueError, "device memory"):
                w.preload("binary", "root", "cache", row["mode"])
        self.assertEqual(i+1, 27)

    def test_replay(self):
        raw = (w.MANIFEST.parents[1] / "docs/results/t37-sm120.csv").read_bytes()
        self.assertEqual(w.digest(raw), "f7d70b56dd25ca1a6aea34ab492968743802d85d91acbe96761b24042f7fb5c4")
        results = {}
        for row in csv.DictReader(raw.decode().splitlines()):
            mode, stage = row["mode"], row["stage"]
            self.assertEqual(int(row["present"]), int(row["total_pages"]) if stage == "warm" else 0)
            line = " ".join(f"{k}={v}" for k, v in row.items()
                            if k not in {"stage", "present", "total_pages", "spawn_ms",
                                         "exact_values", "verified_bytes"})
            check = f"exact_values={row['exact_values']} verified_bytes={row['verified_bytes']}"
            with patch.object(subprocess, "check_output", return_value=line+"\n"+check):
                result = w.preload("binary", "root", "cache", mode)
            self.assertEqual(result["verified_bytes"], w.TOTAL)
            results[stage, mode] = round(float(row["spawn_ms"])/1000, 3)
        self.assertEqual([[results[stage, mode] for stage in ("first", "cold", "warm")]
                          for mode in "ABC"], [[30.402, 30.364, 6.043], [30.284, 30.253, 5.966],
                                               [32.342, 31.391, 6.407]])


if __name__ == "__main__":
    PRODUCTION = w.recipe()
    unittest.main(verbosity=2)
