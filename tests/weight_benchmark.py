"""TASK-032 / AC-041. Check loader timing reports against the recorded SM120 trials."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from budget_fixture import (alternate_index_trials, impossible_trials, inactive_phase_trials,
                            inverted_timings, mismatched_index_trials, tight_memory_trials,
                            undersized_cache_trials)

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "tools/weight_benchmark.py"
CSV = ROOT / "docs/results/t37-sm120.csv"
sys.path.insert(0, str(CLI.parent))
from weight_benchmark import summarize

with CSV.open(encoding="utf-8", newline="") as source:
    HEADER, *ROWS = csv.reader(source)


class ReportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "report.csv"

    def write(self, rows, header=HEADER):
        with self.path.open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(header)
            writer.writerows(rows)
        return self.path

    def cli(self, path):
        return subprocess.run([sys.executable, "-B", CLI, path], text=True,
                              capture_output=True, timeout=10)

    def test_historical_receipts(self):
        expected = {}
        for values in ROWS:
            r = dict(zip(HEADER, values))
            entry = {k: float(r[k]) for k in ("spawn_ms", "ready_ms", "index_ms", "cache_ms", "publish_ms")}
            entry["written"] = int(r["written"])
            expected.setdefault(r["mode"], {})[r["stage"]] = entry
        self.assertEqual(summarize(CSV), expected)
        self.write([row[::-1] for row in reversed(ROWS)], HEADER[::-1])
        before = self.path.read_bytes()
        result = self.cli(self.path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), expected)
        self.assertEqual(self.path.read_bytes(), before)

    def test_structure(self):
        for header, rows in [(HEADER, ROWS[:-1]), (HEADER, ROWS + ROWS[:1]),
                             (HEADER, ROWS[:1] + ROWS[:-1]), (HEADER, [ROWS[0][:-1]] + ROWS[1:]),
                             (HEADER, [ROWS[0] + ["x"]] + ROWS[1:]),
                             (HEADER[:-1] + ["mode"], ROWS), (HEADER[1:], ROWS),
                             (HEADER + ["extra"], [row + ["1"] for row in ROWS])]:
            with self.subTest(header=header, n=len(rows)), self.assertRaises(ValueError):
                summarize(self.write(rows, header))

    def test_invalid_results(self):
        faults = [(0, "mode", "D"), (0, "stage", "hot"), (0, "present", "1"),
                  (0, "hit", "1"), (0, "total_pages", "0"), (6, "present", "0"),
                  (6, "pages", "115"), (6, "payload", "63283851710"), (6, "hit", "0"),
                  (0, "sent", "0"), (0, "exact_values", "9437183"), (0, "verified_bytes", "0"),
                  (0, "storage_read", ""), (0, "rss_kib", "１２"), (0, "written", "-1"),
                  (6, "rss_kib", "0"),
                  (0, "spawn_ms", "1"), (0, "ready_ms", "0"), (0, "cache_ms", " 1"),
                  (0, "publish_ms", "1_0"), (0, "init_ms", "1e999"), (0, "layout_ms", "-0.2"),
                  (0, "h2d_ms", "nan"), (0, "io_ms", "inf")]
        for index, field, value in faults:
            rows = [r.copy() for r in ROWS]
            rows[index][HEADER.index(field)] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                summarize(self.write(rows))

    def test_counter_width_and_exact_clock_order(self):
        for name in ("capacity", "storage_read", "rss_kib", "ready_ms"):
            rows = [r[:] for r in ROWS]
            cell = HEADER.index(name)
            limit = rows[0][HEADER.index("spawn_ms")] if name == "ready_ms" else str(2**64 - 1)
            targets = rows if name == "capacity" else rows[:1]
            for row in targets:
                row[cell] = limit
            self.assertIsInstance(summarize(self.write(rows)), dict)
            rows[0][cell] = limit + "000000000000000001" if name == "ready_ms" else str(2**64)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                summarize(self.write(rows))
            result = self.cli(self.path)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn(name, result.stderr)

    def test_same_device_capacity(self):
        capacity = HEADER.index("capacity")
        for i, original in enumerate(ROWS):
            rows = [row[:] for row in ROWS]
            rows[i][capacity] = str(int(original[capacity]) + 1)
            with self.subTest(row=i), self.assertRaisesRegex(ValueError, "capacity"):
                summarize(self.write(reversed(rows)))
        result = self.cli(self.path)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("capacity", result.stderr)

    def test_matching_but_undersized_cache(self):
        for rows in undersized_cache_trials(HEADER, ROWS):
            with self.subTest(), self.assertRaisesRegex(ValueError, "written"):
                summarize(self.write(rows))

    def check_resized_index(self, rows, size):
        # These synthetic trials change the size of both index files.
        # The historical page counts are no longer valid for either one.
        with self.assertRaisesRegex(ValueError, "total_pages"):
            summarize(self.write(rows))
        source_pages = next(int(r[HEADER.index("total_pages")]) for r in rows
                            if r[HEADER.index("mode")] == "A" and r[HEADER.index("stage")] == "cold")
        index_pages = (size + 4095) // 4096
        for row in rows:
            mode, stage = row[HEADER.index("mode")], row[HEADER.index("stage")]
            if stage == "first" or mode == "A":
                continue
            pages = source_pages + index_pages + (116 * 6145 if mode == "C" else 0)
            row[HEADER.index("total_pages")] = str(pages)
            if stage == "warm":
                row[HEADER.index("present")] = str(pages)
        return summarize(self.write(rows))

    def test_matching_index_blob_limit(self):
        for extra in (0, 1):
            rows = [row[:] for row in ROWS]
            for row in rows:
                mode = row[HEADER.index("mode")]
                if mode == "A":
                    continue
                field = "written" if row[HEADER.index("stage")] == "first" else "cache_read"
                scales = 116 * 25165952 if mode == "C" else 0
                row[HEADER.index(field)] = str((64 << 20) + extra + scales)
            if extra:
                with self.assertRaisesRegex(ValueError, "index blob limit"):
                    summarize(self.write(rows))
            else:
                self.check_resized_index(rows, 64 << 20)

    def test_index_size_matches_across_modes(self):
        for size, rows in alternate_index_trials(HEADER, ROWS):
            result = self.check_resized_index(rows, size)
            self.assertEqual(result["B"]["first"]["written"], size)
            self.assertEqual(result["C"]["first"]["written"], size + 116 * (24 * 1024**2 + 128))
        trials = list(mismatched_index_trials(HEADER, ROWS))
        self.assertEqual(len(trials), 4)
        for i, rows in enumerate(trials):
            with self.subTest(i=i), self.assertRaisesRegex(ValueError, "index size"):
                summarize(self.write(rows))

    def test_phase_order(self):
        base = dict.fromkeys(HEADER, "1")
        phases = [name for name in HEADER if name.endswith("_ms") and name != "spawn_ms"]
        for sample in inverted_timings(base):
            rows = [row[:] for row in ROWS]
            for name in phases:
                rows[0][HEADER.index(name)] = sample[name]
            with self.subTest(sample=sample), self.assertRaisesRegex(ValueError, "ready_ms"):
                summarize(self.write(rows))

    def test_index_only_cache_times(self):
        for i, original in enumerate(ROWS):
            if original[HEADER.index("mode")] != "B":
                continue
            phases = ["cache_ms"]
            if original[HEADER.index("stage")] == "first":
                phases.append("publish_ms")
            for phase in phases:
                rows = [row[:] for row in ROWS]
                duration = rows[i][HEADER.index("index_ms")]
                rows[i][HEADER.index(phase)] = duration
                if len(phases) == 2:
                    # Either phase can fill the index interval only if
                    # the other duration fits within rounding error.
                    with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, "index_ms"):
                        summarize(self.write(rows))
                    other = "publish_ms" if phase == "cache_ms" else "cache_ms"
                    rows[i][HEADER.index(other)] = "0"
                summarize(self.write(rows))
                rows[i][HEADER.index(phase)] = duration + "000000000000000001"
                with self.subTest(row=i, phase=phase), self.assertRaisesRegex(ValueError, "index_ms"):
                    summarize(self.write(rows))

    def test_index_time_at_decimal_boundary(self):
        rows = [row[:] for row in ROWS]
        row = next(r for r in rows if r[HEADER.index("mode")] == "B"
                   and r[HEADER.index("stage")] == "first")
        row[HEADER.index("index_ms")] = "100"
        for larger, smaller in (("cache_ms", "publish_ms"), ("publish_ms", "cache_ms")):
            # A clock printed as 100 spans 99.99995 to 100.0005.
            row[HEADER.index(larger)] = "1e2"
            row[HEADER.index(smaller)] = "0.00054"
            summarize(self.write(rows))
            row[HEADER.index(smaller)] = "0.00056"
            with self.subTest(larger=larger), self.assertRaisesRegex(ValueError, "index_ms"):
                summarize(self.write(rows))

    def test_index_read_and_publish_interval(self):
        mode_i = HEADER.index("mode")
        stage_i = HEADER.index("stage")
        index_i = HEADER.index("index_ms")
        cache_i = HEADER.index("cache_ms")
        publish_i = HEADER.index("publish_ms")

        rows = [row[:] for row in ROWS]
        row = next(r for r in rows if r[mode_i] == "B" and r[stage_i] == "first")
        row[index_i], row[cache_i], row[publish_i] = "100", "40", "60.0001"
        self.assertEqual(summarize(self.write(rows))["B"]["first"]["index_ms"], 100)

        row[publish_i] = "60.01"
        with self.assertRaisesRegex(ValueError, "index_ms"):
            summarize(self.write(list(reversed(rows))))
        result = self.cli(self.path)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("index_ms", result.stderr)

        rows = [row[:] for row in ROWS]
        row = next(r for r in rows if r[mode_i] == "C" and r[stage_i] == "first")
        row[cache_i], row[publish_i], row[index_i] = "40", "60.01", "100"
        self.assertEqual(summarize(self.write(rows))["C"]["first"]["index_ms"], 100)

    def test_serial_loader_times(self):
        for i, original in enumerate(ROWS):
            rows = [row[:] for row in ROWS]
            rows[i][HEADER.index("io_ms")] = original[HEADER.index("ready_ms")]
            with self.subTest(row=i), self.assertRaisesRegex(ValueError, "ready_ms"):
                summarize(self.write(reversed(rows)))
        failed = self.cli(self.path)
        self.assertEqual(failed.returncode, 1)
        self.assertEqual(failed.stdout, "")
        self.assertIn("ready_ms", failed.stderr)

    def test_rounded_overlapping_loader_times(self):
        # C's index includes its cache read and publication. Counting
        # either twice would reject a legitimate near-boundary receipt.
        rows = [row[:] for row in ROWS]
        row = next(r for r in rows if r[HEADER.index("mode")] == "C"
                   and r[HEADER.index("stage")] == "first")
        for name, value in dict(index_ms="100", cache_ms="40", publish_ms="60",
                                init_ms="100", io_ms="600.001", layout_ms="100",
                                h2d_ms="100", ready_ms="1e3").items():
            row[HEADER.index(name)] = value
        # The phases round up by 0.001 ms in total at six significant digits.
        self.assertEqual(summarize(self.write(rows))["C"]["first"]["ready_ms"], 1000)
        for name in ("index_ms", "cache_ms", "publish_ms", "init_ms", "io_ms",
                     "layout_ms", "h2d_ms"):
            column = HEADER.index(name)
            before = row[column]
            row[column] = str(float(before) + 0.01)
            with self.subTest(phase=name), self.assertRaisesRegex(ValueError, "ready_ms"):
                summarize(self.write(rows))
            row[column] = before

    def test_exact_upload_headroom(self):
        expected = summarize(CSV)
        trials = list(tight_memory_trials(HEADER, ROWS))
        self.assertEqual(len(trials), len(ROWS))
        for i, rows in enumerate(trials):
            with self.subTest(row=i):
                self.assertEqual(summarize(self.write(rows)), expected)

    def test_inactive_phases(self):
        trials = list(inactive_phase_trials(HEADER, ROWS))
        self.assertEqual(len(trials), 12)
        for phase, rows in trials:
            with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, phase):
                summarize(self.write(rows))

    def test_upload_headroom(self):
        for i, rows in enumerate(impossible_trials(HEADER, ROWS)):
            with self.subTest(fault=i), self.assertRaises(ValueError):
                summarize(self.write(rows))

    def test_cache_traffic(self):
        mode_idx = HEADER.index("mode")
        stage_idx = HEADER.index("stage")
        for i, row in enumerate(ROWS):
            for field in ("cache_read", "written"):
                field_idx = HEADER.index(field)
                rows = [r[:] for r in ROWS]
                rows[i][field_idx] = "1" if rows[i][field_idx] == "0" else "0"
                with self.subTest(mode=row[mode_idx], stage=row[stage_idx], field=field):
                    with self.assertRaisesRegex(ValueError, field):
                        summarize(self.write(rows))

    def test_memory_bounds(self):
        sent = int(ROWS[-1][HEADER.index("sent")])
        cap = int(ROWS[-1][HEADER.index("capacity")])
        # A report can be internally ordered yet too small for the actual upload.
        cases = [(10, 0, 10), (10, 10, 0), (10, 10, 10), (0, 0, 0), (10, 11, 1),
                 (10, 0, 11), (cap, cap, 0), (cap, cap, cap - sent)]
        for cap, bef, aft in cases:
            with self.subTest(capacity=cap, free_before=bef, free_after=aft):
                rows = [r[:] for r in ROWS]
                for name, val in zip(("capacity", "free_before", "free_after"), (cap, bef, aft)):
                    rows[-1][HEADER.index(name)] = str(val)
                path = self.write(rows)
                bad = (
                    "capacity"
                    if cap <= 0
                    else "free_before"
                    if bef > cap
                    else "free_after"
                    if aft > cap
                    else "free_before"
                    if bef <= sent + (64 << 20)
                    else None
                )
                if bad is None:
                    self.assertIsInstance(summarize(path), dict)
                else:
                    with self.assertRaises(ValueError) as cm:
                        summarize(path)
                    self.assertIn(bad, str(cm.exception))
                    res = self.cli(path)
                    self.assertNotEqual(res.returncode, 0)
                    self.assertEqual(res.stdout, "")
                    self.assertIn(bad, res.stderr)
                    self.assertNotIn("Traceback", res.stderr)

    def test_reuse_size(self):
        mode_idx = HEADER.index("mode")
        stage_idx = HEADER.index("stage")
        cache_read_idx = HEADER.index("cache_read")
        written_idx = HEADER.index("written")

        for row_idx, original_row in enumerate(ROWS):
            rows = [list(row) for row in ROWS]
            mode = rows[row_idx][mode_idx]
            stage = rows[row_idx][stage_idx]
            if mode == "A":
                continue

            if stage == "first":
                rows[row_idx][written_idx] = str(int(rows[row_idx][written_idx]) + 1)
            else:
                rows[row_idx][cache_read_idx] = str(int(rows[row_idx][cache_read_idx]) + 1)

            path = self.write(rows[::-1])
            reported_stage = "cold" if stage == "first" else stage
            expected_prefix = f"mode={mode} stage={reported_stage} cache_read="

            with self.assertRaises(ValueError) as raised:
                summarize(path)

            error_text = str(raised.exception)
            self.assertIn(expected_prefix, error_text)
            self.assertIn("written=", error_text)

            result = self.cli(path)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn(error_text, result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_reuse_pages(self):
        mode_col = HEADER.index("mode")
        stage_col = HEADER.index("stage")
        total_col = HEADER.index("total_pages")
        present_col = HEADER.index("present")

        original_rows = [list(row) for row in ROWS]
        baseline = [list(row) for row in ROWS]

        for row_index, base_row in enumerate(baseline):
            stage = str(base_row[stage_col]).strip().lower()
            if stage not in ("cold", "warm"):
                continue

            mode_value = str(base_row[mode_col])
            rows = [list(row) for row in baseline]
            changed_row = rows[row_index]

            new_total = int(changed_row[total_col]) + 1
            changed_row[total_col] = str(new_total)
            if stage == "warm":
                changed_row[present_col] = str(new_total)

            rows.reverse()
            path = self.write(rows)

            with self.assertRaises(ValueError) as raised:
                summarize(path)

            message = str(raised.exception)
            lowered_message = message.lower()
            self.assertIn(mode_value, message)
            self.assertIn("total_pages", lowered_message)
            self.assertIn("cold", lowered_message)
            self.assertIn("warm", lowered_message)

            proc = self.cli(path)
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(proc.stdout, "")
            self.assertTrue(proc.stderr.strip())

            lowered_stderr = proc.stderr.lower()
            self.assertIn(mode_value, proc.stderr)
            self.assertIn("total_pages", lowered_stderr)
            self.assertIn("cold", lowered_stderr)
            self.assertIn("warm", lowered_stderr)
            self.assertNotIn("traceback", lowered_stderr)

        for row_index, base_row in enumerate(baseline):
            stage = str(base_row[stage_col]).strip().lower()
            if stage != "first":
                continue

            rows = [list(row) for row in baseline]
            changed_row = rows[row_index]
            changed_row[total_col] = str(int(changed_row[total_col]) + 1)

            rows.reverse()
            path = self.write(rows)
            summarize(path)

            # First publication need not measure the same files as reuse,
            # but all four source shards are present even before caching.
            changed_row[total_col] = str(63283851710 // 4096)
            with self.subTest(first=base_row[mode_col]), self.assertRaisesRegex(ValueError, "total_pages"):
                summarize(self.write(rows))

        self.assertEqual(ROWS, original_rows)

    def test_reuse_page_sets_across_modes(self):
        # Change cold and warm together so each mode still agrees internally.
        def paired_totals(a, b, c):
            rows = [row[:] for row in ROWS]
            totals = dict(A=a, B=b, C=c)
            for row in rows:
                stage = row[HEADER.index("stage")]
                if stage == "first":
                    continue
                pages = str(totals[row[HEADER.index("mode")]])
                row[HEADER.index("total_pages")] = pages
                if stage == "warm":
                    row[HEADER.index("present")] = pages
            return self.write(reversed(rows))

        cold = {row[HEADER.index("mode")]: int(row[HEADER.index("total_pages")])
                for row in ROWS if row[HEADER.index("stage")] == "cold"}
        a, b, c = cold["A"], cold["B"], cold["C"]
        for totals in ((b, b, c), (b + 1, b, c), (a, b, b), (a, b, b - 116),
                       (a, b + 1, c), (a, b, c - 1)):
            with self.subTest(totals=totals), self.assertRaisesRegex(ValueError, "total_pages"):
                summarize(paired_totals(*totals))
        # Alternate 16 KiB host pages, with each cache file rounded separately.
        self.assertEqual(summarize(paired_totals(3863270, 3863628, 3863628 + 116 * 1537)),
                         summarize(CSV))
        # Each file has a 128-byte header and 24 MiB of scales.
        # At 4096 bytes per page it needs 6145 pages. At 4097 it needs
        # 6143, so no integer page size produces exactly 6144 pages.
        for count in (6144, 6147, 25165953):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "total_pages"):
                summarize(paired_totals(a, b, b + 116 * count))
        # 6145 pages per scale file implies a 4096-byte host page. Keep
        # both cache deltas intact but leave too few pages for the weights.
        short = 63283851710 // 4096
        with self.assertRaisesRegex(ValueError, "total_pages"):
            summarize(paired_totals(short, short + b - a, short + c - a))
        # B adds one index blob to A. At this same page size even the
        # largest readable index cannot account for a 16385th page.
        oversized = a + 16385
        with self.assertRaisesRegex(ValueError, "total_pages"):
            summarize(paired_totals(a, oversized, oversized + c - b))
        # Both modes still agree on the scale page count, but a single
        # added or missing index page conflicts with the exact byte count.
        for delta in (-1, 1):
            with self.subTest(delta=delta), self.assertRaisesRegex(ValueError, "total_pages"):
                summarize(paired_totals(a, b + delta, c + delta))

    def test_offsetting_cache_errors(self):
        mode_col = HEADER.index("mode")
        stage_col = HEADER.index("stage")
        cache_col = HEADER.index("cache_read")
        original_summary = summarize(self.write(ROWS))

        for mode in ("B", "C"):
            for reverse in (False, True):
                rows = [row[:] for row in (reversed(ROWS) if reverse else ROWS)]
                cold = next(row for row in rows if row[mode_col] == mode and row[stage_col] == "cold")
                warm = next(row for row in rows if row[mode_col] == mode and row[stage_col] == "warm")
                cold_value = cold[cache_col]
                warm_value = warm[cache_col]

                cold[cache_col] = str(int(cold_value) + 1)
                warm[cache_col] = str(int(warm_value) - 1)
                path = self.write(rows)
                with self.assertRaises(ValueError) as caught:
                    summarize(path)
                error = str(caught.exception)
                self.assertIn(f"mode={mode} stage=cold cache_read=", error)
                result = self.cli(path)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, "")
                self.assertEqual(result.stderr.strip(), error)

                cold[cache_col] = cold_value
                path = self.write(rows)
                with self.assertRaises(ValueError) as caught:
                    summarize(path)
                error = str(caught.exception)
                self.assertIn(f"mode={mode} stage=warm cache_read=", error)
                result = self.cli(path)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(result.stdout, "")
                self.assertEqual(result.stderr.strip(), error)

                warm[cache_col] = warm_value
                self.assertEqual(summarize(self.write(rows)), original_summary)

    def test_cross_mode_cache_reads(self):
        header = list(HEADER)
        base_rows = [row[:] for row in ROWS]

        def swap_stage_cache(data, hdr, stage):
            mode_i = hdr.index("mode")
            stage_i = hdr.index("stage")
            cache_i = hdr.index("cache_read")
            b_i = next(i for i, row in enumerate(data)
                       if row[mode_i] == "B" and row[stage_i] == stage)
            c_i = next(i for i, row in enumerate(data)
                       if row[mode_i] == "C" and row[stage_i] == stage)
            data[b_i][cache_i], data[c_i][cache_i] = (
                data[c_i][cache_i], data[b_i][cache_i])

        baseline_path = self.write(
            [row[:] for row in base_rows], header=header[:])
        baseline_summary = summarize(baseline_path)

        for stage in ("cold", "warm"):
            with self.subTest(stage=stage):
                swapped = [row[:] for row in base_rows]
                swap_stage_cache(swapped, header, stage)
                rotated_header = header[7:] + header[:7]
                rotated_rows = [row[7:] + row[:7] for row in swapped]
                rotated_rows.reverse()

                for layout, hdr, data in (
                    ("original", header[:], swapped),
                    ("rotated_reversed", rotated_header, rotated_rows),
                ):
                    with self.subTest(stage=stage, layout=layout):
                        path = self.write(
                            [row[:] for row in data], header=hdr[:])
                        before = path.read_bytes()

                        with self.assertRaises(ValueError) as raised:
                            summarize(path)
                        error_text = str(raised.exception)
                        self.assertTrue(error_text.startswith(
                            f"mode=B stage={stage} cache_read="))

                        proc = self.cli(path)
                        self.assertEqual(proc.returncode, 1)
                        self.assertEqual(proc.stdout, "")
                        self.assertEqual(proc.stderr.strip(), error_text)
                        self.assertEqual(path.read_bytes(), before)

                        restored = [row[:] for row in data]
                        swap_stage_cache(restored, hdr, stage)
                        restored_path = self.write(
                            restored, header=hdr[:])
                        self.assertEqual(
                            summarize(restored_path), baseline_summary)

    def test_quoted_receipt_retry(self):
        with self.path.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle, quoting=csv.QUOTE_ALL, lineterminator='\r\n')
            writer.writerow(HEADER)
            writer.writerows(ROWS)

        original_bytes = self.path.read_bytes()
        baseline = summarize(CSV)
        self.assertEqual(summarize(self.path), baseline)

        truncated_bytes = original_bytes[:-3]
        self.path.write_bytes(truncated_bytes)

        with self.assertRaisesRegex(ValueError, 'invalid CSV'):
            summarize(self.path)

        failed = self.cli(self.path)
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(failed.stdout, '')
        self.assertIn('invalid CSV', failed.stderr)
        self.assertNotIn('Traceback', failed.stderr)
        self.assertEqual(self.path.read_bytes(), truncated_bytes)

        self.path.write_bytes(original_bytes)

        retried = self.cli(self.path)
        self.assertEqual(retried.returncode, 0)
        self.assertEqual(json.loads(retried.stdout), baseline)
        self.assertEqual(self.path.read_bytes(), original_bytes)

    def test_loader_receipt_decode_retry(self):
        raw = self.write(ROWS).read_bytes()
        ending_start = len(raw.rstrip(b"\r\n"))
        bad = raw[:ending_start - 1] + b"\xff" + raw[ending_start:]
        self.path.write_bytes(bad)
        with self.assertRaises(UnicodeDecodeError):
            summarize(self.path)
        bad_result = self.cli(self.path)
        self.assertEqual(bad_result.returncode, 1)
        self.assertEqual(bad_result.stdout, "")
        self.assertEqual(len(bad_result.stderr.strip().splitlines()), 1)
        self.assertIn("utf-8", bad_result.stderr)
        self.assertNotIn("Traceback", bad_result.stderr)
        self.assertEqual(self.path.read_bytes(), bad)
        self.path.write_bytes(raw)
        good_result = self.cli(self.path)
        self.assertEqual(good_result.returncode, 0)
        self.assertEqual(good_result.stderr, "")
        self.assertEqual(json.loads(good_result.stdout), summarize(CSV))
        self.assertEqual(self.path.read_bytes(), raw)

    def test_loader_pair_retry(self):
        baseline = summarize(CSV)
        for i in range(len(ROWS)):
            with self.subTest(i=i):
                corrupt_rows = [row[:] for row in ROWS]
                corrupt_rows[i] = list(ROWS[(i + 1) % len(ROWS)])
                path = self.write([row[:] for row in reversed(corrupt_rows)])
                corrupt_bytes = path.read_bytes()
                bad = self.cli(path)
                self.assertEqual(bad.returncode, 1)
                self.assertEqual(bad.stdout, "")
                err_lines = bad.stderr.splitlines()
                self.assertEqual(len(err_lines), 1)
                self.assertTrue(err_lines[0].strip())
                self.assertNotIn("Traceback", bad.stderr)
                self.assertEqual(path.read_bytes(), corrupt_bytes)
                restored_path = self.write([row[:] for row in reversed(ROWS)])
                self.assertEqual(restored_path, path)
                valid_bytes = path.read_bytes()
                good = self.cli(path)
                self.assertEqual(good.returncode, 0)
                self.assertEqual(good.stderr, "")
                self.assertEqual(json.loads(good.stdout), baseline)
                self.assertEqual(path.read_bytes(), valid_bytes)

    def test_embedded_record_separator_is_not_a_trial(self):
        for field in ("mode", "stage", "storage_read", "ready_ms"):
            with self.subTest(field=field):
                rows = [row[:] for row in ROWS]
                rows[-1][HEADER.index(field)] += "\r\nPASS forged"
                path = self.write(rows)
                before = path.read_bytes()
                proc = self.cli(path)
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(proc.stdout, "")
                self.assertEqual(proc.stderr, f"invalid {field}\n")
                self.assertEqual(path.read_bytes(), before)
        path = self.write(ROWS[::-1])
        proc = self.cli(path)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stderr, "")
        self.assertEqual(json.loads(proc.stdout), summarize(CSV))

    def test_cli_failure(self):
        for path in (self.write(ROWS[:-1]), self.path.parent / "missing.csv"):
            result = self.cli(path)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr)
            self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
