import unittest

from sm120_compare import parse_result

FIRST = ("mode=A hit=0 pages=0 index_ms=0.1 init_ms=2 io_ms=3 cache_ms=0 publish_ms=0 "
         "layout_ms=0 h2d_ms=1 ready_ms=4 payload=63283851710 cache_read=0 written=0 "
         "sent=63283851710 rss_kib=123 free_before=123 free_after=12 capacity=124 storage_read=0")
CHECK = "exact_values=9437184 verified_bytes=63283851710"


def line_for(stage, mode):
    hit = stage != "first" and mode != "A"
    pages = 116 if hit and mode == "C" else 0
    payload = 63283851710 - pages * 256 * 98304
    return f"mode={mode} hit={int(hit)} pages={pages} payload={payload} sent=63283851710"


class ParseResultTest(unittest.TestCase):
    def test_all_stage_mode_combinations(self):
        for stage in ("first", "cold", "warm"):
            for mode in ("A", "B", "C"):
                with self.subTest(stage=stage, mode=mode):
                    fields = parse_result(line_for(stage, mode), CHECK, stage, mode)
                    self.assertEqual(fields["mode"], mode)
                    self.assertEqual(fields["exact_values"], "9437184")
                    self.assertEqual(fields["verified_bytes"], "63283851710")

    def test_preserves_order_and_strings(self):
        fields = parse_result(FIRST, CHECK, "first", "A")
        self.assertEqual(list(fields)[:3], ["mode", "hit", "pages"])
        self.assertEqual(fields["index_ms"], "0.1")
        self.assertEqual(fields["payload"], "63283851710")

    def test_rejects_bad_input(self):
        good = line_for("cold", "B")
        cases = [
            ("wrong mode", line_for("cold", "C"), CHECK, "cold", "B"),
            ("wrong mode matching hit/pages", good.replace("mode=B", "mode=A"), CHECK, "cold", "B"),
            ("duplicate across lines", good, CHECK + " sent=63283851710", "cold", "B"),
            ("duplicate identical", good.replace("hit=1", "hit=1 hit=1"), CHECK, "cold", "B"),
            ("double equals", good + " index_ms=1=2", CHECK, "cold", "B"),
            ("malformed token", good.replace("hit=1", "hit"), CHECK, "cold", "B"),
            ("empty value", good.replace("hit=1", "hit="), CHECK, "cold", "B"),
            ("empty key", good.replace("hit=1", "=1"), CHECK, "cold", "B"),
            ("empty check", good, "", "cold", "B"),
            ("missing mode", good.replace("mode=B ", ""), CHECK, "cold", "B"),
            ("missing verification", good, "exact_values=9437184", "cold", "B"),
            ("wrong placement", good + " verified_bytes=63283851710",
             CHECK.replace(" verified_bytes=63283851710", ""), "cold", "B"),
            ("corrupted exact_values", good, CHECK.replace("9437184", "9437185"), "cold", "B"),
            ("corrupted verified_bytes", good, CHECK.replace("63283851710", "63283851711"), "cold", "B"),
            ("corrupted hit", good.replace("hit=1", "hit=0"), CHECK, "cold", "B"),
            ("corrupted pages", good.replace("pages=0", "pages=116"), CHECK, "cold", "B"),
            ("corrupted payload", good.replace("payload=63283851710", "payload=63283851711"),
             CHECK, "cold", "B"),
            ("corrupted sent", good.replace("sent=63283851710", "sent=63283851711"),
             CHECK, "cold", "B"),
        ]
        for name, line, check, stage, mode in cases:
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    parse_result(line, check, stage, mode)


class TrialTest(unittest.TestCase):
    def test_mode_files_and_residency(self):
        import io
        from contextlib import redirect_stdout
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import MagicMock, call, patch

        from sm120_compare import trial

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            cache = Path(tmp) / "cache"
            root.mkdir()
            cache.mkdir()
            page_counts = {
                root / "params.json": 11,
                root / "consolidated.00": 12,
                root / "consolidated.01": 13,
                cache / "full-B.kplan": 14,
                cache / "full-C.kplan": 15,
                cache / "scales-01.kplan": 16,
                cache / "scales-02.kplan": 17,
                cache / "unrelated.kplan": 99,
            }
            for path in page_counts:
                path.touch()
            args = SimpleNamespace(exe=root / "fake.exe", root=root, cache=cache)
            ordered = {
                "A": [
                    root / "params.json",
                    root / "consolidated.00",
                    root / "consolidated.01",
                ],
                "B": [
                    root / "params.json",
                    root / "consolidated.00",
                    root / "consolidated.01",
                    cache / "full-B.kplan",
                ],
                "C": [
                    root / "params.json",
                    root / "consolidated.00",
                    root / "consolidated.01",
                    cache / "full-C.kplan",
                    cache / "scales-01.kplan",
                    cache / "scales-02.kplan",
                ],
            }

            def fake_resident(path, warm):
                pages = page_counts[path]
                return (pages if warm else 0), pages

            for stage in ("cold", "warm"):
                for mode in ("A", "B", "C"):
                    expected_paths = ordered[mode]
                    expected_pages = sum(page_counts[p] for p in expected_paths)
                    expected_present = expected_pages if stage == "warm" else 0
                    proc = MagicMock()
                    proc.stdout.readline.return_value = line_for(stage, mode) + "\n"
                    proc.stdout.read.return_value = CHECK + "\n"
                    proc.wait.return_value = 0
                    proc.__enter__.return_value = proc
                    output = io.StringIO()
                    with patch("sm120_compare.resident", side_effect=fake_resident) as resident_mock, \
                         patch("sm120_compare.subprocess.Popen", return_value=proc), \
                         redirect_stdout(output):
                        row = trial(args, stage, mode)
                    resident_mock.assert_has_calls(
                        [call(path, stage == "warm") for path in expected_paths],
                        any_order=False,
                    )
                    self.assertEqual(resident_mock.call_count, len(expected_paths))
                    self.assertEqual(row["stage"], stage)
                    self.assertEqual(row["mode"], mode)
                    self.assertEqual(row["present"], expected_present)
                    self.assertEqual(row["total_pages"], expected_pages)
                    lines = output.getvalue().splitlines()
                    self.assertEqual(
                        lines[0],
                        f"{stage} {mode} resident {expected_present} of {expected_pages}",
                    )
                    self.assertEqual(lines[1], line_for(stage, mode))

    def test_trial_csv_row_and_rejections(self):
        import io
        from contextlib import redirect_stdout
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch

        from sm120_compare import trial

        args = SimpleNamespace(exe=Path("/fake/exe"), root=Path("/fake/root"),
                               cache=Path("/fake/cache"))

        def run(stage, mode, line, check, wait_code=0):
            proc = MagicMock()
            proc.stdout.readline.return_value = line + "\n"
            proc.stdout.read.return_value = check + "\n"
            proc.wait.return_value = wait_code
            proc.__enter__.return_value = proc
            with patch("sm120_compare.Path.glob", return_value=[]), \
                 patch("sm120_compare.resident", return_value=(3, 5)), \
                 patch("sm120_compare.subprocess.Popen", return_value=proc), \
                 patch("sm120_compare.time.perf_counter_ns",
                       side_effect=(1000000, 4500000)), \
                 redirect_stdout(io.StringIO()):
                return trial(args, stage, mode)

        row = run("first", "A", FIRST, CHECK)
        self.assertEqual(row["stage"], "first")
        self.assertEqual(row["mode"], "A")
        self.assertEqual(row["present"], 3)
        self.assertEqual(row["total_pages"], 5)
        self.assertEqual(row["spawn_ms"], 3.5)
        self.assertEqual(row["hit"], "0")
        self.assertEqual(row["pages"], "0")
        self.assertEqual(row["payload"], "63283851710")
        self.assertEqual(row["sent"], "63283851710")
        self.assertEqual(row["exact_values"], "9437184")
        self.assertEqual(row["verified_bytes"], "63283851710")
        self.assertEqual(row["index_ms"], "0.1")

        with self.assertRaises(ValueError):
            run("first", "A", FIRST, CHECK, wait_code=1)
        with self.assertRaises(ValueError):
            run("first", "B", FIRST, CHECK)


if __name__ == "__main__":
    unittest.main()
