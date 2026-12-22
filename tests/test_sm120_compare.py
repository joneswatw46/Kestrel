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


if __name__ == "__main__":
    unittest.main()
