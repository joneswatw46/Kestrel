"""Exercise the local DSA replay and its receipt without launching a build."""
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import dsa_local as local


PAIR = dict(rows=3073, rank=2047, compute_ns=11, verify_ns=7)


class LocalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.build = Path(tmp.name).resolve()
        self.receipt = self.build / "result.json"

    def invoke(self, *, build_exit=0, replay_exit=0, output=json.dumps(PAIR).encode(), changed_ns=None):
        children = [subprocess.CompletedProcess([], build_exit, b"", b"build diagnostic"),
                    subprocess.CompletedProcess([], replay_exit, output, b"replay diagnostic")]
        with patch.object(subprocess, "run", side_effect=children) as launch:
            code = local.run(self.build, self.receipt, changed_ns)
        commands = [[str(arg) for arg in call.args[0]] for call in launch.call_args_list]
        self.assertEqual(len(commands), 1 if build_exit else 2)
        self.assertEqual(commands[0], ["cmake", "--build", str(self.build), "--target",
                                       "kestrel-dsa_replay-test"])
        if not build_exit:
            self.assertEqual(commands[1], [str(self.build / "kestrel-dsa_replay-test"), "--local-pair"])
        record = json.loads(self.receipt.read_bytes())
        self.assertIs(record["acceptance"], False)
        self.assertGreaterEqual(record["build_ns"], 0)
        return code, record

    def test_pair_without_change_timestamp(self):
        code, record = self.invoke()
        self.assertEqual(code, 0)
        self.assertEqual(record["status"], "passed")
        self.assertEqual((record["compute_ns"], record["verify_ns"]), (11, 7))
        self.assertGreaterEqual(record["elapsed_ns"], record["build_ns"])
        self.assertIsNone(record["queue_ns"])
        self.assertIsNone(record["total_ns"])

    def test_build_failure_stops_before_replay(self):
        code, record = self.invoke(build_exit=17, changed_ns=time.time_ns() - 1_000_000)
        self.assertNotEqual(code, 0)
        self.assertEqual((record["status"], record["stage"]), ("failed", "build"))
        self.assertGreaterEqual(record["queue_ns"], 1_000_000)
        self.assertEqual(record["total_ns"], record["queue_ns"] + record["elapsed_ns"])
        self.assertEqual((record["exit"], record["error"]), (17, "build diagnostic"))
        self.assertIsNone(record["compute_ns"])
        self.assertIsNone(record["verify_ns"])

    def test_failed_replay_cannot_pass_with_valid_output(self):
        code, record = self.invoke(replay_exit=19)
        self.assertNotEqual(code, 0)
        self.assertEqual((record["status"], record["stage"]), ("failed", "replay"))
        self.assertEqual((record["exit"], record["error"]), (19, "replay diagnostic"))

    def test_invalid_replay_evidence(self):
        invalid = [b"{", json.dumps(dict(PAIR, rank=2046)).encode(),
                   json.dumps(dict(PAIR, compute_ns=True)).encode()]
        for i, output in enumerate(invalid):
            with self.subTest(output=output):
                self.receipt = self.build / f"invalid-{i}.json"
                code, record = self.invoke(output=output)
                self.assertNotEqual(code, 0)
                self.assertEqual((record["status"], record["stage"]), ("failed", "verify"))

    def test_never_replace_previous_receipt(self):
        self.receipt.write_bytes(b"first failure")
        with patch.object(subprocess, "run") as launch:
            with self.assertRaises(FileExistsError):
                local.run(self.build, self.receipt, None)
            launch.assert_not_called()
        self.assertEqual(self.receipt.read_bytes(), b"first failure")


if __name__ == "__main__":
    unittest.main()
