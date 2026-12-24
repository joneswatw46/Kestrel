"""Exercise the administrator's command without a model, GPU or service."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import dsa_run as run


class RunTests(unittest.TestCase):
    def setUp(self):
        self.graph = json.loads(run.WORKFLOW.read_bytes())
        # Use the real dependency edges, but exercise the eligible case even
        # while the operator has paused the Native core and long-context work.
        self.assertIn(("TASK-041", "TASK-027"), {
            (link["from"], link["to"]) for link in self.graph["links"]
            if link["type"] == "depends_on"
        })
        for task in self.graph["tasks"]:
            if task["id"] == "TASK-027":
                task["status"] = "planned"
            elif task["id"] == "TASK-041":
                task["status"] = "verified"

    def test_dependencies(self):
        for tier in ("six-text", "six-mixed"):
            plan = run.select(self.graph, tier, 0, "quick")
            self.assertEqual(plan["retrieval_slots"], [0, 1, 2, 0, 1, 2])
            self.assertEqual(plan["positions_per_slot"], 262144)
            with self.assertRaisesRegex(ValueError, "concurrent"):
                run.capture(plan, None, None, None, None, None)
        for task in self.graph["tasks"]:
            if task["id"] == "TASK-030":
                task["status"] = "planned"
        with self.assertRaisesRegex(ValueError, "TASK-030"):
            run.select(self.graph, "32k", 0, "native")
        self.graph["links"] = []
        with self.assertRaisesRegex(ValueError, "missing"):
            run.select(self.graph, "32k", 0, "full")

    def test_blocked_target_and_ancestors(self):
        for task in self.graph["tasks"]:
            if task["id"] in ("TASK-027", "TASK-009", "TASK-016", "TASK-041"):
                original = task["status"]
                for status in ("blocked", "cancelled", "needs_rework"):
                    task["status"] = status
                    with self.assertRaisesRegex(ValueError, task["id"]):
                        run.select(self.graph, "32k", 0, "quick")
                task["status"] = original

    def test_select_rejects_upstream_cycle_and_blocked_shadow_task(self):
        import copy
        with self.subTest("cycle upstream"):
            graph = copy.deepcopy(self.graph)
            graph["links"].append({"type": "depends_on", "from": "TASK-019", "to": "TASK-009"})
            with self.assertRaises(ValueError):
                run.select(graph, "8k", 0, "quick")
        with self.subTest("blocked duplicate TASK-019"):
            graph = copy.deepcopy(self.graph)
            task = next(t for t in graph["tasks"] if t["id"] == "TASK-019")
            graph["tasks"].insert(0, dict(task, status="blocked"))
            with self.assertRaises(ValueError):
                run.select(graph, "8k", 0, "quick")
        self.assertEqual(run.select(self.graph, "8k", 0, "quick")["task"], "TASK-027")

    def test_select_rejects_prompt_generator_regressions(self):
        slot1_bytes, slot1_answer = run.retrieval_prompt(8190, 1, 0)
        slot2_bytes, slot2_answer = run.retrieval_prompt(8190, 2, 0)

        with patch.object(run, "retrieval_prompt", return_value=(slot2_bytes, slot2_answer)):
            with self.assertRaises(ValueError):
                run.select(self.graph, "8k", 1, "quick")

        with patch.object(run, "retrieval_prompt", return_value=(slot1_bytes, slot2_answer)):
            with self.assertRaises(ValueError):
                run.select(self.graph, "8k", 1, "quick")

    def test_capture_rejects_changed_answer_before_output_or_launch(self):
        plan = run.select(self.graph, "8k", 0, "quick")
        raw, answer = run.retrieval_prompt(8190, 0, 0)

        with tempfile.TemporaryDirectory() as td:
            case_path = Path(td) / "case"

            with patch.object(
                run, "retrieval_prompt", return_value=(raw, answer + 1)
            ), patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 17),
            ) as launch:
                with self.assertRaises(ValueError):
                    run.capture(
                        plan,
                        "prefix",
                        "checkpoint",
                        case_path,
                        "a" * 40,
                        "cold",
                    )

                launch.assert_not_called()
                self.assertFalse(case_path.exists())

    def test_same_slot_wrong_tier(self):
        plan = run.select(self.graph, "32k", 0, "quick")
        other = run.select(self.graph, "8k", 0, "quick")
        capture = other["prompt_sha256"], [plan["expected_first"], 1046], {}
        with tempfile.TemporaryDirectory() as td, patch("dsa_profile.read_run", return_value=capture), \
                patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
            with self.assertRaisesRegex(ValueError, "captured input"):
                run.capture(plan, "prefix", "checkpoint", Path(td) / "case", "a" * 40, "cold")

    def test_case_label_cannot_select_a_different_slot(self):
        result = subprocess.run([sys.executable, "-B", run.__file__, "32k", "--slot", "0_1"],
                                capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, b"")
        self.assertIn(b"0_1", result.stderr)

    def test_capture_isolates_trace_flags(self):
        import os

        trace_keys = [
            "KESTREL_FP8_PROJECTION_TRACE",
            "KESTREL_STEP_TRACE",
            "KESTREL_DRAFT_TRACE",
            "KESTREL_MIXER_TRACE",
            "KESTREL_CONV_TRACE",
            "KESTREL_CPU_TRACE",
            "KESTREL_INDEXER12_TRACE",
            "KESTREL_INDEXER12_KEYS",
            "KESTREL_INDEXER12_QUERIES",
            "KESTREL_INDEXER12_SCALES",
        ]
        inherited = {key: "1" for key in trace_keys}
        inherited.update({
            "KESTREL_DSA_MODE": "full",
            "CUDA_VISIBLE_DEVICES": "3",
        })

        with patch.dict(os.environ, inherited):
            plan = run.select(self.graph, "32k", 1, "quick")
            with tempfile.TemporaryDirectory() as td:
                with patch.object(
                    subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 17),
                ) as launch:
                    with self.assertRaisesRegex(ValueError, "exit 17"):
                        run.capture(
                            plan,
                            "prefix",
                            "checkpoint",
                            Path(td) / "case",
                            "a" * 40,
                            "cold",
                        )
                    launch.assert_called_once()
                    child_env = launch.call_args.kwargs["env"]
                    for key in trace_keys:
                        self.assertNotIn(key, child_env)
                    self.assertEqual(child_env["KESTREL_DSA_MODE"], "quick")
                    self.assertEqual(
                        child_env["CUDA_VISIBLE_DEVICES"],
                        inherited["CUDA_VISIBLE_DEVICES"],
                    )
                    for key, value in inherited.items():
                        self.assertEqual(os.environ[key], value)

    def test_conflicting_probe_options(self):
        import contextlib
        import io

        conflicts = [
            ["--slot", "0", "--slot=1"],
            ["--mode", "quick", "--mode", "full"],
            ["--phase", "cold", "--phase", "warm"],
            ["--sha", "a" * 40, "--sha", "b" * 40],
            ["--capture", "prefix", "model", "dir1", "--capture", "prefix", "model", "dir2"],
        ]
        for opts in conflicts:
            with self.subTest(opts=opts):
                argv = ["dsa_run.py", "8k"] + opts
                with patch.object(sys, "argv", argv), patch.object(run, "capture") as capture:
                    with contextlib.redirect_stderr(io.StringIO()) as err:
                        with self.assertRaises(SystemExit) as cm:
                            run.main()
                    self.assertEqual(cm.exception.code, 2)
                    self.assertIn("conflicting values", err.getvalue())
                    capture.assert_not_called()

        argv = ["dsa_run.py", "8k", "--mode", "quick", "--mode=quick", "--slot", "01", "--slot", "1"]
        with patch.object(sys, "argv", argv), patch.object(run, "capture") as capture, \
                patch.object(run, "WORKFLOW") as workflow:
            workflow.read_bytes.return_value = json.dumps(self.graph).encode()
            with contextlib.redirect_stdout(io.StringIO()) as out:
                run.main()
            data = json.loads(out.getvalue())
            self.assertEqual(data["slot"], 1)
            self.assertEqual(data["mode"], "quick")
            capture.assert_not_called()

    def test_single_launch(self):
        for slot, mode in enumerate(("quick", "full", "native")):
            plan = run.select(self.graph, "32k", slot, mode)
            with tempfile.TemporaryDirectory() as td:
                target = Path(td) / "case"
                with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 17)) as launch:
                    with self.assertRaisesRegex(ValueError, "exit 17"):
                        run.capture(plan, "prefix", "checkpoint", target, "a" * 40, "warm")
                    with self.assertRaises(FileExistsError):
                        run.capture(plan, "prefix", "checkpoint", target, "a" * 40, "warm")
                    launch.assert_called_once()
                    self.assertEqual(launch.call_args.args[0],
                                     ["prefix", "--resident-greedy", "2", "checkpoint", "--stdin-ids"])
                    kwargs = launch.call_args.kwargs
                    self.assertEqual(kwargs["env"]["KESTREL_DSA_MODE"], mode)
                    self.assertTrue(all(kwargs["env"][key] == "1" for key in run.FLAGS))
                    self.assertEqual(kwargs["input"], run.retrieval_prompt(32766, slot, 0)[0])
                    self.assertEqual(json.loads((target / "runs.json").read_bytes())[0]["exit"], 17)


if __name__ == "__main__":
    unittest.main()
