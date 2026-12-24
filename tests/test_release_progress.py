"""Offline release scope tests. Use a fresh in-memory copy for each mutation."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from release_progress import report


class ReleaseScope(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / ".engineering/workflow.json").read_bytes())

    def test_boundary(self):
        result = report(self.data)
        self.assertEqual(result["outside_v1"],
                         ["TASK-023", "TASK-024", "TASK-025", "TASK-026", "TASK-033"])
        for key in ("tasks", "acceptance"):
            self.assertEqual(result["project"][key]["total"] - result["v1"][key]["total"], 5)

    def test_handover_is_outside_v1(self):
        for group, name, done in (("tasks", "TASK-033", "verified"),
                                  ("acceptance_criteria", "AC-042", "passed")):
            item = next(i for i in self.data[group] if i["id"] == name)
            item["status"] = "planned" if group == "tasks" else "ready"
            before = report(self.data)
            item["status"] = done
            after = report(self.data)
            self.assertEqual(before["v1"], after["v1"])
            self.assertNotEqual(before["project"], after["project"])

    def test_indirect_prerequisite_and_shared_criterion(self):
        before = report(self.data)
        self.data["tasks"].append(dict(id="TASK-900", status="in_progress"))
        self.data["links"].extend([
            {"type": "depends_on", "from": "TASK-900", "to": "TASK-011"},
            {"type": "implements", "from": "AC-019", "to": "TASK-900"}])
        after = report(self.data)
        self.assertEqual(after["v1"]["tasks"]["total"], before["v1"]["tasks"]["total"] + 1)
        self.assertEqual(after["v1"]["tasks"]["done"], before["v1"]["tasks"]["done"])
        self.assertEqual(after["v1"]["acceptance"], before["v1"]["acceptance"])

    def test_no_shortcut(self):
        links = self.data["links"]
        for src, dst in (("032", "015"), ("032", "022"), ("022", "033"), ("033", "023"), ("022", "023")):
            self.data["links"] = [x for x in links if (x["from"], x["to"]) !=
                                  ("TASK-" + src, "TASK-" + dst)]
            with self.subTest(src=src, dst=dst), self.assertRaises(ValueError):
                report(self.data)

    def test_cycle(self):
        self.data["links"].append({"type": "depends_on", "from": "TASK-023", "to": "TASK-022"})
        with self.assertRaises(ValueError):
            report(self.data)

    def test_missing_acceptance(self):
        self.data["links"] = [link for link in self.data["links"]
                              if link["from"] != "AC-041"]
        with self.assertRaisesRegex(ValueError, "AC-041"):
            report(self.data)

    def test_joint_planning_required(self):
        for ac in ("AC-043", "AC-044", "AC-045"):
            criterion = next(a for a in self.data["acceptance_criteria"] if a["id"] == ac)
            criterion["required"] = False
            with self.subTest(ac=ac), self.assertRaisesRegex(ValueError, ac):
                report(self.data)
            criterion["required"] = True


if __name__ == "__main__":
    unittest.main()
