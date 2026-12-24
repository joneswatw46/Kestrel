"""Read-only SPEC-013/014 counts. Never grants a release or service transition."""
import argparse
from graphlib import TopologicalSorter
import json
from pathlib import Path
import sys


def counts(records, ids, passed):
    done = sum(records[i]["status"] == passed for i in ids)
    return {"done": done, "total": len(ids), "percent": round(done * 100 / len(ids), 2)}


def report(state):
    tasks = {t["id"]: t for t in state["tasks"] if t["status"] != "cancelled"}
    required = {a["id"]: a for a in state["acceptance_criteria"]
                if a["required"] and a["status"] != "cancelled"}
    deps = {t: set() for t in tasks}
    criteria = {t: set() for t in tasks}
    for link in state["links"]:
        src, dst = link["from"], link["to"]
        if link["type"] == "depends_on" and dst in tasks:
            if src not in tasks:
                raise ValueError(f"missing prerequisite {src}")
            deps[dst].add(src)
        if link["type"] == "implements" and src in required and dst in tasks:
            criteria[dst].add(src)
    # Reject an old graph or an incomplete handover rather than silently
    # changing the denominator. Workflow validation remains a separate step.
    for target, needed in (
        ("TASK-015", {"TASK-011", "TASK-013", "TASK-014", "TASK-032"}),
        ("TASK-022", {"TASK-010", "TASK-015", "TASK-017", "TASK-021", "TASK-029", "TASK-032"}),
        ("TASK-033", {"TASK-022"}), ("TASK-023", {"TASK-022", "TASK-033"}),
        ("TASK-024", {"TASK-023"}), ("TASK-025", {"TASK-024"}), ("TASK-026", {"TASK-025"}),
    ):
        if not needed <= deps.get(target, set()):
            raise ValueError(f"missing release dependencies for {target}")
    for task, ac in (("TASK-022", "AC-030"), ("TASK-033", "AC-042"), ("TASK-023", "AC-031"),
                     ("TASK-032", "AC-040"), ("TASK-032", "AC-041"), ("TASK-011", "AC-019"),
                     ("TASK-032", "AC-043"), ("TASK-015", "AC-044"), ("TASK-022", "AC-045")):
        if ac not in criteria[task]:
            raise ValueError(f"missing {ac} for {task}")
    if set().union(*criteria.values()) != set(required):
        raise ValueError("unmapped required acceptance")

    v1 = {"TASK-022"}
    for task in reversed(tuple(TopologicalSorter(deps).static_order())):
        if task in v1:
            v1.update(deps[task])
    post = {"TASK-023", "TASK-024", "TASK-025", "TASK-026", "TASK-033"}
    baseline = {f"TASK-{n:03}" for n in range(1, 33)} - post
    if v1 & post or not baseline.issubset(v1):
        raise ValueError("invalid V1 scope")

    def scope(ids):
        ac = set().union(*(criteria[t] for t in ids))
        return {"tasks": counts(tasks, ids, "verified"),
                "acceptance": counts(required, ac, "passed")}

    return {"revision": state["revision"], "v1": scope(v1), "project": scope(tasks),
            "outside_v1": sorted(tasks.keys() - v1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parents[1])
    path = parser.parse_args().project_dir / ".engineering/workflow.json"
    try:
        print(json.dumps(report(json.loads(path.read_bytes())), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"release_progress: {error}")
