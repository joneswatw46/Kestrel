"""Read-only reconciliation of live handoffs and the release graph. Never launches a job."""
import json
import re
import sys
from pathlib import Path

from release_progress import report


def scan(events, thread, producer, operator, after):
    """Rebuild the handoff tail from actual channel events, without writing a cursor."""
    active = {}
    waiting = {}
    for row in sorted((x for x in events if x.get("thread") == thread), key=lambda x: x["seq"]):
        card = row.get("card") or {}
        if row["by"] == operator and card.get("type") == "assist":
            task = card.get("taskId")
            if card.get("state") == "taken" and task:
                active[task] = card["request"]
            elif card.get("state") == "done":
                active.pop(task, None)
        if row["seq"] > after and row["by"] == producer:
            waiting[row["seq"]] = dict(received=row["ts"], candidates=re.findall(
                r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])", row.get("text", "")))
    return dict(active=active, unreviewed=waiting)


def decision(*, ready, request, taken, operation, busy, age, blocked, covered):
    if busy is None:
        return "inspect"
    if busy:
        return "inspect_running" if age >= 300 else "preserve"
    if covered:
        return "reuse"
    if blocked or not ready:
        return "report_dependency"
    if not request and (taken or operation):
        return "inspect"
    if not request:
        return "coordinator_resume_once"
    if not taken:
        return "trace_request"
    if not operation:
        return "missing_operation" if age >= 300 else "start"
    return "reconcile_before_resume"


def reconcile(graph, handoffs, batches):
    scope = report(graph)
    tasks = {}
    for task in graph["tasks"]:
        key = task["id"]
        if key in scope["outside_v1"] or task["status"] == "cancelled":
            continue
        links = [x for x in graph["links"] if x["to"] == key]
        deps = [x["from"] for x in links if x["type"] == "depends_on"]
        ac = {x["from"] for x in links if x["type"] == "implements"}
        tasks[key] = dict(title=task["title"], status=task["status"], depends=deps,
                          criteria={a["id"]: a["status"] for a in graph["acceptance_criteria"]
                                    if a["id"] in ac and a["required"] and a["status"] != "cancelled"})
    seen = set()
    for h in handoffs:
        if h["event"] in seen:
            raise ValueError("duplicate event")
        seen.add(h["event"])
        h["dependencies"] = {t: tasks[t]["depends"] for t in h["tasks"]}
        def proven(key):
            b = batches.get(key, {})
            return (all(b.get(k) for k in ("owner", "taskId", "request", "first", "sha",
                                            "report_sha256", "checked"))
                    and b.get("build_exit") == b.get("test_exit") == 0)

        h["missing"] = [b for b in h["references"] if not proven(b)]
        # A successful process on a related version is only a lead.
        matches = [key for key in h["references"] if proven(key)
                   and h["sha"] and batches[key]["sha"] == h["sha"]]
        h["same_version"] = matches
        h["review"] = "check_assertions" if matches and not h["missing"] else "pending"
        if not matches or h["missing"]:
            h["result"] = "pending"
    return dict(scope=scope, tasks=tasks, handoffs=handoffs, batches=batches)


if __name__ == "__main__":
    if sys.argv[1] == "scan":
        _, _, folder, thread, producer, operator, after = sys.argv
        files = sorted(Path(folder).glob("*.jsonl"))
        if not files:
            sys.exit("missing event logs")
        def events():
            for f in files:
                with f.open() as src:
                    yield from map(json.loads, src)
        print(json.dumps(scan(events(), int(thread), producer, operator, int(after))))
        sys.exit(0)
    state = json.loads((Path(sys.argv[1]) / ".engineering/workflow.json").read_bytes())
    print(json.dumps(reconcile(state, **json.load(sys.stdin)), ensure_ascii=False, indent=2))
