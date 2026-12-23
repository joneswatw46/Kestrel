"""Select one T-48 probe. No device access unless --capture is given.

Run only inside the administrator's guarded single-batch environment. The
administrator checks the previous tier, build, power and lease receipts.
This command neither schedules follow-ups nor retries an unsuccessful run.
"""
import argparse
from collections import Counter
from graphlib import TopologicalSorter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from resident_eviction import parse_decimal
from retrieval_fixture import retrieval_prompt


TIERS = {"8k": 8190, "32k": 32766, "128k": 131070, "256k": 262142}
WORKFLOW = Path(__file__).resolve().parents[1] / ".engineering/workflow.json"
FLAGS = ("KESTREL_FP8_KV", "KESTREL_FP8_INDEX_KEYS", "KESTREL_FP8_INDEX_CHECK",
         "KESTREL_FP8_INDEX_RANK", "KESTREL_FP8_SELECTED")


def fixed_prompt(tier, slot):
    """Check the generator against the independent profile before launch."""
    from dsa_profile import ANSWERS, FIXED

    count = TIERS[tier]
    raw, answer = retrieval_prompt(count, slot, 0)
    if hashlib.sha256(raw).hexdigest() != FIXED[count][slot]:
        raise ValueError("input changed for selected tier or position")
    if answer != ANSWERS[slot]:
        raise ValueError("unexpected retrieval answer")
    return raw, answer, FIXED[count][slot]


def select(state, tier, slot, mode):
    """Resolve dependencies from the canonical graph, never from a phase label."""
    if mode not in ("full", "quick", "native"):
        raise ValueError("unknown DSA mode")
    multi = tier in ("six-text", "six-mixed")
    target = "TASK-011" if multi else "TASK-027"
    tasks = {t["id"]: t["status"] for t in state["tasks"]}
    upstream = {}
    for link in state["links"]:
        if link["type"] == "depends_on":
            upstream.setdefault(link["to"], set()).add(link["from"])
    requires = set(upstream.get(target, ()))
    expected = ({"TASK-007", "TASK-009", "TASK-020"} if multi else {"TASK-019", "TASK-030"})
    if not expected <= requires or target not in tasks:
        raise ValueError("missing release dependencies")
    frontier = list(requires)
    while frontier:
        for parent in upstream.get(frontier.pop(), ()):
            if parent not in requires:
                requires.add(parent)
                frontier.append(parent)
    # Never let a later verified record shadow an earlier blocked one.
    # Check just this probe's dependency graph, including upstream cycles.
    scope = requires | {target}
    occurrences = Counter(t["id"] for t in state["tasks"])
    duplicates = sorted(t for t in scope if occurrences[t] > 1)
    if duplicates:
        raise ValueError("duplicate tasks: " + ", ".join(duplicates))
    if target in requires or tasks[target] not in ("planned", "in_progress", "verified"):
        raise ValueError("unavailable target: " + target)
    TopologicalSorter({t: upstream.get(t, ()) for t in scope}).prepare()
    pending = sorted(t for t in requires if tasks.get(t) != "verified")
    if multi:
        # Six simultaneous independent histories. Do not substitute six
        # sequential calls or use the text fixture as an image request.
        return dict(task=target, tier=tier, mode=mode, pending=pending,
                    positions_per_slot=262144, retrieval_slots=[0, 1, 2, 0, 1, 2],
                    blocked="requires the concurrent resident driver")
    if pending:
        raise ValueError("unverified prerequisites: " + ", ".join(pending))
    if tier not in TIERS or type(slot) is not int or slot not in (0, 1, 2):
        raise ValueError("invalid tier or position")
    _, answer, digest = fixed_prompt(tier, slot)
    return dict(task=target, tier=tier, mode=mode, slot=slot, variant=0,
                expected_first=answer, prompt_sha256=digest)


def capture(plan, binary, checkpoint, output, sha, phase):
    if "blocked" in plan:
        raise ValueError(plan["blocked"])
    if not sha or not re.fullmatch("[0-9a-f]{40}", sha) or phase not in ("cold", "warm"):
        raise ValueError("capture needs the build SHA and measured cold/warm classification")
    from dsa_profile import read_run

    raw, answer, digest = fixed_prompt(plan["tier"], plan["slot"])
    if digest != plan["prompt_sha256"] or plan["variant"] != 0:
        raise ValueError("input changed")
    if answer != plan["expected_first"]:
        raise ValueError("unexpected retrieval answer")
    # Exclusively create one directory per attempt. Leave even a failed
    # attempt intact and let the administrator decide on full diagnostics.
    output.mkdir(mode=0o700)
    (output / "prompt.ids").write_bytes(raw)
    env = os.environ.copy()
    for key in ("FP8_PROJECTION_TRACE", "STEP_TRACE", "DRAFT_TRACE", "MIXER_TRACE",
                "CONV_TRACE", "CPU_TRACE", "INDEXER12_TRACE", "INDEXER12_KEYS",
                "INDEXER12_QUERIES", "INDEXER12_SCALES"):
        env.pop("KESTREL_" + key, None)
    env.update(dict.fromkeys(FLAGS, "1"), KESTREL_DSA_MODE=plan["mode"])
    argv = [binary, "--resident-greedy", "2", checkpoint, "--stdin-ids"]
    with (output / "out").open("xb") as out, (output / "err").open("xb") as err:
        result = subprocess.run(argv, input=raw, stdout=out, stderr=err, env=env)
    run = dict(sha=sha, mode=plan["mode"], phase=phase, prompt="prompt.ids",
               stdout="out", stderr="err", exit=result.returncode)
    (output / "runs.json").write_text(json.dumps([run]) + "\n")
    digest, ids, sample = read_run(run, output)
    if digest != plan["prompt_sha256"]:
        raise ValueError("captured input differs from selected prompt")
    if ids[0] != plan["expected_first"]:
        raise ValueError("unexpected retrieval answer")
    return dict(plan=plan, ids=ids, sample=sample, acceptance=False)


class ConsistentOption(argparse.Action):
    """Do not let an appended argument change a previously selected probe."""
    def __call__(self, parser, namespace, values, option_string=None):
        previous = getattr(namespace, self.dest)
        if previous is not None and previous != values:
            raise argparse.ArgumentError(self, "conflicting values for one probe")
        setattr(namespace, self.dest, values)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("tier", choices=(*TIERS, "six-text", "six-mixed"))
    parser.add_argument("--slot", choices=(0, 1, 2), type=parse_decimal, action=ConsistentOption)
    parser.add_argument("--mode", choices=("quick", "full", "native"), action=ConsistentOption)
    parser.add_argument("--capture", nargs=3, metavar=("PREFIX", "CHECKPOINT", "NEW_DIR"),
                        action=ConsistentOption)
    parser.add_argument("--sha", action=ConsistentOption)
    parser.add_argument("--phase", choices=("cold", "warm"), action=ConsistentOption)
    args = parser.parse_args()
    try:
        plan = select(json.loads(WORKFLOW.read_bytes()), args.tier, args.slot or 0, args.mode or "quick")
        if args.capture:
            binary, root, output = args.capture
            plan = capture(plan, binary, root, Path(output), args.sha, args.phase)
        print(json.dumps(plan, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
