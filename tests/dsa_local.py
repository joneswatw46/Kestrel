"""Build and replay one synthetic DSA cutoff on the host, without a model."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from typing import Optional


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate replay field")
    return fields


def run(build: Path, receipt: Path, changed_ns: Optional[int]) -> int:
    started = time.time_ns()
    start = time.monotonic_ns()
    record = dict(scope="host synthetic DSA pair", acceptance=False,
                  changed_ns=changed_ns, started_ns=started, queue_ns=None,
                  build_ns=None, compute_ns=None, verify_ns=None, total_ns=None,
                  status="failed", stage="build")
    target = "kestrel-dsa_replay-test"
    # Reserve the attempt before launching anything, including a failed build.
    with receipt.open("x", encoding="utf-8") as stream:
        try:
            if changed_ns is not None:
                if not 0 < changed_ns <= started:
                    raise ValueError("invalid change timestamp")
                record["queue_ns"] = started - changed_ns
            cache = build / "CMakeCache.txt"
            if cache.exists():
                source = Path(__file__).resolve().parents[1]
                if f"CMAKE_HOME_DIRECTORY:INTERNAL={source}" not in cache.read_text().splitlines():
                    raise ValueError("build belongs to a different source tree")
            before = time.monotonic_ns()
            result = subprocess.run(["cmake", "--build", str(build), "--target", target],
                                    capture_output=True)
            result.check_returncode()
            record["build_ns"] = time.monotonic_ns() - before
            record["stage"] = "replay"
            before = time.monotonic_ns()
            result = subprocess.run([str(build.absolute() / target), "--local-pair"],
                                    capture_output=True)
            result.check_returncode()
            wall = time.monotonic_ns() - before
            record["stage"] = "verify"
            pair = json.loads(result.stdout, object_pairs_hook=unique_fields)
            if (not isinstance(pair, dict) or
                    pair.keys() != {"rows", "rank", "compute_ns", "verify_ns"} or
                    any(type(value) is not int for value in pair.values()) or
                    (pair["rows"], pair["rank"]) != (3073, 2047) or
                    min(pair["compute_ns"], pair["verify_ns"]) <= 0 or
                    pair["compute_ns"] + pair["verify_ns"] > wall):
                raise ValueError("invalid local replay result")
            record.update(pair, status="passed")
        except subprocess.CalledProcessError as exc:
            if record["stage"] == "build":
                record["build_ns"] = time.monotonic_ns() - before
            record.update(exit=exc.returncode, error=(exc.stderr or exc.stdout or b"").decode(
                "utf-8", errors="replace"))
        except (OSError, ValueError, RecursionError) as exc:
            record["error"] = str(exc)
        record["elapsed_ns"] = time.monotonic_ns() - start
        if record["queue_ns"] is not None:
            record["total_ns"] = record["queue_ns"] + record["elapsed_ns"]
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return 0 if record["status"] == "passed" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--changed-ns", type=int, help="change event in Unix nanoseconds")
    args = parser.parse_args()
    try:
        code = run(args.build, args.receipt, args.changed_ns)
    except OSError as error:
        parser.error(str(error))
    print(args.receipt.read_text(encoding="utf-8"), end="")
    raise SystemExit(code)
