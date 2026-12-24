import csv
from decimal import Decimal, InvalidOperation
import json
import math
import re
import sys

HEADERS = (
    "stage", "present", "total_pages", "spawn_ms", "mode", "hit", "pages",
    "index_ms", "init_ms", "io_ms", "cache_ms", "publish_ms", "layout_ms",
    "h2d_ms", "ready_ms", "payload", "cache_read", "written", "sent",
    "rss_kib", "free_before", "free_after", "capacity", "storage_read",
    "exact_values", "verified_bytes",
)
MS_FIELDS = {
    "spawn_ms", "index_ms", "init_ms", "io_ms", "cache_ms",
    "publish_ms", "layout_ms", "h2d_ms", "ready_ms",
}
DECIMAL_RE = re.compile(
    r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?",
    re.ASCII,
)
INTEGER_RE = re.compile(r"[0-9]+", re.ASCII)
PAYLOAD_BASE = 63283851710
SCALE_BLOB_BYTES = 256 * 98304 + 128
INDEX_BLOB_LIMIT = 64 << 20


def _check_serial_times(row):
    # full.cpp prints six significant digits. Allow half a unit of the
    # last displayed place per clock (even when trailing zeros are omitted).
    def bound(name, direction):
        value = Decimal(row[name])
        if not float(value):
            return Decimal(0)
        exponent = value.adjusted()
        # At a power of ten the previous six-digit value is ten
        # times closer than the next one (99.9999, 100, 100.001).
        if direction < 0 and value == Decimal(1).scaleb(exponent):
            exponent -= 1
        return value + direction * Decimal(5).scaleb(exponent - 6)

    # The read and publish timers overlap index construction, but not
    # each other. Mode C also records scale-file work outside the index.
    index = bound("index_ms", -1)
    cache = bound("cache_ms", -1) + bound("publish_ms", -1)
    if row["mode"] == "B" and cache > bound("index_ms", 1):
        raise ValueError("mode=B cache_ms and publish_ms together exceed index_ms")
    serial = sum(bound(name, -1) for name in ("init_ms", "io_ms", "layout_ms", "h2d_ms"))
    if serial + max(index, cache) > bound("ready_ms", 1):
        raise ValueError(f"mode={row['mode']} stage={row['stage']} serial phases exceed ready_ms")


def _check_memory(values):
    if values["rss_kib"] == 0:
        raise ValueError("missing peak host RSS: rss_kib must be positive")
    capacity = values["capacity"]
    if capacity == 0:
        raise ValueError("capacity must be greater than zero")
    for field in ("free_before", "free_after"):
        free = values[field]
        if free > capacity:
            raise ValueError(f"{field} exceeds capacity")
    # The pinned loader reserves another 64 MiB before the upload.
    if values["free_before"] <= PAYLOAD_BASE + (64 << 20):
        raise ValueError("free_before cannot admit the upload and reserve")
    if values["free_after"] + PAYLOAD_BASE > capacity:
        raise ValueError("free_after leaves no room for the uploaded weights")
    return None


def _check_cache(mode, stage, values):
    written_bytes = values["written"]
    cache_read_bytes = values["cache_read"]

    if mode == "A":
        if written_bytes != 0:
            raise ValueError(
                f"written must be zero for mode A at stage {stage}, got {written_bytes}"
            )
        if cache_read_bytes != 0:
            raise ValueError(
                f"cache_read must be zero for mode A at stage {stage}, got {cache_read_bytes}"
            )
        return None

    if stage == "first":
        if written_bytes <= 0:
            raise ValueError(
                f"written must be strictly positive for mode {mode} at stage first, got {written_bytes}"
            )
        if cache_read_bytes != 0:
            raise ValueError(
                f"cache_read must be zero for mode {mode} at stage first, got {cache_read_bytes}"
            )
    else:
        if written_bytes != 0:
            raise ValueError(
                f"written must be zero for mode {mode} at stage {stage}, got {written_bytes}"
            )
        if cache_read_bytes <= 0:
            raise ValueError(
                f"cache_read must be strictly positive for mode {mode} at stage {stage}, got {cache_read_bytes}"
            )

    return None


def _check_reuse_bytes(trials):
    for mode in ('B', 'C'):
        expected = trials[(mode, 'first')]['written']
        for stage in ('cold', 'warm'):
            actual = trials[(mode, stage)]['cache_read']
            if actual != expected:
                raise ValueError(
                    f"mode={mode} stage={stage} cache_read={actual} written={expected}"
                )
        # Even matching reads and writes must accommodate the index
        # header and, in C, the full set of scale blobs and their headers.
        pages = trials[(mode, 'cold')]['pages']
        if expected < 128 + pages * SCALE_BLOB_BYTES:
            raise ValueError(f"mode={mode} written={expected} below minimum cache size")
        # plan.cpp caps individual blobs, not the sum of all C pages.
        if expected - pages * SCALE_BLOB_BYTES > INDEX_BLOB_LIMIT:
            raise ValueError(f"mode={mode} written={expected} exceeds index blob limit")
    # full.cpp serializes the same tensor rows and a fixed-width identity
    # in B and C. Only C adds the scale blobs to its first publication.
    scale_bytes = trials[('C', 'cold')]['pages'] * SCALE_BLOB_BYTES
    if trials[('C', 'first')]['written'] - scale_bytes != trials[('B', 'first')]['written']:
        raise ValueError("mode B/C index size mismatch")


def _check_reuse_pages(trials):
    for mode in ("A", "B", "C"):
        cold = trials[(mode, "cold")]["total_pages"]
        warm = trials[(mode, "warm")]["total_pages"]
        if cold != warm:
            raise ValueError(
                f"{mode}: total_pages mismatch cold={cold} warm={warm}"
            )
    # sm120_compare.py counts resident pages per file. B adds the index
    # to A's sources. C has an equally sized index and one equal-sized
    # file per scale blob, regardless of the host page size.
    a, b, c = (trials[(mode, "cold")]["total_pages"] for mode in "ABC")
    per_file, remainder = divmod(c - b, trials[("C", "cold")]["pages"])
    if not a < b < c or remainder:
        raise ValueError("inconsistent total_pages across A/B/C cold and warm trials")
    # Even before the first cache publication, every trial counts the
    # source files. Their payload must fit in the smallest recorded total.
    source_pages = min(trial["total_pages"] for trial in trials.values())
    # Try the smallest integer page size that fits all three byte counts.
    # Each cache file must occupy exactly its recorded pages at that size:
    # larger pages could only reduce those counts.
    index_bytes = trials[("B", "cold")]["cache_read"]
    index_pages = b - a
    minimum = max((PAYLOAD_BASE + source_pages - 1) // source_pages,
                  (index_bytes + index_pages - 1) // index_pages,
                  (SCALE_BLOB_BYTES + per_file - 1) // per_file)
    if ((SCALE_BLOB_BYTES + minimum - 1) // minimum != per_file
            or (index_bytes + minimum - 1) // minimum != index_pages):
        raise ValueError("incompatible total_pages for sources, index and scale files")


def summarize(path):
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            header = next(reader)
            raw_rows = list(reader)
        except StopIteration:
            raise ValueError("empty CSV") from None
        except csv.Error as exc:
            raise ValueError(f"invalid CSV: {exc}") from None

    expected_headers = set(HEADERS)
    if len(header) != len(HEADERS) or len(set(header)) != len(HEADERS):
        raise ValueError("invalid header")
    if set(header) != expected_headers:
        raise ValueError("invalid header")
    if len(raw_rows) != 9:
        raise ValueError("expected exactly 9 records")

    result = {}
    trials = {}
    expected_pairs = {
        (mode, stage)
        for mode in ("A", "B", "C")
        for stage in ("first", "cold", "warm")
    }

    for raw in raw_rows:
        if len(raw) != len(HEADERS):
            raise ValueError("invalid column count")
        if any(value == "" for value in raw):
            raise ValueError("empty field")

        row = dict(zip(header, raw))
        mode = row["mode"]
        stage = row["stage"]

        if mode not in ("A", "B", "C"):
            raise ValueError("invalid mode")
        if stage not in ("first", "cold", "warm"):
            raise ValueError("invalid stage")

        pair = (mode, stage)
        if pair in trials:
            raise ValueError("duplicate mode/stage")

        values = {}
        for name in HEADERS:
            if name in ("mode", "stage"):
                continue

            text = row[name]
            if name in MS_FIELDS:
                if DECIMAL_RE.fullmatch(text) is None:
                    raise ValueError(f"invalid {name}")
                try:
                    number = float(text)
                except ValueError:
                    raise ValueError(f"invalid {name}") from None
                if not math.isfinite(number) or number < 0:
                    raise ValueError(f"invalid {name}")
                values[name] = number
            else:
                if INTEGER_RE.fullmatch(text) is None:
                    raise ValueError(f"invalid {name}")
                try:
                    values[name] = int(text)
                except ValueError:
                    raise ValueError(f"invalid {name}") from None
                if values[name] >= 1 << 64:
                    raise ValueError(f"invalid {name}")

        if values["spawn_ms"] <= 0 or values["ready_ms"] <= 0:
            raise ValueError("spawn_ms and ready_ms must be positive")
        try:
            ready = Decimal(row["ready_ms"])
            if Decimal(row["spawn_ms"]) < ready:
                raise ValueError("spawn_ms must be >= ready_ms")
            for name in HEADERS:
                if name in MS_FIELDS and name != "spawn_ms" and Decimal(row[name]) > ready:
                    raise ValueError(f"{name} exceeds ready_ms")
            # B reads and publishes only the index. C also times scale pages
            # during upload, outside the index interval.
            if mode == "B":
                for name in ("cache_ms", "publish_ms"):
                    if Decimal(row[name]) > Decimal(row["index_ms"]):
                        raise ValueError(f"{name} exceeds index_ms")
        except InvalidOperation as exc:
            raise ValueError("invalid loader timing") from exc

        _check_memory(values)
        _check_cache(mode, stage, values)
        trials[pair] = values
        total_pages = values["total_pages"]
        if total_pages <= 0:
            raise ValueError("total_pages must be positive")

        expected_present = total_pages if stage == "warm" else 0
        if values["present"] != expected_present:
            raise ValueError("invalid present")

        expected_hit = 1 if mode in ("B", "C") and stage != "first" else 0
        if values["hit"] != expected_hit:
            raise ValueError("invalid hit")

        expected_pages = 116 if mode == "C" and stage != "first" else 0
        if values["pages"] != expected_pages:
            raise ValueError("invalid pages")

        # Match full.cpp even for tiny nonzero durations that underflow float.
        if mode == "A" and not Decimal(row["cache_ms"]).is_zero():
            raise ValueError("unexpected cache_ms without cache")
        if not values["written"] and not Decimal(row["publish_ms"]).is_zero():
            raise ValueError("unexpected publish_ms without writes")
        if expected_pages == 116 and not Decimal(row["layout_ms"]).is_zero():
            raise ValueError("unexpected layout_ms on full scale hit")
        _check_serial_times(row)

        expected_payload = PAYLOAD_BASE - values["pages"] * 256 * 98304
        if values["payload"] != expected_payload:
            raise ValueError("invalid payload")
        if values["sent"] != PAYLOAD_BASE:
            raise ValueError("invalid sent")
        if values["verified_bytes"] != PAYLOAD_BASE:
            raise ValueError("invalid verified_bytes")
        if values["exact_values"] != 9437184:
            raise ValueError("invalid exact_values")

        result.setdefault(mode, {})[stage] = {
            "spawn_ms": values["spawn_ms"],
            "ready_ms": values["ready_ms"],
            "index_ms": values["index_ms"],
            "cache_ms": values["cache_ms"],
            "publish_ms": values["publish_ms"],
            "written": values["written"],
        }

    if trials.keys() != expected_pairs:
        raise ValueError("missing mode/stage")
    # cudaMemGetInfo's total identifies a common device budget. Free
    # memory can vary between launches on that same device.
    if len({trial["capacity"] for trial in trials.values()}) != 1:
        raise ValueError("device capacity mismatch across loader trials")
    _check_reuse_bytes(trials)
    _check_reuse_pages(trials)

    return result


def main(argv=None):
    argv = sys.argv if argv is None else argv
    if len(argv) != 2:
        sys.stderr.write("usage: weight_benchmark.py CSV_PATH\n")
        return 2

    try:
        result = summarize(argv[1])
        json.dump(
            result,
            sys.stdout,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        sys.stdout.write("\n")
    except Exception as exc:
        message = str(exc).strip()
        if not message:
            message = exc.__class__.__name__
        sys.stderr.write(message.splitlines()[0] + "\n")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
