def inconsistent_budgets(report, slots):
    r1 = dict(report)
    r1["pages"] -= 1
    yield r1

    r2 = dict(report)
    r2["tables"] -= 1
    yield r2

    r3 = dict(report)
    r3["delta"] -= 1
    yield r3

    r4 = dict(report)
    r4["weights"] -= 1
    r4["required"] -= 1
    yield r4

    r5 = dict(report)
    r5["per_slot"] -= 1
    r5["required"] -= slots
    yield r5


def invalid_memory_readings():
    return [
        ("４２０００\n", "MemAvailable:  4096 kB\n"),
        ("42000\n43000\n", "MemAvailable:  4096 kB\n"),
        ("-1\n", "MemAvailable:  4096 kB\n"),
        ("17592186044416\n", "MemAvailable:  4096 kB\n"),
        ("42000\n", "MemAvailable:  4096 kB\nMemAvailable:  2048 kB\n"),
        ("42000\n", "MemAvailable:  4096 MB\n"),
        ("42000\n", "MemAvailable:  ４０９６ kB\n"),
        ("42000\n", "MemAvailable:  18014398509481984 kB\n"),
    ]


def duplicate_fields(raw):
    import json
    obj = json.loads(raw.decode("utf-8"))
    for key in obj.keys():
        duplicate_key = "\\u{:04x}{}".format(ord(key[0]), key[1:])
        yield b'{' + b'"' + duplicate_key.encode("ascii") + b'":null,' + raw[1:]


def invalid_gpu_rows():
    return [
        "GPU-, test, 12.0, 578.1",
        "GPU-0 1, test, 12.0, 578.1",
        "GPU-0;1, test, 12.0, 578.1",
        "GPU-0, N/A, 12.0, 578.1",
        "GPU-0, [Not Supported], 12.0, 578.1",
        "GPU-0, [Unknown Error], 12.0, 578.1",
        "GPU-0, test, 12.0, N/A",
        "GPU-0, test, 12.0, [Not Supported]",
        "GPU-0, test, 12.0, [Unknown Error]",
    ]


def invalid_preloads(sent, exact):
    s = str(sent)
    e = str(exact)
    fullwidth_sent = ''.join(chr(ord(ch) + 0xFEE0) for ch in s)
    second_line = f"exact_values={e} verified_bytes={s}\n"
    return [
        f"mode=A ready_ms=1_0 sent={s}\n" + second_line,
        f"mode=A ready_ms=７ sent={s}\n" + second_line,
        f"mode=A ready_ms=1e999 sent={s}\n" + second_line,
        f"mode=A ready_ms=7 sent=+{s}\n" + second_line,
        f"mode=A ready_ms=7 sent=0_{s}\n" + second_line,
        f"mode=A ready_ms=7 sent={fullwidth_sent}\n" + second_line,
    ]


def invalid_memory_fields():
    return [
        "free_before=1001 free_after=200 capacity=1000",
        "free_before=900 free_after=1001 capacity=1000",
        "free_before=900 free_after=200 capacity=0",
        "free_before=900 free_after=200 capacity=18446744073709551616",
        "free_before=900 free_after=-1 capacity=1000",
        "free_after=200 capacity=1000",
        "free_before=900 capacity=1000",
        "free_before=900 free_after=200",
    ]


def impossible_trials(header, rows):
    sent_idx = header.index('sent')
    capacity_idx = header.index('capacity')
    free_before_idx = header.index('free_before')
    free_after_idx = header.index('free_after')
    reserve = 64 * 1024 * 1024

    for i in range(len(rows)):
        sent = int(rows[i][sent_idx], 10)
        capacity = int(rows[i][capacity_idx], 10)

        dataset = []
        for j in range(len(rows)):
            row = list(rows[j])
            if j == i:
                row[free_before_idx] = str(sent + reserve)
            dataset.append(row)
        yield dataset

        dataset = []
        for j in range(len(rows)):
            row = list(rows[j])
            if j == i:
                row[free_after_idx] = str(capacity - sent + 1)
            dataset.append(row)
        yield dataset

        dataset = []
        for j in range(len(rows)):
            row = list(rows[j])
            if j == i:
                row[capacity_idx] = str(2 ** 64)
            dataset.append(row)
        yield dataset


def inverted_timings(fields):
    keys = (
        "index_ms",
        "init_ms",
        "io_ms",
        "cache_ms",
        "publish_ms",
        "layout_ms",
        "h2d_ms",
    )
    for key in keys:
        row = dict(fields)
        row["ready_ms"] = "7"
        row[key] = "7.0000000000000001"
        yield row
    for key in keys:
        row = dict(fields)
        row["ready_ms"] = "7e+0"
        row[key] = "70000000000000001e-16"
        yield row


def undersized_cache_trials(header, rows):
    mode_idx = stage_idx = written_idx = cache_read_idx = None
    for index, name in enumerate(header):
        key = str(name).strip().lower()
        if key == "mode":
            mode_idx = index
        elif key == "stage":
            stage_idx = index
        elif key == "written":
            written_idx = index
        elif key == "cache_read":
            cache_read_idx = index

    minima = {
        "B": 128,
        "C": 128 + 116 * (256 * 98304 + 128),
    }

    for target_mode in ("B", "C"):
        dataset = [list(row) for row in rows]
        value = str(minima[target_mode] - 1)

        for row in dataset:
            mode = str(row[mode_idx]).strip().upper()
            stage = str(row[stage_idx]).strip().lower()

            if mode == target_mode:
                if stage == "first":
                    row[written_idx] = value
                elif stage == "cold" or stage == "warm":
                    row[cache_read_idx] = value

        yield dataset


def tight_memory_trials(header, rows):
    free_before_index = header.index("free_before")
    free_after_index = header.index("free_after")
    sent_index = header.index("sent")
    capacity_index = header.index("capacity")
    margin = 64 * 1024 * 1024
    for target_index in range(len(rows)):
        trial = [list(row) for row in rows]
        sent = int(trial[target_index][sent_index])
        capacity = int(trial[target_index][capacity_index])
        trial[target_index][free_before_index] = str(sent + margin + 1)
        trial[target_index][free_after_index] = str(capacity - sent)
        yield trial


def inactive_phase_trials(header, rows):
    mode_col = header.index("mode")
    stage_col = header.index("stage")
    cache_col = header.index("cache_ms")
    publish_col = header.index("publish_ms")
    layout_col = header.index("layout_ms")

    for row_index, row in enumerate(rows):
        mode = row[mode_col]
        stage = row[stage_col]
        targets = ()

        if mode == "A":
            targets = (
                (cache_col, "cache_ms"),
                (publish_col, "publish_ms"),
            )
        elif mode == "B":
            if stage in ("cold", "warm"):
                targets = (
                    (publish_col, "publish_ms"),
                )
        elif mode == "C":
            if stage in ("cold", "warm"):
                targets = (
                    (publish_col, "publish_ms"),
                    (layout_col, "layout_ms"),
                )

        for column_index, phase in targets:
            copied_rows = [list(copied_row) for copied_row in rows]
            copied_rows[row_index][column_index] = "0.25"
            yield phase, copied_rows


def scale_recovery_cases(total):
    for hit in (0, 1):
        for pages in (0, 1, 115, 116):
            scale_size = 25165824 + 128
            missing = 116 - pages
            payload = total - pages * 25165824
            cache_read = pages * scale_size + hit * 5856451
            written = missing * scale_size + (1 - hit) * 5856451
            yield {
                "hit": str(hit),
                "pages": str(pages),
                "payload": str(payload),
                "cache_read": str(cache_read),
                "written": str(written),
                "publish_ms": "1" if written else "0",
                "layout_ms": "2" if missing else "0",
            }


def excess_cache_writes(cases):
    for case in cases:
        if case.get('hit') == '1':
            first = dict(case)
            first['written'] = str(int(case['written']) + 1)
            yield first
            second = dict(case)
            second['written'] = str(int(case['written']) + 25165952)
            yield second


def mismatched_index_trials(header, rows):
    columns = {name: index for index, name in enumerate(header)}
    mode_index = columns["mode"]
    stage_index = columns["stage"]
    written_index = columns["written"]
    cache_read_index = columns["cache_read"]

    for target_mode in ("B", "C"):
        for delta in (-1, 1):
            trial_rows = []
            for source_row in rows:
                row = list(source_row)
                if row[mode_index] == target_mode:
                    stage = row[stage_index]
                    if stage == "first":
                        row[written_index] = str(int(row[written_index]) + delta)
                    elif stage in ("cold", "warm"):
                        row[cache_read_index] = str(int(row[cache_read_index]) + delta)
                trial_rows.append(row)
            yield trial_rows


def alternate_index_trials(header, rows):
    mode_index = header.index('mode')
    stage_index = header.index('stage')
    written_index = header.index('written')
    cache_read_index = header.index('cache_read')
    for index_size in (4096, 8388608):
        copied_rows = [list(row) for row in rows]
        for row in copied_rows:
            mode = row[mode_index]
            if mode == 'B' or mode == 'C':
                value = str(index_size + (116 * 25165952 if mode == 'C' else 0))
                if row[stage_index] == 'first':
                    row[written_index] = value
                else:
                    row[cache_read_index] = value
        yield index_size, copied_rows
