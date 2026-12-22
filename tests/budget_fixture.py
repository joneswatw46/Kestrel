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
