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
