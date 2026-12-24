def retrieval_prompt(count, slot, variant):
    # Builtin int arguments only; bool and int subclasses are rejected.
    if (type(count) is not int or type(slot) is not int or type(variant) is not int or
            count not in (8190, 32766, 131070, 262142) or
            slot not in (0, 1, 2) or variant not in (0, 1)):
        raise ValueError("invalid arguments")

    # Fixed IDs: 1=BOS; 20146=' Record'; 4768=' color'; 1460=' is';
    # 1046='.'; labels A/B/C=(1360,1427,1366);
    # red/green/blue=(6309,16080,18677).
    labels = (1360, 1427, 1366)
    answer_sets = (
        (6309, 16080, 18677),    # variant 0: red, green, blue
        (18677, 6309, 16080),    # variant 1: blue, red, green
    )
    answers = answer_sets[variant]

    # Cyclic pinned Nano filler begins at index 1 after BOS.
    filler = [21691, 14650, 65795, 61423, 29132, 18736, 36864, 1046]
    repeats = (count - 1 + len(filler) - 1) // len(filler)
    ids = [1] + (filler * repeats)[:count - 1]

    # Three embedded records at fixed starts.
    starts = (8, count // 2, count - 24)
    for i in range(3):
        start = starts[i]
        ids[start:start + 6] = [
            20146, labels[i], 4768, 1460, answers[i], 1046
        ]

    # Query suffix requests the color for the selected label slot.
    ids[count - 4:count] = [20146, labels[slot], 4768, 1460]

    prompt = (" ".join(str(token_id) for token_id in ids) + "\n").encode("ascii")
    return prompt, answers[slot]


def retrieval_manifest(count):
    """Freeze all six slot/variant records before running a tier."""
    import hashlib
    records = []
    for slot in range(3):
        for variant in range(2):
            raw_prompt_bytes, answer_int = retrieval_prompt(count, slot, variant)
            digest = hashlib.sha256(raw_prompt_bytes).hexdigest()
            records.append((slot, variant, digest, answer_int))
    return tuple(records)
