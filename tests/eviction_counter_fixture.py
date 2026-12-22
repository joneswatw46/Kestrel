def shifted_key_counts(rows):
    for i in range(8):
        counts = [rows] * 8
        counts[i] -= 1
        counts[(i + 1) % 8] += 1
        yield b"resident_index_keys rows " + b" ".join(str(c).encode("ascii") for c in counts) + b"\n"


def replay_prompt(count):
    if type(count) is not int or count not in (2048, 8190, 32766, 131070, 262142):
        raise ValueError
    if count == 2048:
        return b" ".join([b"1"] * count) + b"\n"
    return b" ".join(
        b"0" if i % 16 == 0 else b"262143" if i % 16 == 15 else str(i).encode("ascii")
        for i in range(count)
    ) + b"\n"
