def shifted_key_counts(rows):
    for i in range(8):
        counts = [rows] * 8
        counts[i] -= 1
        counts[(i + 1) % 8] += 1
        yield b"resident_index_keys rows " + b" ".join(str(c).encode("ascii") for c in counts) + b"\n"
