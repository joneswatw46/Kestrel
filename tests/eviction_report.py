"""Byte-level fields for the single-sequence resident eviction probe."""


def greedy_pair(raw):
    if type(raw) is not bytes or len(raw) < 4 or raw[-1:] != b"\n" or raw.count(b"\n") != 1:
        raise ValueError

    def parse_id(s):
        if not s or len(s) > 6 or (len(s) > 1 and s[0] == 48):
            raise ValueError
        value = 0
        for b in s:
            if b < 48 or b > 57:
                raise ValueError
            value = value * 10 + b - 48
        if value > 262143:
            raise ValueError
        return value

    first, sep, second = raw[:-1].partition(b" ")
    if not sep:
        raise ValueError
    return parse_id(first), parse_id(second)


def audit_tail(rows):
    if type(rows) is not int or not (2049 <= rows <= 262143):
        raise ValueError("rows must be an exact built-in int in [2049,262143]")
    n = rows
    calls = 8 * n
    scores = 8 * n * (n + 1) // 2
    return (
        f"resident_selected rows {n} calls {calls}\n"
        f"resident_index_ranked rows {n} scores {scores}\n"
        f"resident_index_verified rows {n}\n"
        f"resident_index_keys rows {n} {n} {n} {n} {n} {n} {n} {n}\n"
    ).encode("ascii")
