"""Byte-level fields for the single-sequence resident eviction probe."""


def greedy_pair(raw, *, verify_first=None):
    if type(raw) is not bytes:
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

    # prefix.cu flushes the first ID with a space before predicting the next.
    # Never infer an answer from a truncated prefix without that delimiter.
    sep = raw.find(b" ", 0, 7)
    if sep < 0:
        raise ValueError
    first = parse_id(raw[:sep])
    if verify_first is not None:
        verify_first(first)
    if not raw.endswith(b"\n") or len(raw) > sep + 8:
        raise ValueError
    return first, parse_id(raw[sep + 1:-1])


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


def check_audit_tail(raw, rows):
    """Compare exact bytes and identify the earliest bad counter or key slot."""
    expected = audit_tail(rows)
    if raw == expected:
        return
    actual = raw.split(b"\n", 4)
    for index, line in enumerate(expected.splitlines()):
        marker = line.partition(b" ")[0].decode("ascii")
        if index == len(actual) - 1 and not actual[index]:
            raise ValueError(f"missing {marker}")
        if line == actual[index]:
            if index == len(actual) - 1:
                raise ValueError(f"missing LF after {marker}")
            continue
        fields = actual[index].split(b" ", 10)
        wanted = line.split(b" ")
        for pos, value in enumerate(wanted):
            if pos < len(fields) and fields[pos] == value:
                continue
            if value.isdigit():
                label = (f"slot={pos - 2}" if marker == "resident_index_keys"
                         else wanted[pos - 1].decode("ascii"))
                got = repr(fields[pos][:24]) if pos < len(fields) else "missing"
                raise ValueError(f"{marker} {label} expected={value.decode('ascii')} got={got}")
            break
        raise ValueError(f"malformed {marker}")
    raise ValueError("extra bytes after resident_index_keys")


def validate_prompt(raw, rows):
    if type(raw) is not bytes:
        raise ValueError("raw must be bytes")
    if type(rows) is not int:
        raise ValueError("rows must be int")
    if rows < 2049 or rows > 262143:
        raise ValueError("rows out of range")

    token_count = rows - 1
    total_length = len(raw)
    if total_length < 2 * token_count or total_length > 7 * token_count:
        raise ValueError("input length out of bounds")

    if raw[-1:] != b"\n":
        raise ValueError("must end with one LF")

    tokens = raw[:-1].split(b" ")
    if len(tokens) != token_count:
        raise ValueError("wrong token count")

    for position, token in enumerate(tokens):
        length = len(token)
        if length < 1 or length > 6:
            raise ValueError(f"token length invalid at position={position}")
        if length > 1 and token[0] == 48:
            raise ValueError(f"leading zero at position={position}")
        for char in token:
            if char < 48 or char > 57:
                raise ValueError(f"non-decimal token at position={position}")
        value = int(token)
        if value > 262143:
            raise ValueError(f"token ID out of range at position={position}")

    return None
