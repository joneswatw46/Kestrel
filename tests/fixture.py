"""Small deterministic, synthetic two-shard checkpoint. No external packages."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

W = "layers.0.experts.7.w2.weight"
S = W + "_scale"
P = "layers.1.attention.wq.weight"
Q = "layers.1.attention.wq.qscale_weight"
B = "layers.0.attention.wq.weight"
A = "consolidated-00001-of-00002.safetensors"
Z = "consolidated-00002-of-00002.safetensors"
DATA = {
    W: (A, "U8", [2, 32], bytes(range(64))),
    Q: (A, "F32", [2, 1], struct.pack("<ff", 0.25, 2)),
    B: (A, "BF16", [2, 2], bytes.fromhex("0080c07f0100803f")),
    P: (Z, "BF16", [2, 32], bytes(reversed(range(128)))),
    S: (Z, "U8", [2, 2], bytes([0, 127, 254, 12])),
}


def write(root, fault=""):
    params = dict(n_layers=2, hybrid_layer_pattern="E*", moe=dict(experts_fake_quant="mxfp4"),
                  converted=dict(PackMxfp4RoutedExperts=True),
                  quantization=dict(qformat_weight="fp8_e4m3", qscheme_weight="BLOCK",
                                    use_ue8m0_for_qscales=True, quantize_attn_projections=True,
                                    quantize_indexer_q_projection=True, block_size_out=1,
                                    block_size_in=16 if fault == "config" else 32))
    (root / "params.json").write_text(json.dumps(params))
    weights = {}
    total = 0
    for shard in (A, Z):
        header = {"__metadata__": {"format": "fixture"}}
        payload = bytearray()
        for k, (file, dtype, shape, data) in DATA.items():
            if file != shard or (fault, k) in [("missing scale", S), ("missing qscale", Q),
                                               ("orphan", P)]:
                continue
            if k == S and fault == "wrong shape":
                shape = [1, 4]
            if k == S and fault == "wrong dtype":
                dtype, data = "F32", bytes(16)
            weights[k] = shard
            start = len(payload)
            payload.extend(data)
            header[k] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(payload)])
        if shard == A:
            if fault == "overlap":
                header[B]["data_offsets"] = [64, 72]
            if fault == "overflow":
                header[W]["shape"] = [2**63, 2]
            if fault == "negative":
                header[W]["data_offsets"][0] = -1
            if fault == "range":
                header[B]["data_offsets"] = [80, 88]
            if fault == "format":
                header[W]["dtype"] = "I8"
            if fault == "size":
                header[Q]["shape"] = [2, 2]
        total += len(payload)
        raw = json.dumps(header).encode()
        if fault == "duplicate" and shard == A:
            raw = b'{"' + W.encode() + b'":{},' + raw[1:]
        raw += b" " * (-len(raw) % 8)
        length = 2**64 - 1 if fault == "length" else len(raw)
        if fault == "truncated" and shard == Z:
            payload.pop()
        if not (fault == "missing shard" and shard == Z):
            (root / shard).write_bytes(struct.pack("<Q", length) + raw + payload)
    if fault == "wrong shard":
        weights[S] = A
    if fault == "missing entry":
        del weights[Q]
    if fault == "extra entry":
        weights["ghost"] = A
    if fault == "escape":
        weights[P] = "../" + Z
    if fault == "omitted shard":
        weights = {k: v for k, v in weights.items() if v == A}
    index = dict(weight_map=weights, metadata=dict(total_size=total + (fault == "total")))
    (root / "consolidated.safetensors.index.json").write_text(json.dumps(index))


def run(root, *args, error=None):
    result = subprocess.run([EXE, root, *args], capture_output=True, timeout=10)
    if error is not None:
        if result.returncode != 1 or result.stdout or error.encode() not in result.stderr:
            raise AssertionError((error, result))
    elif result.returncode or result.stderr:
        raise AssertionError(result)
    return result.stdout


def equal(actual, expected):
    if actual != expected:
        raise AssertionError((actual, expected))


def read(root):
    write(root)
    lines = run(root, "list").decode().splitlines()
    equal(len(lines), len(DATA))
    for line in lines:
        name, shard, dtype, shape, offset, size, scale = line.split("\t")
        file, fmt, dims, data = DATA[name]
        equal((shard, dtype, shape, int(size), scale),
              (file, fmt, ",".join(map(str, dims)), len(data), {W: S, P: Q}.get(name, "")))
        equal((root / file).read_bytes()[int(offset):int(offset)+len(data)], data)
        equal(run(root, "raw", name), data)
    blocks = b"".join(DATA[W][3][i*16:i*16+16] + bytes([s]) for i, s in enumerate(DATA[S][3]))
    equal(run(root, "blocks", W), blocks)
    for name, count, expected in [(W, 4, "pass"), (P, 8, "n/a"), (B, 0, "n/a")]:
        fields = dict(s.split("=") for s in run(root, "check", name).decode().split())
        equal(fields["roundtrip"], expected)
        equal(int(fields["value_bytes"]), len(DATA[name][3]))
        equal(int(fields["scale_bytes"]), count)
        for key in ["index_ms", "read_ms", "reorder_ms", "inverse_check_ms"]:
            equal(float(fields[key]) >= 0, True)
    run(root, "blocks", P, error="expected MXFP4")
    run(root, "raw", "missing", error="unknown tensor")


def failures():
    cases = {
        "config": "unsupported quantization", "missing scale": "missing scale",
        "missing qscale": "missing scale", "orphan": "orphan scale",
        "wrong shape": "incompatible scale", "wrong dtype": "incompatible scale",
        "overlap": "gap or overlap", "overflow": "invalid shape",
        "negative": "invalid unsigned offset", "range": "invalid tensor extent",
        "format": "unsupported dtype", "size": "invalid tensor extent",
        "duplicate": "duplicate key", "length": "invalid header", "truncated": "invalid tensor extent",
        "missing shard": "missing file", "wrong shard": "index mismatch",
        "missing entry": "index mismatch", "extra entry": "incomplete index",
        "escape": "invalid shard name", "total": "total_size", "omitted shard": "invalid shard name",
    }
    for fault, expected in cases.items():
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write(root, fault)
            run(root, "list", error=expected)
    print(len(cases), "malformed inputs rejected")


if __name__ == "__main__":
    EXE, SUITE = sys.argv[1:]
    if SUITE == "read":
        with tempfile.TemporaryDirectory() as directory:
            read(Path(directory))
    elif SUITE == "failures":
        failures()
    elif SUITE == "fd":
        with tempfile.TemporaryDirectory() as directory:
            write(Path(directory))
            subprocess.run([EXE, directory, B], check=True)
    else:
        raise ValueError(SUITE)
