"""Deterministic local adapter, never a trained checkpoint."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

TARGET = "layers.0.attention.wq"
STEM = "base_model.model." + TARGET + ".lora_"
CONFIG = dict(peft_type="LORA", base_model_name_or_path="mistralai/NemoChonk-Nano-95B-A7B-Preview",
              revision="8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07", target_modules=[TARGET],
              r=3, lora_alpha=6, bias="none", use_dora=False, rank_pattern={})


def fixture(root, dtype="F32", fault="", **changes):
    config = dict(CONFIG, **changes)
    (root / "adapter_config.json").write_text(json.dumps(config))
    header = {"__metadata__": {"format": "pt"}}
    data = bytearray()
    matrices = {}
    for kind, shape, seed in [("B", [3072, 3], 37), ("A", [3, 3072], 71)]:
        vals = [(((i * seed + i // 13) % 127) - 63) / 2048 for i in range(9216)]
        if fault == "nan":
            vals[5] = float("nan")
        matrices[kind] = vals
        start = len(data)
        raw = struct.pack("<9216f", *vals)
        if dtype == "BF16":
            raw = b"".join(raw[i+2:i+4] for i in range(0, len(raw), 4))
        data.extend(raw)
        header[STEM + kind + ".weight"] = dict(shape=shape, dtype=dtype, data_offsets=[start, len(data)])
    a = header[STEM + "A.weight"]
    if fault == "transpose":
        a["shape"].reverse()
    if fault == "missing":
        del header[STEM + "A.weight"]
    if fault == "overlap":
        a["data_offsets"] = [0, len(data)//2]
    if fault == "extra":
        header["unknown"] = a
    if fault == "truncated":
        data.pop()
    if fault == "trailing":
        data.append(0)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    (root / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    return matrices


def formats(exe, root):
    for dtype in ("BF16", "F32"):
        fixture(root, dtype)
        result = subprocess.check_output([exe, root, "lora"], text=True)
        if result.strip() != "rank=3 scale=2 device_bytes=73740":
            raise ValueError(result)
    cases = [dict(fault=s) for s in ("nan", "missing", "extra", "overlap", "truncated",
                                     "transpose", "trailing")]
    cases += [dict(revision="main"), dict(base_model_name_or_path="other"), dict(r=0),
              dict(r=257), dict(r=4), dict(lora_alpha=0), dict(use_dora=True),
              dict(use_rslora=True), dict(bias="all"), dict(target_modules=["wq"]),
              dict(dtype="I32"), dict(rank_pattern={"other": 3})]
    for case in cases:
        fixture(root, **case)
        result = subprocess.run([exe, root, "lora"], capture_output=True)
        if result.returncode != 1 or result.stdout or not result.stderr:
            raise ValueError(case)
    print(f"PASS adapter BF16/F32, rejected={len(cases)}")


def cuda(exe, checkpoint, root):
    import numpy as np
    from prefix import tensors, reference
    ids = [1, 42, 17]
    args = [checkpoint, *map(str, ids)]
    base = subprocess.check_output([exe, *args])
    w = tensors(Path(checkpoint))
    key = TARGET + ".weight"
    original = w[key]
    for dtype in ("BF16", "F32"):
        ab = fixture(root, dtype)
        # Build an independent dense update, leaving the source file untouched.
        a = np.array(ab["A"]).reshape(3, 3072)
        b = np.array(ab["B"]).reshape(3072, 3)
        w[key] = original + 2 * (b @ a)
        expected = np.stack(list(reference(w, ids, 5)))
        result = subprocess.check_output([exe, "--lora", root, *args, "reset", *args[1:]])
        if result[:len(base)] != result[len(base):] or result[:len(base)] == base:
            raise ValueError("LoRA reset or unchanged output")
        actual = np.frombuffer(result[:len(base)], "<f4").reshape(expected.shape)
        if not np.isfinite(expected).all():
            raise ValueError("invalid reference")
        np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)
        effect = np.abs(actual - np.frombuffer(base, "<f4").reshape(expected.shape)).max()
        if effect <= 2e-4:
            raise ValueError("insensitive LoRA control")
        print(f"PASS {dtype} values={actual.size} max_abs={abs(actual-expected).max():.9g} change={effect:.9g}")
    if subprocess.check_output([exe, *args]) != base:
        raise ValueError("disabled adapter regression")
    print("PASS disabled=bitwise reset=bitwise")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        if len(sys.argv) == 2:
            formats(sys.argv[1], Path(tmp))
        else:
            cuda(sys.argv[1], sys.argv[2], Path(tmp))
