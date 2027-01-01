"""Synthetic native starts, comparing ordered bindings and realized bytes to main."""
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT), str(ROOT / "tools")]
import first_load_fixture as nano
import nano_exl3 as exl3
from test_kestrel_pack import _write_mixed_exl3_fixture, _write_hf_exl3_dir
from test_muse_nvfp4 import write_muse_fixture
from text.kestrel_pack import convert_to_kestrel
from text.plan import ensure_startup_plan
from text.engine import ProcessEngine, _STARTUP_EVENT, startup_stage, startup_us
import layout


# Captured with the same dump and realization routines linked to the host
# objects at 63819716a0ce54512237c0a57e5ac93414b7630a. Raw and v2 bind
# identically. Base cold Muse v2 tried the absent original shards, so the
# base v2 comparison reused its raw dense image. Sizes exclude the mutable receipt.
# Values are plan, dense, optional experts (SHA-256), v2 payload bytes.
BASE = {
    "nano": (
        "c1918828ee93a96a157deb89614892274dd884a1ffa0d55bd2b1df5b3b972f75",
        "1511e86466dad911749fca49009fa95d5a065c55297a8b35574963c376716422",
        "fb06be7d5c8cb20721fbae63a415565884e742f82fb39cd32c5ccf3fb49a2421", 1790647),
    "unpinned": (
        "c1918828ee93a96a157deb89614892274dd884a1ffa0d55bd2b1df5b3b972f75",
        "1511e86466dad911749fca49009fa95d5a065c55297a8b35574963c376716422",
        "a2d2c20411e06b8198784c55ba16af1926e0352c6f6550fab26f284c9a42ab36", 1790661),
    "muse": (
        "264219fb5c999bfd8770980044bb471cb70b6bf5bda9eec91330d4fc45bb185e",
        "9edd13c658e91a0c5324db0c5149dcc1d8697e0f56d91dd12c31ac54c79cae23", 590645),
    "exl3": (
        "8e30f3222c37f994fcf91caf8a4b2b63a33e0e67e104de93c4718b5fc36d2f74",
        "6299ec131997775dceab644c343bfe6aa64b99cb7d4acd22544929e545d05c77",
        "8eafc7bd411c1f02b9e972a83d2b0a4164eefc5ef51e6b63ad7acc78be4ad44f", 54340456),
    "exl3-mixed": (
        "e0bf55fd49e171429be915825962e7dd764441978837250982523ce64b9f6c64",
        "6299ec131997775dceab644c343bfe6aa64b99cb7d4acd22544929e545d05c77",
        "3381de4ca9f3a477f25989dfc8b744e7916046b7aa369f61a9a2f7dc0963ec9e", 54332260),
}


def mxfp4(root, variant):
    # One GDP mixer with a shortcut MoE. Cover concat, sidecars and both expert roles.
    data = {}

    def add(name, shape, dtype="BF16", unit=None):
        if unit is None:
            unit = {"BF16": b"\x80\x3f", "F32": struct.pack("<f", 1.0)}[dtype]
        data[name] = (nano.SHARDS[len(data) % 4], dtype, shape, unit * math.prod(shape))

    def params(p):
        p.update(hybrid_layer_pattern="ME", dim=256, hidden_dim=256, vocab_size=128,
                 n_heads=1, head_dim=256, max_position_embeddings=4096,
                 dsa=dict(n_heads=1, head_dim=128, topk=128),
                 gdp=dict(n_v_heads=4, num_householder=1, conv_kernel_size=4,
                          qk_head_dim=128, v_head_dim=64))
        p["moe"].update(num_experts=2, num_experts_per_tok=1, expert_hidden_dim=256,
                        expert_latent_dim=256)

    add("norm.weight", [256])
    add("wide_residual_readout.read_logit", [3])
    add("tok_embeddings.weight", [128, 256])
    add("output.weight", [128, 256])
    layer = "layers.0."
    for name in ("attention_norm", "ffn_norm", "shortcut_moe_pre_norm", "routed_expert_norm"):
        add(layer + name + ".weight", [256])
    for port in ("attention_connection.", "ffn_connection."):
        for key in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            add(layer + port + key, [3])
    attn = layer + "attention."
    for key, rows in (("wq", 512), ("wk", 512), ("wv", 256), ("wo_gate", 256),
                      ("wo", 256), ("w_decay", 4), ("w_beta", 4)):
        add(attn + key + ".weight", [rows, 256])
    for key, rows in (("q", 512), ("k", 512), ("v", 256)):
        add(attn + key + "_conv1d.weight", [rows, 1, 4])
    add(attn + "decay.A_log", [4], "F32")
    add(attn + "decay.dt_bias", [4], "F32")
    add(attn + "o_norm.weight", [256])
    add(layer + "shortcut_moe_reader.read_logit", [3])
    add(layer + "gate.weight", [2, 256])
    add(layer + "router_biases", [2])
    add(layer + "routed_expert_down_proj.weight", [256, 256])
    add(layer + "routed_expert_up_proj.weight", [256, 256])
    for w in ("w1", "w2"):
        add(layer + "shared_experts." + w + ".weight", [256, 256])
        add(layer + "shared_experts." + w + ".qscale_weight", [256, 8], "F32")
        for e in range(2):
            name = f"layers.0.experts.{e}.{w}.weight"
            add(name, [256, 128], "U8", bytes([0x12 + variant + e]))
            add(name + "_scale", [256, 8], "U8", b"\x7f")
    with patch.object(nano, "DATA", data):
        nano.write(root, params_update=params)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(base, label, binary):
    raw = base / label
    pack = raw.with_suffix(".kestrel")
    if label == "muse":
        write_muse_fixture(raw)
    elif label.startswith("exl3"):
        raw.mkdir()
        # The binding-only fixture needs complete 256-wide embedding rings
        # to exercise actual CPU realization as well.
        write = exl3._safetensors

        def rings(path, tensors):
            tensors["model.language_model.embed_tokens.trellis"] = (
                "I16", [256, 12 * 49], bytes(256 * 12 * 49 * 2))
            tensors["model.language_model.embed_tokens.signs"] = (
                "F16", [12, 256], bytes(12 * 256 * 2))
            write(path, tensors)

        with patch.object(exl3, "_safetensors", rings):
            (_write_hf_exl3_dir if label == "exl3" else _write_mixed_exl3_fixture)(raw)
    else:
        mxfp4(raw, int(label == "unpinned"))
    cache = base / "cache"
    cache.mkdir()
    # Synthetic raw fixtures cannot match the official hashes. Exercise the
    # real unpinned gate and assert that a pinned Nano start rejects them.
    ensure_startup_plan(raw, cache, pin_official=False, unpinned=True, require_inventory=False)
    convert_to_kestrel(raw, pack, pin_official=False, unpinned=label == "unpinned")
    for root in (raw, pack):
        dest = base / ("dense-" + root.name)
        env = dict(os.environ, KESTREL_CACHE=str(pack if root == pack else cache),
                   KESTREL_UNPINNED_WEIGHTS="1" if root == raw or label == "unpinned" else "0")
        if label == "nano" and root == raw:
            pinned = subprocess.run([binary, root, dest], capture_output=True,
                                    env=dict(env, KESTREL_UNPINNED_WEIGHTS="0"))
            assert pinned.returncode == 1 and b"pinned launch" in pinned.stderr, pinned.stderr
        result = subprocess.run([binary, root, dest], capture_output=True, env=env)
        assert result.returncode == 0, result.stderr.decode()
        trace = result.stderr.decode()
        events = timing(trace)
        assert all(_STARTUP_EVENT.fullmatch(line) for line in trace.splitlines()
                   if line.startswith("kestrel-startup ")), trace
        stages = [event["stage"] for event in events]
        assert stages.count("native_open") == stages.count("native_verify") == 1, events
        outer, = (e for e in events if e["stage"] == "native_open")
        inner, = (e for e in events if e["stage"] == "native_parse_bind")
        expected_format = {
            "nano": "nano_unpinned" if root == raw else "nano_mxfp4",
            "unpinned": "nano_unpinned", "muse": "muse",
            "exl3": "exl3_uniform", "exl3-mixed": "exl3_mixed",
        }
        assert inner["detail"] == expected_format[label], inner
        assert outer["start_us"] <= inner["start_us"]
        assert inner["start_us"] + inner["duration_us"] <= outer["start_us"] + outer["duration_us"]
        for stage in ("dense_cache", "expert_cache"):
            expected = [] if label == "muse" and stage == "expert_cache" else ["build", "reuse"]
            assert [e["detail"] for e in events if e["stage"] == stage] == expected, events
        row = [hashlib.sha256(result.stdout).hexdigest(), digest(dest)]
        if label != "muse":
            row.append(digest(Path(str(dest) + ".experts")))
        if root == pack:
            row.append(sum(p.stat().st_size for p in root.rglob("*")
                           if p.is_file() and p.name != "hash.receipt"))
        assert tuple(row) == BASE[label][:len(row)], (root.name, row)
        print("matched", root.name, flush=True)

        # A same-size edit between preflight and plan must fail even with
        # both images already cached. A fresh start must also reject it.
        victim = max(root.glob("*.safetensors" if root == raw else "*dense.bin"),
                     key=lambda file: file.stat().st_size)
        with subprocess.Popen([binary, root, "--pause"], env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            assert proc.stdout.readline() == b"prepared\n"
            with victim.open("r+b") as f:
                f.seek(-1, 2)
                byte = f.read(1)[0]
                f.seek(-1, 2)
                f.write(bytes([byte ^ 1]))
            _, error = proc.communicate(b"\n", timeout=30)
            assert proc.returncode == 1 and b"source changed" in error, error
        bad = subprocess.run([binary, root, dest], capture_output=True, env=env)
        assert bad.returncode == 1 and b"mismatch" in bad.stderr.lower(), bad.stderr


def timing(log):
    events = []
    for line in log.splitlines():
        if not line.startswith("kestrel-startup "):
            continue
        event = json.loads(line.split(" ", 1)[1])
        assert set(event) == {"stage", "start_us", "duration_us", "detail"}
        assert event["start_us"] > 0 and event["duration_us"] >= 0
        assert "/" not in line
        events.append(event)
    return events


def check_index_and_trace(binary):
    class Name(str):
        comparisons = 0
        __hash__ = str.__hash__

        def __eq__(self, other):
            Name.comparisons += 1
            return super().__eq__(other)

    names = [Name(f"tensor.{i}") for i in range(10000)]
    params = dict(hybrid_layer_pattern="M", n_layers=1)
    assert layout.measure_load_order(params, dict.fromkeys(names), names * 2) == names
    assert Name.comparisons < 10 * len(names)
    trace = subprocess.run([binary], capture_output=True, text=True, check=True).stderr
    # Forward only known machine events from the engine diagnostic pipe.
    rejected = trace.splitlines()[0].replace('"dense_read"', '"private/path"')
    stream = io.StringIO(trace + rejected + "\n")
    engine = object.__new__(ProcessEngine)
    engine.proc = type("Proc", (), {"stderr": stream})()
    engine.pool_workers = None
    engine._stderr_lock = threading.Lock()
    engine._stderr_tail = []
    with contextlib.redirect_stderr(io.StringIO()) as log:
        engine._drain_stderr(engine.proc)
        startup_stage("ready", startup_us(), "muse")
    read, ram, vram, ready = timing(log.getvalue())
    assert read == dict(stage="dense_read", start_us=10, duration_us=30, detail="")
    assert ram == dict(stage="expert_ram_read", start_us=35, duration_us=45, detail="")
    assert vram == dict(stage="expert_vram_read", start_us=20, duration_us=35, detail="")
    assert ready["stage"] == "ready" and ready["detail"] == "muse"


if __name__ == "__main__":
    os.environ["KESTREL_INSPECT"] = str(Path(sys.argv[1]).resolve())
    check_index_and_trace(sys.argv[2])
    for label in BASE:
        with tempfile.TemporaryDirectory() as tmp:
            check(Path(tmp), label, sys.argv[2])
