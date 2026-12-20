"""Opt-in Mistral 8b1fcd46 range test. Never feed a sparse file to a model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

REV = "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"
URL = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/" + REV
INDEX = "consolidated.safetensors.index.json"
SHARDS = [
    (2132128, 19998636842, "b8ab3726f7cf96174393661cd101e88de06bc5b60fb8235f82de78496065872d"),
    (2489568, 19978548978, "0028ffb25aaebb42c32db52ba9cd9ade35122b88989f9836f97bc56eea32b60b"),
    (1880680, 19998712196, "af038c1add54b10f1936f9efd14d33848d3d8438540e2319279686d83d58f452"),
    (228456, 3314684526, "b18c9257bd75ed2510d270100f07ea7c3156e299fbc862ec76cbdd5e814ac019"),
]
EXPERT = "layers.12.experts.0.w1.weight"
PROJ = "layers.12.attention.indexer.wq_b."
RANGES = [
    (11569312, 11765919, "7eafa11ac4031928cd85c470c8c5af53d2a5693f451e0d95a97f2e9e03996480"),
    (564036502, 567182229, "4cb15c1644ad49f923a45259ac999502474ae6969e92e778efe0a3a713d0c07a"),
    (4373216042, 4374887209, "16e19502f05538fafea686942a6bb7f79ca1e3661516f0df86cea788d910797a"),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sample(args, cache_name, digest, remote=None, byte_range=None):
    path = args.cache / cache_name
    if not path.exists() and args.fetch:
        cmd = ["curl", "-fsSL", "--max-time", "90", "--max-filesize", "6000000"]
        if byte_range:
            cmd += ["--range", byte_range]
        data = subprocess.check_output(cmd + [f"{URL}/{remote or cache_name}"])
        require(hashlib.sha256(data).hexdigest() == digest, cache_name)
        with path.open("xb") as f:
            f.write(data)
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, cache_name)
    return data


def prepare(args, root, ranges=RANGES):
    params = sample(args, "params.json", "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297")
    index = sample(args, INDEX, "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c")
    (root / "params.json").write_bytes(params)
    (root / INDEX).write_bytes(index)
    locations = json.loads(index)["weight_map"]
    expected = {}
    samples = {}
    for i, (base, size, digest) in enumerate(SHARDS, 1):
        shard = f"consolidated-{i:05}-of-00004.safetensors"
        header = sample(args, shard + ".header", digest, shard, f"0-{base-1}")
        for name, t in json.loads(header[8:]).items():
            require(locations[name] == shard, name)
            a, b = t["data_offsets"]
            scale = ""
            if name + "_scale" in locations:
                scale = name + "_scale"
            elif name.endswith(".weight") and name[:-6] + "qscale_weight" in locations:
                scale = name[:-6] + "qscale_weight"
            expected[name] = [shard, t["dtype"], ",".join(map(str, t["shape"])),
                              str(base + a), str(b - a), scale]
        # Holes describe lengths only. Never read from outside the pinned ranges.
        with (root / shard).open("xb") as out:
            out.write(header)
            out.truncate(size)
            if i == 1:
                for a, b, sha in ranges:
                    data = sample(args, f"{a}-{b}.bin", sha, shard, f"{a}-{b}")
                    out.seek(a)
                    out.write(data)
                    samples[a] = data
    return locations, expected, samples


def verify(args, root):
    locations, expected, samples = prepare(args, root)

    def run(*command):
        return subprocess.check_output([args.exe, root, *command])

    rows = run("list").decode().splitlines()
    require(len(rows) == len(locations) == len(expected) == 60861, "tensor count")
    for row in rows:
        name, *fields = row.split("\t")
        require(expected.pop(name) == fields, name)
    packed = samples[4373216042][:1572864]
    scales = samples[4373216042][1572864:]
    tensors = {EXPERT: packed, EXPERT + "_scale": scales,
               PROJ + "weight": samples[564036502], PROJ + "qscale_weight": samples[11569312]}
    for name, data in tensors.items():
        require(run("raw", name) == data, name)
    require(255 not in scales, "UE8M0 NaN")
    qscales = struct.iter_unpack("<f", tensors[PROJ + "qscale_weight"])
    require(all(math.frexp(x)[0] == 0.5 for x, in qscales), "F32 scale is not a power of two")
    blocks = run("blocks", EXPERT)
    require(blocks[16::17] == scales, "scale order")
    for j in range(16):
        require(blocks[j::17] == packed[j::16], f"packed byte {j}")
    print(f"{REV} index={len(rows)} selected_bytes={sum(map(len, tensors.values()))} PASS")
    for name in [EXPERT, PROJ + "weight"]:
        print(name)
        for _ in range(5):
            print(run("check", name).decode().strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.cache) as temp:
        verify(args, Path(temp))
