"""Audit the pinned Nano MTP tensors before attempting draft inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

from official import INDEX, SHARDS, require


def layout(params):
    mtp = params['mtp']
    require((mtp['n_layers'], mtp['depth']) == (1, 3), 'draft layer count or depth')
    require(mtp['target_activation_layers'] == '-1' and mtp['norm_strategy'] == 'megatron',
            'draft input')
    require(mtp['is_moe'] and mtp['shortcut_moe'] and mtp['nope'] == 'nope', 'draft block')
    dsa = mtp['dsa']
    require(dsa['fp8_indexer'] and dsa['fp8_kv_cache'] is False, 'draft KV format')
    require((dsa['n_heads'], dsa['head_dim'], dsa['topk']) == (4, 128, 2048), 'indexer')
    require((params['dim'], params['moe']['num_experts']) == (3072, 512), 'model size')
    result = {}

    def field(name, shape, dtype='BF16', scale=''):
        require(name not in result, name)
        result[name] = (dtype, tuple(shape), scale)

    def scaled(name, rows, cols):
        scale = name + '.qscale_weight'
        field(name + '.weight', (rows, cols), scale=scale)
        field(scale, (rows, cols // 32), 'F32')

    block = 'mtp_layers.0.'
    for norm in ('mtp_norm', 'mtp_norm_e', 'mtp_norm_h', block + 'attention_norm',
                 block + 'ffn_norm', block + 'shortcut_moe_pre_norm'):
        field(norm + '.weight', (3072,))
    scaled('mtp_linear', 3072, 6144)
    for name, rows, cols in [('wq', 4096, 3072), ('wk', 256, 3072),
                             ('wv', 256, 3072), ('wo', 3072, 4096)]:
        scaled(block + 'attention.' + name, rows, cols)
    indexer = block + 'attention.indexer.'
    scaled(indexer + 'wq_b', 512, 3072)
    field(indexer + 'wk.weight', (128, 3072))
    field(indexer + 'weights_proj.weight', (4, 3072))
    for suffix in ('.weight', '.bias'):
        field(indexer + 'k_norm' + suffix, (128,))
        field(indexer + 'q_input_norm' + suffix, (3072,))
    field(block + 'router_biases', (512,), 'F32')
    field(block + 'gate.weight', (512, 3072))
    field(block + 'routed_expert_down_proj.weight', (768, 3072))
    field(block + 'routed_expert_up_proj.weight', (3072, 768))
    field(block + 'routed_expert_norm.weight', (768,))
    scaled(block + 'shared_experts.w1', 4096, 3072)
    scaled(block + 'shared_experts.w2', 3072, 4096)
    for expert in range(512):
        for name, rows, cols in [('w1', 4096, 768), ('w2', 768, 4096)]:
            weight = f'{block}experts.{expert}.{name}.weight'
            field(weight, (rows, cols // 2), 'U8', weight + '_scale')
            field(weight + '_scale', (rows, cols // 32), 'U8')
    return result


def source(root, expected):
    index = json.loads((root / INDEX).read_bytes())['weight_map']
    require({k for k in index if k.startswith('mtp_')} == expected.keys(), 'MTP index')
    rows = {}
    for i, (base, size, sha) in enumerate(SHARDS, 1):
        shard = f'consolidated-{i:05}-of-00004.safetensors'
        with (root / shard).open('rb') as f:
            header = f.read(base)
        require(hashlib.sha256(header).hexdigest() == sha, shard)
        for name, item in json.loads(header[8:]).items():
            if not name.startswith('mtp_'):
                continue
            require(name not in rows and index[name] == shard, name)
            dtype, shape, scale = expected[name]
            require((item['dtype'], tuple(item['shape'])) == (dtype, shape), name)
            start, end = item['data_offsets']
            count = math.prod(shape) * {'U8': 1, 'BF16': 2, 'F32': 4}[dtype]
            require(0 <= start < end <= size - base and end - start == count, name)
            rows[name] = (shard, dtype, shape, base + start, count, scale)
    require(rows.keys() == expected.keys(), 'MTP headers')
    return rows


def compare(actual, expected):
    require(actual.keys() == expected.keys(), 'MTP names')
    for name, fields in expected.items():
        require(actual[name] == fields, name)


def controls(params, expected):
    mtp = params['mtp']
    for change in (dict(n_layers=mtp['depth']), dict(dsa=params['dsa'])):
        try:
            layout(dict(params, mtp=dict(mtp, **change)))
        except ValueError:
            continue
        raise AssertionError(change)
    e, h = 'mtp_norm_e.weight', 'mtp_norm_h.weight'
    linear = 'mtp_linear.weight'
    shard, dtype, shape, offset, count, scale = expected[linear]
    variants = [{e: expected[h], h: expected[e]},
                {linear: (shard, dtype, shape[::-1], offset, count, scale)},
                {linear: (shard, dtype, shape, offset, count, '')}]
    for change in variants:
        try:
            compare({**expected, **change}, expected)
        except ValueError:
            continue
        raise AssertionError(change)
    print('PASS MTP controls layer-count KV-format norm-swap transpose missing-scale')


def audit(exe, root):
    params = json.loads((root / 'params.json').read_bytes())
    expected = source(root, layout(params))
    controls(params, expected)
    actual = {}
    for row in subprocess.check_output([exe, root, 'list'], text=True).splitlines():
        if row.startswith('mtp_'):
            name, shard, dtype, shape, offset, size, scale = row.split('\t')
            require(name not in actual, name)
            actual[name] = (shard, dtype, tuple(map(int, shape.split(','))), int(offset),
                            int(size), scale)
    compare(actual, expected)
    total = sum(fields[4] for fields in actual.values())
    require(len(actual) == 2081 and total == 1878470656, 'MTP coverage')
    print('PASS MTP layout', len(actual), 'bytes', total, 'scaled', sum(bool(v[5]) for v in actual.values()))

    names = ['mtp_norm_e.weight', 'mtp_norm_h.weight', 'mtp_linear.weight',
             'mtp_layers.0.attention.indexer.wq_b.weight', 'mtp_layers.0.experts.0.w1.weight',
             'mtp_layers.0.experts.511.w2.weight']
    names += [expected[n][5] for n in names if expected[n][5]]
    hashes = {}
    for name in names:
        shard, _, _, offset, size, _ = expected[name]
        with (root / shard).open('rb') as f:
            f.seek(offset)
            data = f.read(size)
        require(len(data) == size and subprocess.check_output([exe, root, 'raw', name]) == data, name)
        hashes[name] = hashlib.sha256(data).hexdigest()
    require(hashes[names[0]] != hashes[names[1]], 'indistinguishable input norms')
    print('PASS MTP raw', len(hashes), 'bytes', sum(expected[n][4] for n in names),
          'distinct_input_norms=True draft_forward=not_tested')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.exe, args.checkpoint)
