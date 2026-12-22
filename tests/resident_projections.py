"""Independently replay resident K, Q and mixing weights from captured FP32 readers."""
import hashlib
import json

import numpy as np

from experts import index, load
from indexer12 import layer_norm, normalized_keys, queries
from official import SHARDS, require
from prefix import unpack


def project(x, tensor):
    k = normalized_keys(x, tensor('wk.weight', (128, 3072)),
                        tensor('k_norm.weight', (128,)), tensor('k_norm.bias', (128,)))
    norm = layer_norm(x, tensor('q_input_norm.weight', (3072,)),
                      tensor('q_input_norm.bias', (3072,)))
    q = queries(norm, tensor('wq_b.weight', (512, 3072)),
                tensor('wq_b.qscale_weight', (512, 96), '<f4'))
    mix = x @ tensor('weights_proj.weight', (4, 3072)).T
    # A finite reader can overflow FP32 head mixing. Compare that failure
    # in row and word order with device mismatches in the same batch.
    with np.errstate(over='ignore'):
        return np.column_stack((k, q.reshape(len(x), 512), mix)).astype('<f4')


class CaptureMismatch(ValueError):
    def __init__(self, row, message):
        self.row = row
        super().__init__(message)


def verify_slot(rows, slot, layer, tensor):
    # A bad reader invalidates its own projection, not earlier rows.
    require(len(rows) > 0, f'empty capture slot={slot} layer={layer}')
    invalid = np.argwhere(~np.isfinite(rows[:, :3072]))
    end = invalid[0, 0] if len(invalid) else len(rows)
    if end:
        expected = project(rows[:end, :3072].astype(np.float64), tensor)
        actual = rows[:end, 3072:].view('<u4')
        bits = expected.view('<u4')
        invalid_reference = ~np.isfinite(expected)
        failures = invalid_reference | (actual != bits)
        if failures.any():
            row, word = np.argwhere(failures)[0]
            if invalid_reference[row, word]:
                raise CaptureMismatch(
                    row, f'nonfinite FP32 resident projection slot={slot} layer={layer} row={row} word={word}')
            raise CaptureMismatch(
                row, f'projection mismatch slot={slot} layer={layer} row={row} word={word} '
                     f'device={actual[row, word]:08x} host={bits[row, word]:08x}')
    if len(invalid):
        row, word = invalid[0]
        raise CaptureMismatch(row, f'nonfinite capture slot={slot} layer={layer} row={row} reader={word}')


def verify_slots(data, layers, tensor_for):
    # Weight reads are grouped by layer, but captures are token-major.
    # Later slots can precede a known mismatch only on strictly earlier rows.
    first = None
    for slot, layer in enumerate(layers):
        end = first.row if first is not None else len(data)
        try:
            verify_slot(data[:end, slot], slot, layer, tensor_for(layer))
        except CaptureMismatch as error:
            if error.row == 0:
                raise
            first = error
    if first is not None:
        raise first


def verify_projections(root, raw, count):
    params = (root / 'params.json').read_bytes()
    require(hashlib.sha256(params).hexdigest() ==
            '71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297', 'params.json')
    layers = [i for i, tag in enumerate(json.loads(params)['hybrid_layer_pattern']) if tag == '*']
    require(len(layers) == 8, 'indexer layer count')
    shards = [root / f'consolidated-{i:05}-of-00004.safetensors' for i in range(1, 5)]
    require(sorted(root.glob('consolidated-*.safetensors')) == shards, 'unexpected shard set')
    for path, (base, size, digest) in zip(shards, SHARDS, strict=True):
        with path.open('rb') as file:
            require(path.stat().st_size == size and hashlib.sha256(file.read(base)).hexdigest() == digest,
                    path.name)
    data = np.frombuffer(raw, '<f4').reshape(count, 8, 3716)

    def tensor_for(layer):
        source = index(root, layer)

        def tensor(suffix, shape, dtype='<u2'):
            name = f'layers.{layer}.attention.indexer.{suffix}'
            require(source[name][1] == dtype and source[name][3] == shape, name)
            raw_weight = load(source, name)
            value = raw_weight if dtype == '<f4' else unpack(raw_weight)
            require(np.isfinite(value).all(), name)
            return value

        return tensor

    verify_slots(data, layers, tensor_for)
    print(f'PASS resident projections rows={count} slots=8 values={count * 8 * 644} '
          f'sha256={hashlib.sha256(raw).hexdigest()}')


def self_test():
    # Balanced pairs make the reader and key means exactly zero. Q sees
    # normalized inputs, mixing must still see the original magnitudes.
    x = np.zeros((2, 3716), dtype='<f4')
    x[:, :3072:2] = [[2], [4]]
    x[:, 1:3072:2] = -x[:, :3072:2]
    for row, amplitude in enumerate((2., 4.)):
        x[row, 3072:3200] = x[row, :128].astype(float) / (amplitude**2 + 1e-6)**.5
    x[:, 3200:3712:2] = 1
    x[:, 3201:3712:2] = -1
    x[:, 3712:] = 2 * x[:, :4]

    def tensor(name, shape, dtype='<u2'):
        if name.endswith('bias'):
            return np.zeros(shape)
        if len(shape) == 1 or dtype == '<f4':
            return np.ones(shape, dtype=np.float32)
        return 2 * np.eye(*shape) if name == 'weights_proj.weight' else np.eye(*shape)

    def reject(wrong, prefix):
        try:
            verify_slot(wrong, 7, 64, tensor)
        except ValueError as error:
            require(str(error).startswith(prefix), str(error))
        else:
            raise AssertionError(f'missed {prefix}')

    verify_slot(x, 7, 64, tensor)
    reject(x[:0], 'empty capture slot=7 layer=64')
    # Even matching infinities must fail. A preceding finite difference
    # still wins, including when both faults are on the same row.
    overflow = x.copy()
    overflow[1, :3072] = np.sign(x[1, :3072]) * np.finfo(np.float32).max
    overflow[1, 3072:3200] = np.sign(x[1, 3072:3200])
    overflow[1, 3712:] = np.sign(x[1, 3712:]) * np.inf
    reject(overflow, 'nonfinite FP32 resident projection slot=7 layer=64 row=1 word=640')
    for row in (0, 1):
        wrong = overflow.copy()
        wrong.view('<u4')[row, 3199] ^= 1
        reject(wrong, f'projection mismatch slot=7 layer=64 row={row} word=127 ')
    for row, column in ((0, 3715), (1, 0), (1, 3072)):
        wrong = x.copy()
        wrong.view('<u4')[0, 3072 + 127] ^= 1
        wrong[row, column] = np.nan
        reject(wrong, 'projection mismatch slot=7 layer=64 row=0 word=127 ')
    wrong = x.copy()
    wrong[1, 3072] = np.inf
    reject(wrong, 'projection mismatch slot=7 layer=64 row=1 word=0 ')
    wrong[1, 3071] = -np.inf
    reject(wrong, 'nonfinite capture slot=7 layer=64 row=1 reader=3071')
    for word in (0, 127, 128, 639, 640, 643):
        wrong = x.copy()
        wrong.view('<u4')[1, 3072 + word] ^= 1
        reject(wrong, f'projection mismatch slot=7 layer=64 row=1 word={word} ')
    data = np.repeat(x[:, None, :], 2, axis=1)
    data.view('<u4')[1, 0, 3072] ^= 1
    for row, column, prefix in (
            (1, 0, 'projection mismatch slot=0 layer=5 row=1 word=0 '),
            (0, 3715, 'projection mismatch slot=1 layer=12 row=0 word=643 '),
            (0, 2, 'nonfinite capture slot=1 layer=12 row=0 reader=2')):
        wrong = data.copy()
        wrong[row, 1, column] = np.inf
        try:
            verify_slots(wrong, (5, 12), lambda _: tensor)
        except CaptureMismatch as error:
            require(str(error).startswith(prefix), str(error))
        else:
            raise AssertionError(f'missed {prefix}')
    print('PASS synthetic projections K/Q/mix first and last words')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true', required=True)
    parser.parse_args()
    self_test()
