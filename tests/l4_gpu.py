"""Independent, test-only Nano oracle. Host execution is limited to the self-test."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch as t


def compare(label, got, want, *, bits=False, winners=False):
    if got.shape != want.shape or not got.numel():
        raise ValueError((label, got.shape, want.shape))
    diff = (got.double() - want.double()).abs()
    bad = ~t.isfinite(diff) | ~t.isfinite(want.float())
    if bits:
        bad |= got.float().contiguous().view(t.int32) != want.float().contiguous().view(t.int32)
    else:
        bad |= diff > 2e-4 + 2e-4 * want.double().abs()
    if winners:
        flip = got.argmax(-1) != want.float().argmax(-1)
        bad |= flip.unsqueeze(-1)
    maximum = diff.max().item()
    if bad.any():
        first = int(bad.flatten().byte().argmax())
        at = tuple(map(int, np.unravel_index(first, bad.shape)))
        raise AssertionError((label, at, got[at].item(), want[at].item(), 'max_abs', maximum,
                              'top1' if winners and flip[at[0]] else 'value'))
    return maximum


def quant(x, scale=None):
    blocks = x.float().reshape(-1, 32)
    if scale is None:
        ratio = blocks.abs().amax(1, keepdim=True) / 448
        mantissa, exponent = t.frexp(ratio)
        power = (exponent - (mantissa == .5).int()).clamp(min=-126)
        scale = t.ldexp(t.ones_like(ratio), power)
        blocks = t.where(ratio == 0, t.copysign(t.zeros_like(blocks), blocks), blocks)
    else:
        scale = scale.float().reshape(len(blocks), 1)
        if not (t.frexp(scale)[0] == .5).all():
            raise ValueError("invalid weight scale")
    ratio = (blocks / scale).clamp(-448, 448)
    # E4M3 nearest-even. Float subnormals below the first bin round to signed zero.
    step = t.ldexp(t.ones_like(ratio), (t.frexp(ratio)[1] - 4).clamp(min=-9))
    return ((ratio / step).round() * step * scale).reshape(x.shape).double()


class Weights:
    def __init__(self, root):
        self.root = root
        self.index = {}
        shards = sorted(root.glob('consolidated-*.safetensors'))
        assert len(shards) == 4
        for path in shards:
            with path.open('rb') as f:
                size = int.from_bytes(f.read(8), 'little')
                header = json.loads(f.read(size))
            for name, info in header.items():
                if name == '__metadata__':
                    continue
                assert name not in self.index
                self.index[name] = (path, 8 + size + info['data_offsets'][0],
                                    tuple(info['shape']), info['dtype'])
        self.params = json.loads((root / 'params.json').read_bytes())
        assert self.params['norm_eps'] == 1e-5

    def get(self, name, rows=None):
        path, offset, shape, kind = self.index[name]
        dtype = {'U8': 'u1', 'F32': '<f4', 'BF16': '<u2'}[kind]
        values = np.memmap(path, dtype, 'c', offset, shape)
        if rows is not None:
            values = values[rows]
        raw = t.from_numpy(values).cuda()
        if kind == 'BF16':
            return raw.view(t.bfloat16).double()
        return raw

    def scaled(self, stem):
        return quant(self.get(stem + '.weight'), self.get(stem + '.qscale_weight'))


def projections(w, path):
    raw = np.memmap(path, '<f4', 'c').reshape(15, 8, 3716)
    data = t.from_numpy(raw).cuda()
    layers = [i for i, kind in enumerate(w.params['hybrid_layer_pattern']) if kind == '*']
    assert len(layers) == 8
    expected = []
    for slot, layer in enumerate(layers):
        p = f'layers.{layer}.attention.indexer.'

        def norm(x, name):
            z = x - x.mean(-1, keepdim=True)
            return (z / (z.square().mean(-1, keepdim=True) + 1e-6).sqrt()
                    * w.get(p + name + '.weight') + w.get(p + name + '.bias'))

        x = data[:, slot, :3072].double()
        assert t.isfinite(x).all()
        k = norm(x @ w.get(p + 'wk.weight').T, 'k_norm')
        q = quant(norm(x, 'q_input_norm')) @ w.scaled(p + 'wq_b').T
        mix = x @ w.get(p + 'weights_proj.weight').T
        expected.append(t.cat([k, q, mix], 1))
    compare('projection row,slot,word', data[:, :, 3072:], t.stack(expected, 1), bits=True)
    print('PASS CUDA projection 77280 bits sha256', hashlib.sha256(raw).hexdigest())


def selftest(device):
    from fp8_activation import reference
    from fp8_weights import levels, scaled

    rng = np.random.default_rng(4068)
    x = rng.normal(size=(64, 32)).astype('f')
    table = levels()
    x.ravel()[:126] = (table[1:] + table[:-1]) / 2
    x[-1] = -0.
    scale = np.ones((64, 1), dtype='f')
    data = t.tensor(x, device=device)
    for expected, got in [(reference(x)[1], quant(data)),
                          (scaled(x, scale), quant(data, t.tensor(scale, device=device)))]:
        compare('FP8', got, t.tensor(expected, device=device), bits=True)
    good = t.ones((2, 8), device=device)
    for value, bits in [(float('nan'), False), (float('inf'), False), (1.1, False),
                        (1.00001, True), (1.00001, False)]:
        wrong = good.clone()
        wrong[-1, -1] = value
        try:
            compare('inject', wrong, good, bits=bits, winners=True)
        except AssertionError:
            continue
        raise AssertionError('missed injection')
    print('PASS FP8 calibration and five error injections', device, t.__version__)


@t.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['host-selftest', 'selftest', 'projection'])
    parser.add_argument('root', type=Path, nargs='?')
    parser.add_argument('path', type=Path, nargs='?')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('assertions required')
    if args.mode == 'host-selftest':
        return selftest('cpu')
    assert t.cuda.get_device_capability() == (12, 0)
    start = time.monotonic()
    if args.mode == 'selftest':
        selftest('cuda')
    else:
        projections(Weights(args.root), args.path)
    t.cuda.synchronize()
    print(args.mode, 'wall_s', time.monotonic() - start, 'peak_B', t.cuda.max_memory_allocated())


if __name__ == '__main__':
    main()
