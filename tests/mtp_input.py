"""Probe one candidate MTP input contract using fully verified SM120 histories."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from fp8_projection import run as project
from fp8_weights import scaled
from mtp_map import layout, source
from prefix import rms, sigmoid, unpack
from shared_fp8 import activation
from text_logits import output_weights
from vision_answer import run
from vision_history import COLORS, audit as histories
from vision_project import digest


# EVD-079 covers both 23-position traces through the whole vocabulary.
PINS = {
    'A': '2798f08ea8f1e945523140f772aeddf705788c2eacc4cda410d8975bfb345fcc',
    'B': '9dd46f8f55318f01049f486bef95ae2f976553a05560e1ffae7d38c9ad50f68f',
}


def reader(root):
    params = json.loads((root / 'params.json').read_bytes())
    eps = params['norm_eps']
    assert eps == 1e-5
    tensors = source(root, layout(params))

    def read(name):
        shard, dtype, shape, offset, _, _ = tensors[name]
        data = np.memmap(root / shard, {'BF16': '<u2', 'F32': '<f4'}[dtype], 'r', offset, shape)
        return unpack(data) if dtype == 'BF16' else data

    return read


def audit(prefix, binary, root, tmp, *, with_history=False):
    read = reader(root)
    eps = 1e-5
    we, wh = read('mtp_norm_e.weight'), read('mtp_norm_h.weight')
    weight, scale = read('mtp_linear.weight'), read('mtp_linear.qscale_weight')
    quant = scaled(weight, scale).astype(np.float64)
    weights = output_weights(root)
    gates = sigmoid(unpack(weights['wide_residual_readout.read_logit']))
    norm = unpack(weights['norm.weight'])
    prompts = histories(root)

    def device(x):
        # The verification binary accepts up to 16M elements per invocation.
        return np.concatenate([project(binary, weight[s], scale[s], x)
                               for s in (slice(0, 1536), slice(1536, 3072))])

    controls = np.zeros(4, dtype=int)
    outputs, samples = [], []
    maximum = 0.
    for tag, pin in PINS.items():
        path = tmp / (tag + '.png')
        Image.new('RGB', (28, 28), COLORS[tag]).save(path)
        prompt = prompts[tag, None][:19]
        seq, ids, rows = run(prefix, root, tmp / tag, ['text:aab', 'png:' + str(path)], prompt, 5)
        assert len(seq) == 23 and len(ids) == 5 and digest(rows) == pin
        if with_history:
            # Teacher forcing uses the actual successor, including placeholder
            # ID 10. No future prediction is substituted into the prompt.
            for pos, token in enumerate(prompt[1:]):
                hidden = rows[pos, 247*3072:248*3072].astype(np.float64)
                embed = unpack(weights['tok_embeddings.weight'][token])
                x = np.concatenate((rms(embed, eps) * we, rms(hidden, eps) * wh))
                expected = quant @ activation(x)
                samples.append((token, hidden.astype('<f4'), expected.astype('<f4')))
        for pos, token in enumerate(ids, start=len(prompt)-1):
            assert token == np.argmax(rows[pos, -262144:]) and token != 10
            embed = unpack(weights['tok_embeddings.weight'][token])
            current = unpack(weights['tok_embeddings.weight'][seq[pos]])
            hidden = rows[pos, 247*3072:248*3072].astype(np.float64)
            before = gates @ rows[pos, 244*3072:247*3072].reshape(3, 3072)
            np.testing.assert_allclose(hidden, rms(before, eps) * norm, atol=2e-4, rtol=2e-4)
            e, h = rms(embed, eps), rms(hidden, eps)
            x = np.concatenate((e * we, h * wh)).astype(np.float32)
            expected = quant @ activation(x)
            actual = device(x)
            assert np.isfinite(expected).all()
            np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)
            np.testing.assert_array_equal(actual.view('<u4'), device(x).view('<u4'))
            maximum = max(maximum, float(np.max(np.abs(actual - expected))))
            outputs.append(actual)
            samples.append((token, hidden.astype('<f4'), expected.astype('<f4')))
            for i, pair in enumerate([(rms(current, eps) * we, h * wh), (h * wh, e * we),
                                      (e * wh, h * we), (e * we, rms(before, eps) * wh)]):
                other = quant @ activation(np.concatenate(pair))
                assert np.isfinite(other).all()
                controls[i] += not np.allclose(expected, other, atol=2e-4, rtol=2e-4)
    assert all(controls > 0), controls
    delta = np.max(np.abs(outputs[0] - outputs[5]))
    assert delta > 2e-4
    print('PASS MTP input positions', len(outputs), 'values', np.size(outputs), 'max_abs', maximum,
          'controls', controls.tolist(), 'first_image_delta', delta,
          'repeat=bitwise draft_forward=not_tested', digest(np.stack(outputs)))
    return read, samples


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix')
    parser.add_argument('fp8')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        audit(args.prefix, args.fp8, args.checkpoint, Path(tmp))
