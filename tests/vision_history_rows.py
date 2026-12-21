"""Check whether the v15 history fixtures distinguish image identity and patch order."""
import argparse
from pathlib import Path

import numpy as np

from image_pixels import compute
from vision_layers import forward, layer_weights
from vision_patch import bf16, normalized, reference_tensor, rgb
from vision_project import digest, gelu, pack


def audit(pixels, root):
    filters = reference_tensor(root, 'patch_conv', (2048, 3, 14, 14)).reshape(2048, 588)
    scale = reference_tensor(root, 'ln_pre', (2048,))
    inputs = {'A': bytes([20, 100, 199]) * 784, 'B': bytes([199, 100, 20]) * 784,
              'pulse': rgb(28, 28)}
    features = {}
    for tag, data in inputs.items():
        w, h, ids, raw = compute(pixels, 28, 28, 3, data)
        assert (w, h, ids) == (28, 28, [10, 13])
        chw = np.frombuffer(raw, '<f4').reshape(3, 2, 14, 2, 14)
        patches = chw.transpose(1, 3, 0, 2, 4).reshape(4, 588)
        features[tag] = normalized(bf16(bf16(patches) @ filters.T), scale, 1e-5)
    rows, cols = np.indices((2, 2)).reshape(2, -1)
    for layer in range(30):
        weights = layer_weights(root, layer)
        for tag, values in features.items():
            features[tag] = forward(values, rows, cols, weights)
    assert digest(features['pulse']) == '5306e018bd55885b6c1c4cc792df9a893d590dd1b0c022c0edd6d0354d86be7d'
    norm = reference_tensor(root, 'pre_mm_projector_norm', (2048,), prefix='')
    merge = reference_tensor(root, 'patch_merger.merging_layer', (2048, 8192), prefix='')
    win = reference_tensor(root, 'vision_language_adapter.w_in', (3072, 2048), prefix='')
    wout = reference_tensor(root, 'vision_language_adapter.w_out', (3072, 3072), prefix='')

    def project(unit):
        merged = bf16(pack(unit, (2, 2)) @ merge.T)
        return bf16(gelu(bf16(merged @ win.T)) @ wout.T)

    outputs = {}
    for tag, values in features.items():
        unit = normalized(values, norm, 1e-5)
        result = project(unit)
        reversed_result = project(unit[::-1])
        assert np.isfinite(result).all() and np.isfinite(reversed_result).all()
        changed = np.count_nonzero(result != reversed_result)
        print(tag, 'layer29', digest(values), 'projection', digest(result), 'reversed', changed)
        assert (changed > 0) == (tag == 'pulse')
        outputs[tag] = result
    assert digest(outputs['pulse']) == '8f9b3535f8dc330ae5580aef7a6411f4855b76778f788a43fd3999a781cede88'
    changed = np.count_nonzero(outputs['A'] != outputs['B'])
    assert changed > 0
    print('PASS history projection changed', changed, 'of 3072')
    return {tag: row.reshape(3072) for tag, row in outputs.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('pixels')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.pixels, args.checkpoint)
