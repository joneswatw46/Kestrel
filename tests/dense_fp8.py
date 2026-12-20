"""CPU composition prerequisite for early dense FFN FP8; no CUDA claim."""
import argparse
from pathlib import Path
import numpy as np
from experts import index, load
from prefix import tensors, reference, unpack, rms, sigmoid
from fp8_weights import scaled
from shared_fp8 import activation


def audit(checkpoint):
    root = Path(checkpoint)
    w = tensors(root)
    states = np.stack(list(reference(w, [1,42], 5))).reshape(2,6,3,3072)
    for layer in (1,3):
        data = index(root, layer)
        prefix = f'layers.{layer}.ffn'
        raw, quant = [], []
        for part in ('w1','w2'):
            name = prefix + '.ffn.' + part
            matrix = unpack(load(data, name + '.weight'))
            q = scaled(matrix, load(data, name + '.qscale_weight')).astype(np.float64)
            changed = int(np.count_nonzero(q != matrix))
            assert changed > 0
            print(f'PASS dense source layer={layer} part={part} values={matrix.size} changed={changed}', flush=True)
            raw.append(matrix)
            quant.append(q)
        reader = sigmoid(w[prefix + '_connection.reader.read_logit'])
        norm = w[prefix + '_norm.weight']
        def project(x, matrices, rounding=True):
            z = matrices[0] @ (activation(x) if rounding else x)
            hidden = (np.maximum(16*np.tanh(z/16),0)**2).astype(np.float32).astype(np.float64)
            return matrices[1] @ (activation(hidden) if rounding else hidden)
        controls = np.zeros(2, dtype=int)
        for state in states[:,layer]:
            x = (rms(reader @ state)*norm).astype(np.float32).astype(np.float64)
            expected = project(x,quant)
            assert np.isfinite(expected).all()
            for i,wrong in enumerate((project(x,raw),project(x,quant,False))):
                controls[i] += not np.allclose(expected,wrong,atol=2e-4,rtol=2e-4)
        assert np.all(controls==2),controls
        print(f'PASS dense CPU composition layer={layer} positions=2 controls={controls.tolist()} CUDA=not_tested',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint')
    audit(p.parse_args().checkpoint)
