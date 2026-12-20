"""Independent full-prefix dense FP8 oracle, reset and dispatch controls."""
import argparse
from pathlib import Path
import subprocess
import numpy as np
from prefix import tensors, reference, unpack
from experts import index, load
from fp8_weights import scaled
from shared_fp8 import activation


def make_dense(checkpoint, layers=(1, 3)):
    matrices = {}
    for layer in layers:
        data = index(Path(checkpoint), layer)
        for part in ('w1','w2'):
            name = f'layers.{layer}.ffn.ffn.{part}'
            raw = unpack(load(data, name + '.weight'))
            matrices[layer,part] = raw, scaled(raw, load(data, name + '.qscale_weight')).astype(np.float64)

    def dense(weights, x, layer, quant=True, rounding=True, short=False):
        x = x.astype(np.float32).astype(np.float64)
        if rounding:
            x = activation(x)
        z = (matrices[layer,'w1'][int(quant)] @ x).astype(np.float32).astype(np.float64)
        h = (np.maximum(16*np.tanh(z/16),0)**2).astype(np.float32).astype(np.float64)
        if rounding:
            if short:
                h[:4096] = activation(h[:4096])
            else:
                h = activation(h)
        return (matrices[layer,'w2'][int(quant)] @ h).astype(np.float32).astype(np.float64)
    return dense


def audit(binary, checkpoint):
    command = [binary, '--dense-fp8', checkpoint]
    for args in ([], ['-1'], ['262144'], ['1a'], ['reset','1'], ['1','reset']):
        p = subprocess.run(command + args, capture_output=True, timeout=15)
        assert p.returncode == 1 and not p.stdout
    seqs = [[1,42,42,1001,262143,0,17], [0,42], [137,8191,65537], [1,42]]
    args = []
    for seq in seqs + seqs[:1]:
        if args:
            args.append('reset')
        args.extend(map(str, seq))
    rows = np.frombuffer(subprocess.check_output(command + args), '<f4').reshape(-1,6,3,3072)
    assert len(rows) == sum(map(len, seqs)) + 7
    assert rows[:7].tobytes() == rows[-7:].tobytes()
    w = tensors(Path(checkpoint))
    dense = make_dense(checkpoint)

    position, maximum, controls = 0, 0., np.zeros(3,dtype=int)
    for seq in seqs:
        expected = np.stack(list(reference(w,seq,5,dense_impl=dense))).reshape(-1,6,3,3072)
        got = rows[position:position+len(seq)]
        assert np.isfinite(got).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(got,expected,atol=2e-4,rtol=2e-4)
        maximum = max(maximum,float(np.max(np.abs(got-expected))))
        for i, opts in enumerate((dict(quant=False),dict(rounding=False),dict(short=True))):
            wrong = np.stack(list(reference(w,seq,5,dense_impl=lambda a,b,c: dense(a,b,c,**opts)))).reshape(-1,6,3,3072)
            controls[i] += sum(not np.allclose(a,b,atol=2e-4,rtol=2e-4) for a,b in zip(expected,wrong))
        position += len(seq)
    assert np.all(controls > 0), controls
    assert not np.allclose(rows[1,-1],rows[8,-1],atol=2e-4,rtol=2e-4)
    print(f'PASS dense CUDA tokens={position} values={position*6*3*3072} max_abs={maximum:.9g} reset=exact controls={controls.tolist()} invalid=6')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('binary')
    p.add_argument('checkpoint')
    a = p.parse_args()
    audit(a.binary,a.checkpoint)
