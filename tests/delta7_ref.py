"""Checkpoint layer-7 source and stateful CPU prerequisite; no CUDA claim."""
import argparse
from pathlib import Path
import numpy as np
from experts import index, load
from prefix import tensors, reference, unpack, mixer, rms, sigmoid


def layer_weights(root, layer=7):
    source = index(root, layer)
    assert source and not any('attention' in n and 'qscale_weight' in n for n in source)
    prefix = f'layers.{layer}.'
    return {n[len(prefix):]: unpack(load(source, n))
            for n, entry in source.items() if entry[1] == '<u2' and n.startswith(prefix+'attention')}


def step(w, residual, cache, eps=1e-6):
    port = 'attention_connection.'
    x = rms(sigmoid(w[port+'reader.read_logit']) @ residual, eps) * w['attention_norm.weight']
    block = {n[len('attention.'):]: v for n, v in w.items() if n.startswith('attention.')}
    y = mixer(block, x, cache, eps)
    retain = 1 - .1 * sigmoid(-w[port+'writer.discount.retention_logit'])
    write = 2 * sigmoid(w[port+'writer.write_logit'])
    return retain[:, None] * residual + write[:, None] * y


def audit(checkpoint):
    root = Path(checkpoint)
    source = index(root,7)
    assert source and not any('attention' in n and 'qscale_weight' in n for n in source)
    # Remap only the independent mixer/connection reference, never the source files.
    w = {n.replace('layers.7.','layers.0.',1): unpack(load(source,n))
         for n,entry in source.items() if entry[1] == '<u2' and n.startswith('layers.7.attention')}
    w['tok_embeddings.weight'] = tensors(root)['tok_embeddings.weight']
    def run(seq):
        return np.stack(list(reference(w,seq,1))).reshape(len(seq),2,3,3072)
    seq = [1,42,42,1001,262143,0,17]
    result, replay = run(seq), run(seq)
    assert np.isfinite(result).all() and result.tobytes() == replay.tobytes()
    fresh = run([0,42])
    isolated = run([42])
    assert not np.allclose(result[1,-1],fresh[1,-1],atol=2e-4,rtol=2e-4)
    assert not np.allclose(result[1,-1],isolated[0,-1],atol=2e-4,rtol=2e-4)
    assert result[1,0].tobytes() == fresh[1,0].tobytes()
    print(f'PASS checkpoint-layer7 CPU tokens={len(seq)} values={result.size} reset=exact prefix_control=distinct state_control=distinct tensors={len(w)-1} CUDA=not_tested',flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint')
    audit(p.parse_args().checkpoint)
