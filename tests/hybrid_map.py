"""Metadata-only prerequisite for extending the fixed official hybrid trunk."""
import argparse
import json
from pathlib import Path


def stages(pattern):
    result, slot, owner = [], 0, None
    previous = ''
    for position, kind in enumerate(pattern):
        if kind in 'M*':
            owner = position
            state = slot if kind == 'M' else None
            slot += kind == 'M'
        elif kind in '-E' and previous in 'M*' and owner is not None:
            state = None
        else:
            raise ValueError('invalid hybrid stage')
        source = owner if kind == 'E' else position
        result.append((position, kind, source, state))
        previous = kind
    return result


def audit(pattern, header):
    plan = stages(pattern)
    assert len(plan) == 72
    assert [pattern.count(x) for x in 'M*-E'] == [32, 8, 4, 28]
    groups = {int(n.split('.')[1]) for n in header if n.startswith('layers.')}
    assert groups == {source for _, _, source, _ in plan}
    count = 0
    def expect(name, dtype, shape):
        nonlocal count
        item = header[name]
        assert item['dtype'] == dtype and item['shape'] == list(shape), name
        count += 1
    def weight(prefix, name, shape, scaled=False):
        expect(prefix+name+'.weight', 'BF16', shape)
        if scaled:
            expect(prefix+name+'.qscale_weight', 'F32', (shape[0], shape[1]//32))
    for _, kind, source, _ in plan:
        p = f'layers.{source}.'
        type_ = 'attention' if kind in 'M*' else 'ffn'
        expect(p+type_+'_norm.weight', 'BF16', (3072,))
        for name in ['reader.read_logit', 'writer.write_logit', 'writer.discount.retention_logit']:
            expect(p+type_+'_connection.'+name, 'BF16', (3,))
        if kind == 'M':
            for name, shape in [('wq',(3072,3072)),('wk',(9216,3072)),('wv',(4608,3072)),
                                ('wo',(3072,1536)),('wo_gate',(1536,3072)),
                                ('w_decay',(24,3072)),('w_beta',(72,3072))]:
                weight(p+'attention.',name,shape)
            for name, shape in [('q_conv1d.weight',(3072,4)),('k_conv1d.weight',(9216,4)),
                                ('v_conv1d.weight',(4608,4)),('decay.A_log',(24,)),
                                ('decay.dt_bias',(24,)),('o_norm.weight',(1536,))]:
                expect(p+'attention.'+name,'BF16',shape)
        elif kind == '*':
            for name, shape in [('wq',(4096,3072)),('wk',(256,3072)),
                                ('wv',(256,3072)),('wo',(3072,4096))]:
                weight(p+'attention.',name,shape,True)
            # Nano 8b1fcd46: four 128-wide queries share one index key.
            # Only wq_b uses a per-row F32 scale for each 32 input columns.
            indexer = p+'attention.indexer.'
            weight(indexer, 'wq_b', (512,3072), True)
            weight(indexer, 'wk', (128,3072))
            weight(indexer, 'weights_proj', (4,3072))
            for suffix in ('.weight', '.bias'):
                expect(indexer+'k_norm'+suffix, 'BF16', (128,))
                expect(indexer+'q_input_norm'+suffix, 'BF16', (3072,))
        elif kind == '-':
            weight(p+'ffn.ffn.','w1',(12288,3072),True)
            weight(p+'ffn.ffn.','w2',(3072,12288),True)
        else:
            expect(p+'shortcut_moe_reader.read_logit','BF16',(3,))
            expect(p+'shortcut_moe_pre_norm.weight','BF16',(3072,))
            expect(p+'router_biases','F32',(512,))
            weight(p,'gate',(512,3072))
            weight(p,'routed_expert_down_proj',(768,3072))
            weight(p,'routed_expert_up_proj',(3072,768))
            expect(p+'routed_expert_norm.weight','BF16',(768,))
            weight(p+'shared_experts.','w1',(4096,3072),True)
            weight(p+'shared_experts.','w2',(3072,4096),True)
            for expert in range(512):
                e = p+f'experts.{expert}.'
                for name, rows, cols in [('w1',4096,768),('w2',768,4096)]:
                    expect(e+name+'.weight','U8',(rows,cols//2))
                    expect(e+name+'.weight_scale','U8',(rows,cols//32))
    return plan, count


def run(checkpoint):
    root = Path(checkpoint)
    pattern = json.loads((root/'params.json').read_text())['hybrid_layer_pattern']
    header = {}
    for file in sorted(root.glob('consolidated-*.safetensors')):
        with file.open('rb') as f:
            size = int.from_bytes(f.read(8),'little')
            for name, item in json.loads(f.read(size)).items():
                if name == '__metadata__':
                    continue
                assert name not in header
                header[name] = item
    index = json.loads((root/'consolidated.safetensors.index.json').read_text())['weight_map']
    assert set(index) == set(header)
    plan, count = audit(pattern, header)
    bad = [pattern[:7]+'*'+pattern[8:]]
    controls = 0
    for variant in bad:
        try:
            audit(variant, header)
        except (AssertionError, KeyError, ValueError):
            controls += 1
    # Model a compact/continuous checkpoint numbering mistake without changing
    # the valid pattern or the tensor layouts, so a count check cannot catch it.
    compacted = {name.replace('layers.7.', 'layers.6.', 1) if name.startswith('layers.7.') else name: item
                 for name, item in header.items()}
    try:
        audit(pattern, compacted)
    except (AssertionError, KeyError, ValueError):
        controls += 1
    for missing in ['layers.7.attention.wq.weight','layers.7.shared_experts.w1.qscale_weight']:
        subset = dict(header)
        del subset[missing]
        try:
            audit(pattern, subset)
        except (AssertionError, KeyError, ValueError):
            controls += 1
    # Keep the tensor count constant. A scale with the right element count
    # still cannot be transposed or attached to the key projection.
    prefix = 'layers.12.attention.indexer.'
    scale = prefix+'wq_b.qscale_weight'
    misplaced = dict(header)
    misplaced[prefix+'wk.qscale_weight'] = misplaced.pop(scale)
    for variant in (misplaced,
                    {**header, scale: dict(header[scale], shape=[96,512])},
                    {**header, scale: dict(header[scale], dtype='BF16')},
                    {**header, prefix+'wk.weight': header['layers.12.attention.wk.weight']}):
        try:
            audit(pattern, variant)
        except (AssertionError, KeyError):
            controls += 1
    assert controls == 8
    print(f'PASS hybrid metadata stages={len(plan)} mixers=40 delta_slots=32 groups=44 tensor_checks={count} controls={controls}/8 GPU_forward=not_tested')
    print('next', [stage for stage in plan if 9 <= stage[0] <= 13])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint')
    run(p.parse_args().checkpoint)
