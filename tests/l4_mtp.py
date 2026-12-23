"""SM120 L4 oracle. Never import the native runner or trust its caches."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch as t

from hybrid_map import stages
from l4_gpu import Weights, compare, quant

D = 3072
V = 262144
WIDTH = 248 * D + V
PROMPT = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665,
          37, 3, 10, 13, 1097, 1419, 4]


def rms(x):
    return x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt()


def act(x):
    return (16 * t.tanh(x / 16)).relu().square()


def causal(q, k, v):
    score = q.reshape(-1, 16, 256).transpose(0, 1) @ k.T / 16
    future = t.ones_like(score[0], dtype=t.bool).triu(1)
    prob = t.softmax(score.masked_fill(future, -t.inf), -1)
    return (prob @ v).transpose(0, 1).reshape(len(q), -1).float().double()


def attention(w, p, x):
    scaled = quant(x)
    q, k, v = [(scaled @ w.scaled(p + 'w' + name).T).float().double() for name in 'qkv']
    context = causal(q, k, v)
    out = (quant(context) @ w.scaled(p + 'wo').T).float().double()
    return q, k, v, context, out


def recurrence(q, k, v, beta, decay):
    # Keep causal updates in time order. Parallelize heads and features.
    state = q.new_zeros((24, 128, 64))
    output = v.new_empty((len(q), 24, 64))
    for i in range(len(q)):
        state.mul_(decay[i, :, None, None])
        for j in range(3):
            key = k[i, :, j:j+1]
            error = v[i, :, j:j+1] - key.bmm(state)
            state.add_((beta[i, :, j, None, None] * key.transpose(1, 2)) * error)
        output[i] = q[i, :, None].bmm(state).squeeze(1)
    return output / (128 ** .5)


def mixer(w, p, x):
    def linear(name):
        return x @ w.get(p + 'w' + name + '.weight').T

    def convolve(name):
        rows = linear(name)
        hist = t.nn.functional.pad(rows, (0, 0, 3, 0)).unfold(0, 4, 1)
        z = (hist * w.get(p + name + '_conv1d.weight')).sum(-1)
        return z * z.sigmoid()

    def unit(a):
        return a / (a.square().sum(-1, keepdim=True) + 1e-6).sqrt()

    q = unit(convolve('q').reshape(-1, 24, 128))
    k = unit(convolve('k').reshape(-1, 24, 3, 128))
    v = convolve('v').reshape(-1, 24, 3, 64)
    beta = linear('_beta').sigmoid().reshape(-1, 24, 3)
    z = linear('_decay') + w.get(p + 'decay.dt_bias')
    decay = (-w.get(p + 'decay.A_log').exp() * t.logaddexp(z.new_zeros(()), z)).exp()
    y = recurrence(q, k, v, beta, decay)
    gate = linear('o_gate').reshape(-1, 24, 64)
    y = rms(y * gate * gate.sigmoid()).flatten(1) * w.get(p + 'o_norm.weight')
    return y @ w.get(p + 'wo.weight').T


def decode(raw, scales):
    if (scales == 255).any():
        raise ValueError("invalid E8M0 exponent")
    table = t.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.],
                     dtype=t.float64, device=raw.device)
    codes = t.stack((raw & 15, raw >> 4), -1).long()
    values = table[codes].reshape(*scales.shape, 32)
    return t.ldexp(values, (scales.int() - 127).unsqueeze(-1)).flatten(1)


def select(logits, bias):
    scores = logits.sigmoid()
    ids = t.argsort(scores + bias, dim=1, stable=True, descending=True)[:, :10]
    kept = scores.gather(1, ids)
    return ids, 3.16 * kept / kept.sum(1, keepdim=True)


def routed(w, p, source, wrong, draft=False):
    norm = w.get(p + 'shortcut_moe_pre_norm.weight')
    gate = w.get(p + 'gate.weight')
    bias = w.get(p + 'router_biases')
    x = rms(source) * norm
    logits = x @ gate.T
    ids, weights = select(logits, bias)
    controls = [(rms(wrong) * norm) @ gate.T]
    if draft:
        controls.extend(x @ w.get(f'layers.{i}.gate.weight').T for i in (5, 12))
    for other in controls:
        assert (select(other, bias)[0] != ids).any()
        assert not t.allclose(logits, other, atol=2e-4, rtol=2e-4)
    latent = x @ w.get(p + 'routed_expert_down_proj.weight').T
    outputs = latent.new_empty((*ids.shape, 768))
    groups = {}
    for i, row in enumerate(ids.tolist()):
        for j, expert in enumerate(row):
            groups.setdefault(expert, []).append((i, j))
    for expert, pairs in groups.items():
        rows, ranks = t.tensor(pairs, device=x.device).T
        y = latent[rows]
        for name in ('w1', 'w2'):
            key = p + f'experts.{expert}.{name}.weight'
            y = y @ decode(w.get(key), w.get(key + '_scale')).T
            if name == 'w1':
                y = act(y)
        outputs[rows, ranks] = y
    combined = (outputs * weights.unsqueeze(-1)).sum(1)
    y = rms(combined) * w.get(p + 'routed_expert_norm.weight')
    return logits, ids, weights, y @ w.get(p + 'routed_expert_up_proj.weight').T


def feed(w, p, x, *, single):
    for name in ('w1', 'w2'):
        x = quant(x) @ w.scaled(p + name).T
        if single:
            x = x.float().double()
        if name == 'w1':
            x = act(x)
    return x


def read(w, name, state):
    return w.get(name + '.read_logit').sigmoid() @ state


def vocabulary(w, hidden, actual, label):
    expected = hidden @ w.get('output.weight').T
    tied = hidden @ w.get('tok_embeddings.weight', slice(128)).T
    assert not t.allclose(tied, expected[:, :128], atol=2e-4, rtol=2e-4)
    err = compare(label, actual, expected, winners=True)
    print(label, 'rows', len(actual), 'scores', actual.numel(), 'top1', len(actual),
          'max_abs', err, flush=True)
    return expected.float().argmax(1)


def trunk(w, seq, trace, image):
    plan = stages(w.params['hybrid_layer_pattern'])
    assert len(plan) == 72 and trace.shape == (len(seq), WIDTH)
    slots = [i for i, v in enumerate(seq) if v == 10]
    assert slots == [14] and image.shape == (D,)
    embed = w.get('tok_embeddings.weight', seq)
    embed[14] = image
    state = embed[:, None].expand(-1, 3, -1)
    rows = trace[:, :247*D].reshape(len(seq), 247, D)
    compare('embedding', rows[:, :3], state, bits=True)
    cursor = 3
    maximum = 0.
    before = None
    for stage, kind, layer, slot in plan:
        p = f'layers.{layer}.'
        op = 'attention' if kind in 'M*' else 'ffn'
        source = p + op + '_connection.'
        gain = w.get(p + op + '_norm.weight')
        x = rms(read(w, source + 'reader', state)) * gain
        retain = 1 - .1 * (-w.get(source + 'writer.discount.retention_logit')).sigmoid()
        write = 2 * w.get(source + 'writer.write_logit').sigmoid()

        def update(output):
            return state * retain[None, :, None] + output[:, None] * write[None, :, None]

        if kind in 'M*':
            before = state
            def apply(a):
                if kind == 'M':
                    return mixer(w, p + 'attention.', a)
                return attention(w, p + 'attention.', a)[-1]
            y = apply(x)
            if stage >= 14:
                cold = apply(x[-1:])
                assert not t.allclose(update(cold)[-1], update(y)[-1], atol=2e-4, rtol=2e-4)
        elif kind == '-':
            y = feed(w, p + 'ffn.ffn.', x, single=True)
        else:
            assert kind == 'E' and plan[stage - 1][2] == layer and before is not None
            reader = p + 'shortcut_moe_reader'
            branch = routed(w, p, read(w, reader, before), read(w, reader, state))[-1]
            early = rms(read(w, source + 'reader', before)) * gain
            shared, stale = feed(w, p + 'shared_experts.', t.cat((x, early)), single=False).chunk(2)
            err = compare(f'shared {layer}', rows[:, cursor], shared)
            maximum = max(maximum, err)
            cursor += 1
            y = shared + branch
            for wrong in (shared, stale + branch):
                assert not t.allclose(update(y), update(wrong), atol=2e-4, rtol=2e-4)
            before = None
        state = update(y)
        err = compare(f'stage {stage} {kind}', rows[:, cursor:cursor+3], state)
        maximum = max(maximum, err)
        cursor += 3
        print('stage', stage, kind, 'max_abs', err, flush=True)
    assert cursor == 247
    hidden = rms(read(w, 'wide_residual_readout', state)) * w.get('norm.weight')
    err = compare('hidden', trace[:, 247*D:248*D], hidden)
    print('trunk', len(seq), 'max_abs', maximum, 'hidden_max', err, flush=True)
    return vocabulary(w, hidden, trace[:, -V:], 'target')


def fuse(w, tokens, hidden):
    embed = w.get('tok_embeddings.weight', tokens)
    x = t.cat([rms(embed) * w.get('mtp_norm_e.weight'),
               rms(hidden.double()) * w.get('mtp_norm_h.weight')], dim=-1)
    return (quant(x) @ w.scaled('mtp_linear').T).float().double()


def draft(w, inputs, records, label):
    p = 'mtp_layers.0.'
    def capture(key):
        return t.from_numpy(records['block'][key]).cuda()

    expected = []
    for fused in inputs:
        x = rms(fused) * w.get(p + 'attention_norm.weight')
        pieces = (fused, *attention(w, p + 'attention.', x))
        if len(inputs) > 1:
            pieces = [piece[-1:] for piece in pieces]
        expected.append(t.cat(pieces, 1))
    features = t.cat(expected)
    compare(label + ' attention', capture('attention'), features)
    fused = features[:, :D]
    residual = (fused.float() + features[:, -D:].float()).double()
    logits, ids, weights, branch = routed(w, p, fused, residual, draft=True)
    if not t.equal(capture('ids').long(), ids):
        raise AssertionError((label, 'route order', (capture('ids') != ids).nonzero()[0].tolist()))
    shared, early = feed(w, p + 'shared_experts.',
                         rms(t.cat([residual, fused])) * w.get(p + 'ffn_norm.weight'),
                         single=True).chunk(2)
    assert not t.allclose(shared, early, atol=2e-4, rtol=2e-4)
    hidden = rms(residual + (branch + shared)) * w.get('mtp_norm.weight')
    for key, ref in [('logits', logits), ('weights', weights), ('routed', branch),
                     ('shared', shared), ('hidden', hidden)]:
        print(label, key, 'max_abs', compare(key, capture(key), ref), flush=True)
    best = vocabulary(w, hidden, t.from_numpy(records['output']).cuda(), label)
    return best, hidden.float()


def calibration(w, path):
    # Only the pinned CPU-verified prefix is a calibration fixture. This
    # function cannot issue an L4 receipt or produce an input for the engine.
    old = np.memmap(path, '<f4', 'c').reshape(2, 390, WIDTH)
    for row in old:
        assert hashlib.sha256(row).hexdigest() == (
            'cc08f3cc5b9a5d10f7e85a8d36cc7e002406ac49aafbd75972e627667c999356')
    trace = t.from_numpy(old[0, :23]).cuda()
    seq = PROMPT + trace[18:22, -V:].argmax(1).tolist()
    trunk(w, seq, trace, trace[14, :D].double())
    print('CALIBRATION ONLY real CPU-checked prefix rows=23')


def selftest(device):
    rng = np.random.default_rng(4068)
    def values(*shape):
        return rng.normal(size=shape)
    def tensor(x):
        return t.tensor(x, device=device)
    q, k, v = values(5, 4096), values(5, 256), values(5, 256)
    expected = []
    for i, row in enumerate(q):
        scores = row.reshape(16, 256) @ k[:i+1].T / 16
        prob = np.exp(scores - scores.max(1, keepdims=True))
        expected.append((prob / prob.sum(1, keepdims=True) @ v[:i+1]).ravel())
    compare('causality', causal(*map(tensor, (q, k, v))), tensor(np.stack(expected)), bits=True)
    q, k, v = values(4, 24, 128), values(4, 24, 3, 128) / 12, values(4, 24, 3, 64)
    b, d = rng.random((4, 24, 3)), rng.random((4, 24))
    state = np.zeros((24, 128, 64))
    expected = []
    for i in range(4):
        state *= d[i, :, None, None]
        for j in range(3):
            key = k[i, :, j]
            err = v[i, :, j] - np.einsum('hi,hij->hj', key, state)
            state += np.einsum('h,hi,hj->hij', b[i, :, j], key, err)
        expected.append(np.einsum('hi,hij->hj', q[i], state) / np.sqrt(128))
    compare('recurrent', recurrence(*map(tensor, (q, k, v, b, d))), tensor(np.stack(expected)), bits=True)
    raw = np.arange(256, dtype='u1').reshape(16, 16)
    scale = np.arange(119, 135, dtype='u1')[:, None]
    ref = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])
    code = np.stack([raw % 16, raw // 16], -1).reshape(16, 32)
    expected = np.copysign(ref[code % 8], 7.5 - code) * np.exp2(scale.astype(float)-127)
    compare('MXFP4', decode(tensor(raw), tensor(scale)), tensor(expected), bits=True)
    scale[0] = 255
    try:
        decode(tensor(raw), tensor(scale))
    except ValueError:
        pass
    else:
        raise AssertionError('missed invalid scale')
    ids, weights = select(tensor(np.zeros((2, 512))), tensor(np.zeros(512)))
    assert ids.tolist() == [list(range(10))] * 2
    assert (weights.sum(1) - 3.16).abs().max() < 1e-12
    print('PASS causal, recurrent, MXFP4, invalid exponent, tied routing', device)


def verify(w, mode, folder):
    def load(name):
        return np.load(folder / (name + '.npy'), mmap_mode='c', allow_pickle=False)
    if mode == 'paths':
        trace = t.from_numpy(load('trace')).cuda()
        order = load('order').tolist()
        first = [order.index(i) for i in range(max(order)+1)]
        unique = trace[first]
        compare('repeat and reset', trace, unique[order], bits=True)
        seen = set(range(len(PROMPT)))
        for indices, tokens in zip(load('parents'), load('suffixes'), strict=True):
            rows = indices[indices >= 0].tolist()
            seen.update(rows)
            seq = PROMPT + tokens[tokens >= 0].tolist()
            trunk(w, seq, unique[list(range(len(PROMPT))) + rows], unique[14, :D].double())
        assert seen == set(order)
        print('PASS physical paths', len(order), 'unique', len(seen), flush=True)
        return
    seq = load('tokens').tolist()
    if mode == 'target':
        trace = t.from_numpy(load('trace')).cuda()
        best = trunk(w, seq, trace, t.from_numpy(load('image')).cuda().double())
        ids = load('ids').tolist()
        assert ids and best[-len(ids):].tolist() == ids
    elif mode == 'draft':
        assert len(seq) == 390
        base = fuse(w, seq, t.from_numpy(load('states')).cuda())
        draft(w, [base], load('fresh'), 'draft')
        windows = load('windows')
        assert windows.shape == (2, 3)
        paths = [base[:387], base[:388]]
        for step in range(3):
            ids, hidden = draft(w, paths, windows[:, step], f'recursive {step}')
            if step < 2:
                next_rows = fuse(w, ids.tolist(), hidden)
                paths = [t.cat([path, row[None]]) for path, row in zip(paths, next_rows, strict=True)]


@t.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['host-selftest', 'calibrate', 'target', 'draft', 'paths'])
    parser.add_argument('root', type=Path, nargs='?')
    parser.add_argument('file', type=Path, nargs='?')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('assertions required')
    if args.mode == 'host-selftest':
        return selftest('cpu')
    assert t.cuda.get_device_capability() == (12, 0)
    start = time.monotonic()
    w = Weights(args.root)
    if args.mode == 'calibrate':
        selftest('cuda')
        calibration(w, args.file)
    else:
        verify(w, args.mode, args.file)
    t.cuda.synchronize()
    print(args.mode, 'wall_s', time.monotonic() - start, 'peak_B', t.cuda.max_memory_allocated())


if __name__ == '__main__':
    main()
