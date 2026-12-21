"""Negative control for the two actual Nano projections and adjacent image layouts."""
import sys
from bisect import bisect_left
from pathlib import Path
import numpy as np
from vision_project import encode, reference_tensor, pack, normalized, gelu, bf16, digest
from vision_patch import rgb
from image_pixels import compute


def check_cuts(order, layouts, vectors, stream):
    # The tested v15 prompt around two adjacent images and the caption aab.
    header = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3]
    caption = [1097, 1419, 4]
    length = len(header) + len(stream) + len(caption)
    assert length == 55
    # Non-image positions stay zero here. The full prefill test covers their embeddings.
    expected = np.zeros((length, 3072))
    expected[len(header):length-len(caption)] = stream
    positions = {}
    cursor = len(header)
    sensitive = set()
    for key in order:
        slots = [cursor + i for i, token in enumerate(layouts[key]) if token == 10]
        positions[key] = slots
        sensitive.update(range(slots[0] + 1, slots[-1] + 1))
        cursor += len(layouts[key])
    detected = set()
    for cut in range(1, length):
        correct = np.zeros_like(expected)
        restarted = np.zeros_like(expected)
        for start, end in ((0, cut), (cut, length)):
            for key, slots in positions.items():
                lo, hi = bisect_left(slots, start), bisect_left(slots, end)
                correct[slots[lo:hi]] = vectors[key][lo:hi]
                restarted[slots[lo:hi]] = vectors[key][:hi-lo]
        assert np.array_equal(correct, expected), (order, cut)
        if not np.array_equal(restarted, expected):
            detected.add(cut)
    assert detected == sensitive and len(detected) == 34, (order, detected)
    print('cuts', order, length - 1, 'detected', len(detected),
          'blind', sorted(set(range(1, length)) - detected))


pixels, root = sys.argv[1], Path(sys.argv[2])
images = encode(root, pixels, {size: [] for size in [(123,57), (57,123)]})
scale = reference_tensor(root, 'pre_mm_projector_norm', (2048,), prefix='')
merge = reference_tensor(root, 'patch_merger.merging_layer', (2048,8192), prefix='')
win = reference_tensor(root, 'vision_language_adapter.w_in', (3072,2048), prefix='')
wout = reference_tensor(root, 'vision_language_adapter.w_out', (3072,3072), prefix='')
expected = {(123,57): '7c2ab094ddb39f02f1e382135d9ffe4e8617954bcaf6785a7b852ebac799b45e',
            (57,123): '12d040c7ec4371b9dc96fe96b73d4e041203126ad7f6c61e303e5037475e4d34'}
layouts, vectors = {}, {}
for size,(grid,raw) in images.items():
    w,h = size
    _,_,ids,_ = compute(pixels,w,h,3,rgb(w,h))
    layouts[size] = ids
    merged = bf16(pack(normalized(raw, scale, 1e-5), grid) @ merge.T)
    features = bf16(gelu(bf16(merged @ win.T)) @ wout.T)
    assert digest(features) == expected[size]
    vectors[size] = features
    slots = [i for i,k in enumerate(ids) if k == 10]
    assert len(slots)==len(features)==15
    wrong = [i for i in range(15) if ids[i] != 10]
    print('continuous', size, 'overwrites', wrong, 'misses', [i for i in slots if i>=15])
    assert wrong and ids[-1]==13
for a,b in [tuple(images),tuple(reversed(images))]:
    ids=layouts[a]+layouts[b]
    slots=[i for i,k in enumerate(ids) if k==10]
    stream=np.zeros((len(ids),3072))
    stream[slots]=np.concatenate([vectors[a],vectors[b]])
    assert not stream[[i for i,k in enumerate(ids) if k!=10]].any()
    correct=stream[slots]
    wrong=np.concatenate([vectors[b],vectors[a]])
    assert np.count_nonzero(np.any(correct!=wrong,axis=1))==30
    print(a,b,'control',len(ids)-len(slots),'swapped_rows',len(slots),'swapped_values',np.count_nonzero(correct!=wrong))
    check_cuts((a, b), layouts, vectors, stream)
