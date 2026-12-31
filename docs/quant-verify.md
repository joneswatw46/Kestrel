# Quant verification harness

The default CPU suite stays offline. Real-weight checks use `-L realweights` and a cache directory. They fetch only safetensors headers and a small tensor slice with HTTP range requests.

Official Nano MXFP4/BF16 weights are the reference. EXL3 is the first format adapter. Dense BF16 and qscale-restored matrices use cosine 0.98 and relative L2 0.20. Official MXFP4 experts use cosine 0.97 and relative L2 0.25, because that compare includes MXFP4 error as well as the format under test.

```sh
ctest --test-dir build -L realweights --output-on-failure
```

## Adding a new quant format

Add one adapter module and register it in `tests/quant_realweights.py`. The adapter must provide:

1. `name`, Hugging Face `repo` resolve URL, and `index_file`.
2. `slice_tensors()` — checkpoint tensor names to download for the representative slice.
3. `matrix_pairs()` — `(label, quant_matrix_id, official_tensor_name)` for every matrix compared with the official reference.
4. `copy_pairs()` — the same mapping for norms, gates, and other non-matrix tensors.
5. `shape_audit(quant_headers, official_headers, official_index)` — return a list of mismatches. Each mapped matrix and copy must match the official rows, cols, and required parts.
6. `prepare(downloaded)` — build whatever the CPU dequant path needs from the cached slice.
7. `dequant_matrix(matrix_id)` — CPU dequant to float32 with the official `[rows, cols]` layout.
8. `load_copy(tensor_name)` — CPU decode of a non-matrix tensor to float32.
9. `forward_weights()` — dense MLP `(norm, w1, w2)` used by the one-layer forward compare.

The harness owns header fetch, range download, cache, cosine / relative-L2 metrics, the dense-MLP forward, and the speculative draft/verify head smoke. The slice includes `lm_head` / official `output.weight`. After dequant, the smoke gathers a 16-aligned draft map, scores one hidden state through the verify head and the draft head, and compares both logit vectors with the official head. A static role audit also checks that the adapter binds every dest the runtime needs for `spec > 0` and vision. The same audit checks that a uniform EXL3 pack keeps the grouped prompt expert path: native EXL3 records per-expert blob sizes even at one bitrate, and a prefill longer than a decode window must read the VRAM-tier pointer table rather than the mixed-rate v8 staging table. Chunks of at most 256 rows stay on the fused trellis kernel. Longer uniform chunks dequant each expert once to FP16 and GEMM that expert's tokens; experts with at most 24 rows stay fused. The long path reads blob addresses from the host copy of the VRAM-tier table, and the audit checks buffer extents for 257-, 258-, 4096-, and 16384-row chunks, including mixed fused/GEMM plans. Do not put machine paths in the adapter.
