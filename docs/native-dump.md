# Native diagnostic dumps

`KESTREL_NATIVE_DUMP` is off unless the variable is set to a directory. Dumping does not change kernel math, quantization, load, or generation numerics. `--diag-dump` is still not wired to mistral5.

Serial residual dumps stay on the existing contract: a serial window (`rows==1`, not a batch) writes `t{pos}_{emb|gdp|sdsa|moe|mlp}{layer}.f32` after the residual write-back, plus `t{pos}_ids{layer}.i32`. Nano residual files are 36,864 bytes (3 streams × 3072 FP32, little-endian).

The same flag also writes SDSA mixer internals after `sdsa()` returns and before the residual write-back. Every SDSA layer is dumped for each serial token; Phase 2 comparison needs at least token 0 and token 1 of layer 5. Each device copy waits on `cudaStreamSynchronize`. Files are little-endian.

Nano / V1 geometry: `E=3072`, `n_head=16`, `head_dim=256`, `qd=4096`, `qkv.rows=4608` (Q|K|V = 4096|256|256), `idx_heads=4`, `idx_dim=128`, `idx_q.rows=512`, `idx_kw.rows=144`, `top_k=2048`. Decode short prefixes use `sdsa_attend` into `w.att`. When `pos+1<=top_k`, `idx_scores` and `idx_topk` return without writing `w.sel`, and attention reads keys `0..pos`. The dump then writes that dense range into `_sel.i32`, with unused slots set to `-1`.

| File | Dtype | Shape (Nano) | Bytes | Source |
| --- | --- | --- | ---: | --- |
| `t{t}_sdsa{L}_xa.f32` | FP32 | 3072 | 12288 | mixer read-in `w.xa` |
| `t{t}_sdsa{L}_qkv.f32` | FP32 | 4608 | 18432 | packed QKV `w.proj` |
| `t{t}_sdsa{L}_q.f32` | FP32 | 4096 | 16384 | Q slice of QKV |
| `t{t}_sdsa{L}_k.f32` | FP32 | 256 | 1024 | K slice of QKV |
| `t{t}_sdsa{L}_v.f32` | FP32 | 256 | 1024 | V slice of QKV |
| `t{t}_sdsa{L}_xln.f32` | FP32 | 3072 | 12288 | indexer LayerNorm `w.xln` |
| `t{t}_sdsa{L}_iq.f32` | FP32 | 512 | 2048 | indexer query `w.iq` |
| `t{t}_sdsa{L}_kw.f32` | FP32 | 144 | 576 | indexer key proj `w.kw` |
| `t{t}_sdsa{L}_qf.f32` | FP32 | 512 | 2048 | prepared indexer query `w.qf` |
| `t{t}_sdsa{L}_qw.f32` | FP32 | 4 | 16 | indexer head weights `w.qw` |
| `t{t}_sdsa{L}_kv.fp8` | raw | KV row | 528 | pack `--kv fp8` cache row at `t`: 256+256 E4M3 then 4 FP32 scales |
| `t{t}_sdsa{L}_kv.i8` | raw | KV row | 528 | pack `--kv int8` cache row at `t`: 256+256 int8 then 4 FP32 absmax scales |
| `t{t}_sdsa{L}_kv.bf16` | raw | KV row | 1024 | MTP cache row at `t`: 256+256 BF16, no scales |
| `t{t}_sdsa{L}_kv.f32` | raw | KV row | 2048 | native official cache row at `t`: 256+256 FP32, no scales |
| `t{t}_sdsa{L}_idx.fp8` | raw | indexer row | 132 | 128 E4M3 then 1 FP32 scale |
| `t{t}_sdsa{L}_sel.i32` | INT32 | 2048 | 8192 | keys attention used: `w.sel` when `pos+1>top_k`, else `0..pos` then `-1` |
| `t{t}_sdsa{L}_att.f32` | FP32 | 4096 | 16384 | attention output `w.att` |
| `t{t}_sdsa{L}_upd.f32` | FP32 | 3072 | 12288 | mixer update `w.upd` |

Required Phase 2 names are the layer-5 set, for example `t0_sdsa5_xa.f32` and `t1_sdsa5_upd.f32`. Residual `t1_sdsa5.f32` remains the 36,864-byte stream dump.

The host dump writer rejects a null or short buffer and does not leave a partial file. Host FP8 decode is for a later comparison only.
