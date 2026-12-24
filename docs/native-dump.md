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

The same flag also writes MoE internals after the shared FFN and the routed join, and before the residual write-back. Every serial MoE layer is dumped for each serial token; Phase 2 comparison needs at least token 0 and token 1 of layer 32. Each device copy waits on `cudaStreamSynchronize` of both the main and side streams. Files are little-endian.

Nano / V1 MoE geometry: `E=3072`, `n_expert=512`, `n_used=10`, `n_latent=768`, `n_ff_exp=4096`, `routed_scale=3.16`. Official order is shortcut residual → reader+RMS → router sigmoid+bias top-10 → latent down 3072→768 → per-expert MXFP4 w1/act/w2 → weighted sum → latent RMSNorm → latent up 768→3072. Shared MLP reads the mixer-after residual. Combine is `retain*after + write*(shared+routed)`.

| File | Dtype | Shape (Nano) | Bytes | Source |
| --- | --- | --- | ---: | --- |
| `t{t}_moe{L}_xr.f32` | FP32 | 3072 | 12288 | routed reader input `w.xr` |
| `t{t}_moe{L}_rlog.f32` | FP32 | 512 | 2048 | router logits `w.rlog` |
| `t{t}_moe{L}_rw.f32` | FP32 | 10 | 40 | router weights `w.rw` |
| `t{t}_moe{L}_lat.f32` | FP32 | 768 | 3072 | latent down `w.lat` |
| `t{t}_moe{L}_latq.f32` | FP32 | 768 | 3072 | native official: FP32 latent GEMM input `w.lat`; pack: production q8_1 latent `w.exq` decoded to FP32 |
| `t{t}_moe{L}_w1.f32` | FP32 | 10×4096 | 163840 | per-slot expert w1 / up GEMM, slot-major in router id order |
| `t{t}_moe{L}_act.f32` | FP32 | 10×4096 | 163840 | per-slot FP32 squared-ReLU `relu(16*tanh(w1/16))^2` |
| `t{t}_moe{L}_actq.f32` | FP32 | 10×4096 | 163840 | native official: production FP32 act; pack: production q8_1 activation `hq` decoded to FP32, slot-major |
| `t{t}_moe{L}_w2.f32` | FP32 | 10×768 | 30720 | per-slot w2/output rows; copy of production `w.ex_rows` |
| `t{t}_moe{L}_ex.f32` | FP32 | 10×768 | 30720 | expert rows `w.ex_rows`, expert-major in router id order |
| `t{t}_moe{L}_latn.f32` | FP32 | 768 | 3072 | combined+normed latent `w.latn` |
| `t{t}_moe{L}_routed.f32` | FP32 | 3072 | 12288 | routed up-proj `w.routed` |
| `t{t}_moe{L}_xf.f32` | FP32 | 3072 | 12288 | shared MLP input `w.xf` |
| `t{t}_moe{L}_ffh.f32` | FP32 | 4096 | 16384 | shared hidden after up/act `w.ffh` |
| `t{t}_moe{L}_sh.f32` | FP32 | 3072 | 12288 | shared MLP output `w.upd` before residual write-back |

Required Phase 2 names are the layer-32 set, for example `t0_moe32_xr.f32`, `t0_moe32_w1.f32`, and `t1_moe32_sh.f32`. Residual `t{t}_moe{L}.f32` remains the 36,864-byte post-combine dump. Existing `t{t}_ids{L}.i32` stays.

Native official decode keeps latent and hidden activations in FP32 into the MXFP4 expert GEMM. Production scratch then holds FP32 act at offset 0 and FP32 w1 at `2*fa`. `_latq` copies `w.lat`. `_w1`, `_act`, and `_actq` copy those production FP32 planes and scatter with `ex_dst`. `_actq` matches `_act` on that path.

The pack / Basalt fused expert kernel still writes q8_1 `hq` and does not leave FP32 w1. Dump-only reconstruction re-runs the same grouped expert math into separate dump buffers with `native_grouped_set_relu2_fused(false)`, then restores the previous fused flag. Unfused gateless halves reconstruct slot-major w1 as `c < 2048 ? gate[e*2048+c] : up[e*2048+c-2048]`, scattered with `ex_dst`. FP32 act is `relu(16*tanh(w1/16))^2`. Pack `_latq` and `_actq` decode production `w.exq` and production scratch `hq` (`ex_scr + 3*fa`); pack `_actq` is never the dump-only recompute. `_w2` and `_ex` both come from production `w.ex_rows`. The new files are written when the serial plan pointers exist and `ex_dst` covers every `n_used` slot. `off_card()` is the doorbell/handoff flag and stays true even when every expert is in VRAM, so it is not a skip condition. If a selected expert is missing from the card, the plan is incomplete and the new files are skipped rather than written as zeros.

`tests/moe_internal_dump.py` writes the same MoE internal filenames from official weights, a layer, a 3×3072 shortcut residual, and a 3×3072 mixer-after residual, including `_w1`, `_act`, and `_w2` from MoE7 / `matrix()` math. It does not write `_latq` or `_actq`. It uses MoE7 / `scaled()` math, does not run the trunk, and does not write full-vocab logits.

The host dump writer rejects a null or short buffer and does not leave a partial file. Host FP8 decode is for a later comparison only.
