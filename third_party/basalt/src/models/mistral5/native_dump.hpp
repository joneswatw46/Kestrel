// Host-only diagnostic dump writer for KESTREL_NATIVE_DUMP.
// Off unless the environment variable is set and non-empty. Does not change kernel math.
//
// Residual dumps (unchanged contract, written by session_forward.cpp):
//   t{pos}_{emb|gdp|sdsa|moe|mlp}{layer}.f32   FP32 LE, 3 streams x n_embd (Nano: 36864 bytes)
//   t{pos}_ids{layer}.i32                     INT32 LE, n_used expert ids
//
// SDSA internals (serial window, rows==1, non-batch; at least token 0/1 layer 5; every SDSA layer is written):
//   t{pos}_sdsa{layer}_xa.f32    FP32 LE  [n_embd]                 mixer read-in          Nano 3072 / 12288 B
//   t{pos}_sdsa{layer}_qkv.f32   FP32 LE  [qkv.rows]               Q|K|V packed          Nano 4608 / 18432 B
//   t{pos}_sdsa{layer}_q.f32     FP32 LE  [n_head * head_dim]      queries               Nano 4096 / 16384 B
//   t{pos}_sdsa{layer}_k.f32     FP32 LE  [head_dim]               key                   Nano 256 / 1024 B
//   t{pos}_sdsa{layer}_v.f32     FP32 LE  [head_dim]               value                 Nano 256 / 1024 B
//   t{pos}_sdsa{layer}_xln.f32   FP32 LE  [n_embd]                 indexer LayerNorm     Nano 3072 / 12288 B
//   t{pos}_sdsa{layer}_iq.f32    FP32 LE  [idx_heads * idx_dim]   indexer query         Nano 512 / 2048 B
//   t{pos}_sdsa{layer}_kw.f32    FP32 LE  [idx_kw.rows]           indexer k + weights   Nano 144 / 576 B
//   t{pos}_sdsa{layer}_qf.f32    FP32 LE  [idx_heads * idx_dim]   prepared indexer q    Nano 512 / 2048 B
//   t{pos}_sdsa{layer}_qw.f32    FP32 LE  [idx_heads]             indexer head weights  Nano 4 / 16 B
//   t{pos}_sdsa{layer}_kv.fp8    raw      cache row at pos        KV FP8 + 4 scales     Nano 528 B  (native official and pack --kv fp8)
//   t{pos}_sdsa{layer}_kv.i8     raw      cache row at pos        KV int8 + 4 scales    Nano 528 B  (pack --kv int8)
//   t{pos}_sdsa{layer}_kv.bf16   raw      cache row at pos        KV BF16, no scales    Nano 1024 B (MTP)
//   t{pos}_sdsa{layer}_kv.f32    raw      cache row at pos        KV FP32, no scales    Nano 2048 B (dump/debug of old native FP32 KV)
//   t{pos}_sdsa{layer}_idx.fp8   raw      indexer cache row      128 E4M3 + fp32 scale  Nano 132 B
//   t{pos}_sdsa{layer}_sel.i32   INT32 LE [top_k]                 keys attention used   Nano 2048 / 8192 B
//     When pos+1 <= top_k, idx_topk does not write w.sel; the dump stores 0..pos then -1 padding.
//   t{pos}_sdsa{layer}_att.f32   FP32 LE  [n_head * head_dim]      attention output      Nano 4096 / 16384 B
//   t{pos}_sdsa{layer}_upd.f32   FP32 LE  [n_embd]                 mixer update          Nano 3072 / 12288 B
//
// MoE internals (serial window, rows==1, non-batch; after shared FFN and routed join, before residual write-back;
// at least token 0/1 layer 32; every serial MoE layer is written):
//   t{pos}_moe{layer}_xr.f32     FP32 LE  [n_embd]                 routed reader input   Nano 3072 / 12288 B
//   t{pos}_moe{layer}_rlog.f32   FP32 LE  [n_expert]               router logits         Nano 512 / 2048 B
//   t{pos}_moe{layer}_rw.f32     FP32 LE  [n_used]                 router weights        Nano 10 / 40 B
//   t{pos}_moe{layer}_lat.f32    FP32 LE  [n_latent]               latent down           Nano 768 / 3072 B
//   t{pos}_moe{layer}_latq.f32   FP32 LE  [n_latent]               GEMM latent input     Nano 768 / 3072 B
//     Native official and pack: q8_1 w.exq decoded.
//     Production w.exq: 36-byte blocks (fp16 d, fp16 s, int8 qs[32]); value = fp16(d) * qs[i].
//   t{pos}_moe{layer}_w1.f32     FP32 LE  [n_used * n_ff_exp]      expert w1 / up GEMM   Nano 10x4096 / 163840 B
//     Slot-major in router id order. Dump-only unfused reconstruction; production fused path does not write FP32 w1.
//   t{pos}_moe{layer}_act.f32    FP32 LE  [n_used * n_ff_exp]      squared-ReLU act      Nano 10x4096 / 163840 B
//     relu(16*tanh(w1/16))^2 from the dump-only FP32 w1.
//   t{pos}_moe{layer}_actq.f32   FP32 LE  [n_used * n_ff_exp]      GEMM act input        Nano 10x4096 / 163840 B
//     Native official and pack: q8_1 hq decoded.
//     Production scratch hq at ex_scr + 3*fa, scattered to slots with ex_dst.
//   t{pos}_moe{layer}_w2.f32     FP32 LE  [n_used * n_latent]      expert w2 / output    Nano 10x768 / 30720 B
//     Copy of production w.ex_rows (same bytes as _ex.f32).
//   t{pos}_moe{layer}_ex.f32     FP32 LE  [n_used * n_latent]      expert rows           Nano 10x768 / 30720 B
//     Expert-major in router id / slot order.
//   t{pos}_moe{layer}_latn.f32   FP32 LE  [n_latent]               combined+normed latent Nano 768 / 3072 B
//   t{pos}_moe{layer}_routed.f32 FP32 LE  [n_embd]                 routed up-proj        Nano 3072 / 12288 B
//   t{pos}_moe{layer}_xf.f32     FP32 LE  [n_embd]                 shared MLP input      Nano 3072 / 12288 B
//   t{pos}_moe{layer}_ffh.f32    FP32 LE  [n_ff_exp]               shared hidden up/act  Nano 4096 / 16384 B
//   t{pos}_moe{layer}_sh.f32     FP32 LE  [n_embd]                 shared MLP output     Nano 3072 / 12288 B
//     Source is w.upd before residual write-back. Residual t{pos}_moe{layer}.f32 stays the 36864-byte post-combine dump.
//
// All device copies happen after cudaStreamSynchronize. Host FP8 decode is comparison-only.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5 {

/// Nano / V1 SDSA geometry used by the dump contract. Live dumps still take sizes from Geometry.
constexpr int kNativeDumpLayer = 5;
constexpr int kNativeDumpE = 3072;
constexpr int kNativeDumpHeads = 16;
constexpr int kNativeDumpHeadDim = 256;
constexpr int kNativeDumpQd = 4096;
constexpr int kNativeDumpQkv = 4608;
constexpr int kNativeDumpIdxHeads = 4;
constexpr int kNativeDumpIdxDim = 128;
constexpr int kNativeDumpIq = 512;
constexpr int kNativeDumpKw = 144;
constexpr int kNativeDumpQw = 4;
constexpr int kNativeDumpTopK = 2048;
constexpr std::size_t kNativeDumpKvRowBytes = 528;      // 2 * 256 E4M3/int8 + 4 fp32 scales
constexpr std::size_t kNativeDumpKvBf16RowBytes = 1024;  // 2 * 256 BF16, MTP
constexpr std::size_t kNativeDumpKvFp32RowBytes = 2048;  // 2 * 256 FP32, dump/debug of old native FP32 KV
constexpr std::size_t kNativeDumpIdxRowBytes = 132;   // 128 E4M3 + 1 fp32 scale
constexpr std::size_t kNativeDumpResidualBytes = 36864;  // 3 * 3072 * 4

/// Nano / V1 MoE geometry used by the dump contract. Live dumps still take sizes from Geometry.
constexpr int kNativeDumpMoeLayer = 32;
constexpr int kNativeDumpExperts = 512;
constexpr int kNativeDumpUsed = 10;
constexpr int kNativeDumpLatent = 768;
constexpr int kNativeDumpFfExp = 4096;
constexpr std::size_t kNativeDumpMoeXrBytes = 12288;      // 3072 FP32
constexpr std::size_t kNativeDumpMoeRlogBytes = 2048;     // 512 FP32
constexpr std::size_t kNativeDumpMoeRwBytes = 40;         // 10 FP32
constexpr std::size_t kNativeDumpMoeLatBytes = 3072;      // 768 FP32
constexpr std::size_t kNativeDumpMoeExBytes = 30720;      // 10 * 768 FP32
constexpr std::size_t kNativeDumpMoeLatnBytes = 3072;     // 768 FP32
constexpr std::size_t kNativeDumpMoeRoutedBytes = 12288;  // 3072 FP32
constexpr std::size_t kNativeDumpMoeXfBytes = 12288;      // 3072 FP32
constexpr std::size_t kNativeDumpMoeFfhBytes = 16384;     // 4096 FP32
constexpr std::size_t kNativeDumpMoeShBytes = 12288;      // 3072 FP32
constexpr int kNativeDumpQ8K = 32;
constexpr std::size_t kNativeDumpQ8BlockBytes = 36;       // ggml_half d, ggml_half s, int8 qs[32]
constexpr std::size_t kNativeDumpMoeLatQ8Bytes = 864;     // 768/32 * 36
constexpr std::size_t kNativeDumpMoeLatQBytes = 3072;     // 768 FP32 decoded from q8_1
constexpr std::size_t kNativeDumpMoeW1Bytes = 163840;     // 10 * 4096 FP32
constexpr std::size_t kNativeDumpMoeActBytes = 163840;    // 10 * 4096 FP32
constexpr std::size_t kNativeDumpMoeActQBytes = 163840;   // 10 * 4096 FP32 decoded from q8_1
constexpr std::size_t kNativeDumpMoeActQ8Bytes = 46080;   // 10 * 4096/32 * 36
constexpr std::size_t kNativeDumpMoeW2Bytes = 30720;      // 10 * 768 FP32

/// Directory from KESTREL_NATIVE_DUMP, or nullptr when unset or empty (dump stays off).
const char* native_dump_dir();
bool native_dump_enabled();

/// Write `nbytes` from `data` to `dir/name`. Rejects a missing dir, a null/empty name with a path
/// separator, a null buffer, a zero length, or `nbytes != expected` when `expected != 0`.
/// A short write unlinks the partial file. Returns false on any rejection or I/O failure.
bool native_dump_write(const char* dir, const char* name, const void* data, std::size_t nbytes,
                       std::size_t expected);

/// Filename suffix for a dumped KV row: "fp8" (E4M3), "i8" (int8), "bf16", or "f32". Null for an unsupported format.
const char* native_dump_kv_suffix(int kv_fmt);

/// Fill `sel[0..top_k)` with the dense causal keys attention reads when pos+1 <= top_k: 0..pos, then -1.
bool native_dump_dense_sel(std::int32_t* sel, int top_k, int pos);

/// IEEE-754 binary16 bits to FP32. Comparison-only; does not change production math.
float native_dump_fp16_to_fp32(std::uint16_t bits);

/// Decode `n` q8_1 values (`n` a multiple of 32) from packed 36-byte blocks into `out`.
/// `q8_bytes` must be `(n / 32) * 36`. Value = fp16(d) * qs[i]. Returns false on a short/null buffer.
bool native_dump_decode_q8_1(const void* q8, std::size_t q8_bytes, float* out, std::size_t n);

/// True when `dst[0..n_entries)` is a permutation of slots `0..n_used-1`. Serial dumps use this to skip
/// incomplete plans rather than writing zeros. `off_card()` is not consulted: it is the doorbell flag.
bool native_dump_plan_covers_slots(const std::int32_t* dst, int n_entries, int n_used);

/// Scatter plan/group-order rows `[n_entries][width]` into slot-major `[n_used][width]` with `dst[e]`.
/// `dst[e]` is `row * n_used + slot`; serial dumps use `row == 0`. Returns false if a destination is out of range
/// or two entries claim the same slot.
bool native_dump_scatter_slots(const float* entries, const std::int32_t* dst, int n_entries, int n_used, int width,
                               float* slots);

/// Reconstruct gateless w1 rows from unfused dump gate/up halves: `c < n_ff/2 ? gate : up`.
bool native_dump_gateless_w1(const float* gate, const float* up, int n_entries, int n_ff, float* w1);

/// Dump-only squared-ReLU: `relu(cap * tanh(x / cap))^2`.
void native_dump_relu2(const float* x, float* y, std::size_t n, float cap);

}  // namespace basalt::models::mistral5
