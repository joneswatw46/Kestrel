// src/models/mistral5/pack.hpp - the Mistral 5 .basalt pack as the loader sees it: geometry from the meta's gguf_kv, the
// tensor table and the experts layout (tools/convert/checkpoint_mistral5.py writes it).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct NativeTensor {
    std::string shard;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    std::string format;
    std::string layout_path;
};

struct NativeRecipe {
    enum class Kind { Copy, Cat, Restore, Bf16ToF32, ConvF32, PadCat, Exl3Bf16 } kind = Kind::Copy;
    std::vector<std::string> srcs;
    std::vector<int64_t> rows;
    int64_t cols = 0;
    int64_t pad_to = 0;
    int type = 0;
};

struct NativeIndex {
    std::string root;
    std::map<std::string, NativeTensor> src;
    std::map<std::string, NativeRecipe> recipes;
    std::string mapping;
    std::string nibble_pairing;
    bool remap_nibbles = false;
    int group_values = 32;
    std::vector<std::string> load_order;
    std::vector<std::string> source_order;
    std::vector<std::string> expert_roles;
    std::vector<std::vector<std::string>> concat_sources;
    std::string kernel;
    std::string experts_kernel;
    std::string projections_kernel;
    std::string gdp_kernel;
    std::string output_kernel;
    std::string restore_kernel;
    std::string content_id;
};

/// The numbers of the tensor types a pack stores.
constexpr int kTypeF32 = 0, kTypeBF16 = 30, kTypeMxfp4 = 39, kTypeMxfp8 = 46;
/// Bytes of an MXFP8 matrix [rows][K] (K a multiple of 128): per 128 values 4 UE8M0 scales, then 128 E4M3 codes.
inline uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

/// A sublayer's mixer, by the pattern's letter: M a DeltaProduct, * a sparse attention, - a dense MLP.
enum class Kind : int { Gdp, Sdsa, Mlp };

/// One block of the forward: a mixer (with its shortcut MoE when the pattern follows it with E) or a dense MLP. `layer` is
/// the sublayer index the pack names its tensors by (blk.<layer>.*).
struct Block {
    int layer = 0;
    int mixer = 0;  ///< the number of its mixer, or of the one before an MLP
    Kind kind = Kind::Gdp;
    int moe = -1;   ///< the MoE layer's index among the experts' layers (-1: none)
};

struct Geometry {
    std::string pattern;
    std::vector<Block> blocks;
    int n_embd = 0, n_ff = 0, n_vocab = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-5f;
    // SDSA
    int n_head = 16, head_dim = 256, idx_heads = 4, idx_dim = 128, top_k = 2048;
    float idx_eps = 1e-6f;
    // GDP
    GdpShape gdp;
    // the wide residual
    float max_forget = 0.1f;
    // MoE
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_latent = 0, n_moe = 0;
    float routed_scale = 1.f, clamp = 16.f;
    // the experts' quantization (the pack's layout table: uniform across v6 layers, or max/mixed-rate in v8)
    int ex_gu_type = 39, ex_d_type = 39;
    uint64_t ex_blob_bytes = 0;
    bool exl3_v8 = false;      ///< true when any layer uses v8 mixed-rate per-expert EXL3 blobs
    bool exl3_dense = false;   ///< true when any dense matrix tensor uses native EXL3_K2..K14
    // MTP
    int mtp_layers = 0, mtp_depth = 0;
    // vision
    bool vision = false;
    int v_layers = 0, v_width = 0, v_ff = 0, v_heads = 0, v_patch = 0, v_image = 0, v_merge = 0;
    float v_theta = 10000.f;
    int img_token = 10, img_break = 12, img_end = 13;
    int adapter_rank = 0;   ///< the highest rank an adapter has at a place; 0: the start has none

    int sdsa_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == Kind::Sdsa;
        return n;
    }
    int gdp_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == Kind::Gdp;
        return n;
    }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int gu_type = 0, d_type = 0;
    uint64_t offset = 0, blob_bytes = 0;   ///< offset inside the experts section (widest expert in v8)
    /// v8 mixed-rate layers. Offsets are relative to `offset` and blobs are packed without gaps.
    std::vector<int> expert_gu_type, expert_up_type, expert_d_type;
    std::vector<uint64_t> expert_off, expert_bytes;

    bool has_per_expert() const { return !expert_bytes.empty(); }
    int gu_type_of(int e) const { return has_per_expert() ? expert_gu_type[(size_t) e] : gu_type; }
    int d_type_of(int e) const { return has_per_expert() ? expert_d_type[(size_t) e] : d_type; }
    uint64_t offset_of(int e) const { return has_per_expert() ? expert_off[(size_t) e] : (uint64_t) e * blob_bytes; }
    uint64_t blob_size(int e) const { return has_per_expert() ? expert_bytes[(size_t) e] : blob_bytes; }
    uint64_t total_bytes(int n_expert) const {
        if (!has_per_expert()) return (uint64_t) n_expert * blob_bytes;
        uint64_t s = 0;
        for (uint64_t b : expert_bytes) s += b;
        return s;
    }
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;      ///< per MoE layer, the MTP block's last when it has one
    core::FileRange experts_range;
    bool native_mode = false;
    NativeIndex native;

    bool native_bf16_kernel() const {
        return native_mode && native.projections_kernel == "basalt.mistral5.bf16" &&
               native.gdp_kernel == "basalt.mistral5.bf16" &&
               native.output_kernel == "basalt.mistral5.bf16" &&
               native.experts_kernel == "basalt.mistral5.mxfp4";
    }

    bool native_exl3_kernel() const {
        return native_mode && (native.kernel == "kestrel-basalt/mistral5/exl3-mixed" ||
                               native.kernel == "kestrel-basalt/mistral5/exl3") &&
               native.experts_kernel == "basalt.mistral5.exl3" &&
               native.projections_kernel == "basalt.mistral5.exl3";
    }

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// Prompt EXL3 products use the mixed-rate v8 path only when the pack is mixed.
/// Native EXL3 always records per-expert blob tables, including uniform 3.12 bpw,
/// so `has_per_expert()` is not the prompt-path selector. `begin()` fills
/// `staged_blobs_` only when `geo.exl3_v8` is set.
inline bool prompt_exl3_v8(const Pack& p) { return p.geo.exl3_v8; }

/// Short uniform-EXL3 prompt chunks stay on the fused trellis kernel. The fused
/// rows kernel re-decodes each expert every 8 tokens, which is the right trade
/// when a chunk has only a few hundred rows. Longer chunks use on-chip
/// reconstruction for eligible whole runs and strided batches otherwise.
/// KESTREL_EXL3_PREFILL=strided or gemm selects the legacy GEMM layouts.
inline constexpr int kExl3PromptShortRows = 256;
inline constexpr int kExl3PromptFusedRows = 24;
inline constexpr int kExl3PromptGemmTile = 2048;
inline constexpr int kExl3PrefillTileRows = 64;
inline constexpr int kExl3PrefillTileRowsMin = 32;
inline bool prompt_exl3_short_chunk(int rows) { return rows <= kExl3PromptShortRows; }
inline bool prompt_exl3_expert_gemm(int expert_rows) { return expert_rows > kExl3PromptFusedRows; }
inline bool prompt_exl3_long_chunk(int rows) { return rows > kExl3PromptShortRows; }
/// Select the older fused kernels for the entire chunk by explicit request.
/// `fused` is the shared-memory reconstruct kernel. `fused2` is the register-decode kernel.
inline bool prompt_exl3_use_fused_prefill() {
    const char* env = std::getenv("KESTREL_EXL3_PREFILL");
    return env && (std::strcmp(env, "fused") == 0 || std::strcmp(env, "fused2") == 0);
}

/// Explicit mode token, independent of the default and the legacy grouped switch.
inline bool prompt_exl3_strided(const char* mode) { return mode && std::strcmp(mode, "strided") == 0; }

inline bool prompt_exl3_use_strided(const char* mode, bool grouped) {
    if (!mode || !*mode) return !grouped;
    return prompt_exl3_strided(mode);
}

/// Sort before dequantization so similarly sized runs occupy consecutive matrix
/// slots and experts with a second tile always form a prefix of the batch.
inline void prompt_exl3_order_by_rows(const int32_t* bounds, std::vector<int>& experts) {
    std::stable_sort(experts.begin(), experts.end(), [bounds](int a, int b) {
        return bounds[a + 1] - bounds[a] > bounds[b + 1] - bounds[b];
    });
}

struct PromptExl3WavePlan {
    Exl3PromptWave wave{};
    int offset[kExl3PromptDq]{};
    int live = 0, packed = 0, pitch = 0;
};

/// Given validated bounds and up to kExl3PromptDq matrix slots, take the
/// next tile of each run. A zero pitch keeps the original compact layout.
inline PromptExl3WavePlan prompt_exl3_gemm_wave(const int32_t* bounds, const int* experts, int count, int skip,
                                               bool strided, int tile = kExl3PromptGemmTile) {
    PromptExl3WavePlan p;
    int longest = 0;
    for (int j = 0; j < count; ++j) {
        const int e = experts[j];
        const int left = bounds[e + 1] - bounds[e] - skip;
        if (left <= 0) continue;
        const int nr = std::min(tile, left);
        p.wave.start[j] = bounds[e] + skip;
        p.wave.rows[j] = nr;
        p.offset[j] = p.packed;
        p.packed += nr;
        longest = std::max(longest, nr);
        if (p.live != j) strided = false;  // a hole in the matrix slots
        ++p.live;
    }
    // Limit extra GEMM and activation rows to 1/16 of useful work.
    if (strided && p.live >= 2 && longest * p.live - p.packed <= p.packed / 16) {
        p.pitch = longest;
        p.packed = longest * p.live;
        for (int j = 0; j < p.live; ++j) p.offset[j] = longest * j;
    }
    return p;
}

/// Check both sides of the mapping before any gather or scatter. Use
/// subtraction for the upper bounds so an invalid start cannot wrap.
inline bool prompt_exl3_wave_fits(const PromptExl3WavePlan& p, int count, int pairs, int capacity,
                                  int tile = kExl3PromptGemmTile) {
    if (count < 1 || count > kExl3PromptDq || pairs < 1 || p.packed < 1 || p.packed > capacity) return false;
    for (int j = 0; j < count; ++j) {
        const int n = p.wave.rows[j], start = p.wave.start[j];
        if (!n) continue;
        if (n < 0 || n > tile || start < 0 || start > pairs - n ||
            p.offset[j] < 0 || p.offset[j] > p.packed - n)
            return false;
    }
    return true;
}

/// Host tile plan for the fused long-chunk kernel: expert-major runs of at most
/// 64 sorted pairs, with a 32-row tile when that is the whole remainder.
struct Exl3PrefillTileHost {
    int expert = 0;
    int start = 0;
    int count = 0;
};
inline int prompt_exl3_prefill_tile_rows(int left) {
    if (left <= 0) return 0;
    if (left >= kExl3PrefillTileRows) return kExl3PrefillTileRows;
    if (left >= kExl3PrefillTileRowsMin) return kExl3PrefillTileRowsMin;
    return left;
}
inline int prompt_exl3_prefill_plan(const int32_t* bounds, int n_expert, Exl3PrefillTileHost* tiles, int max_tiles) {
    if (!bounds || n_expert <= 0 || max_tiles < 0) return -1;
    int n = 0;
    for (int e = 0; e < n_expert; ++e) {
        int at = bounds[e];
        const int end = bounds[e + 1];
        if (end < at) return -1;
        while (at < end) {
            const int count = prompt_exl3_prefill_tile_rows(end - at);
            if (tiles) {
                if (n >= max_tiles) return -1;
                tiles[n] = {e, at, count};
            }
            ++n;
            at += count;
        }
    }
    return n;
}
inline int64_t prompt_exl3_prefill_max_tiles(int rows, int n_used, int n_expert) {
    const int64_t pairs = (int64_t) std::max(rows, 0) * std::max(n_used, 0);
    return pairs / kExl3PrefillTileRowsMin + std::max(n_expert, 0);
}

/// Split a sorted expert plan into the fused remainder and the GEMM experts.
inline void prompt_exl3_split(const int32_t* bounds, int n_expert, std::vector<int>& fused, std::vector<int>& gemm) {
    fused.clear();
    gemm.clear();
    for (int e = 0; e < n_expert; ++e) {
        const int n = bounds[e + 1] - bounds[e];
        if (n <= 0) continue;
        (prompt_exl3_expert_gemm(n) ? gemm : fused).push_back(e);
    }
}

/// Host copy of the VRAM-tier expert table. The long uniform prompt path reads
/// blob addresses on the host before dequant; `up_ptrs_` is the device copy and
/// must not be indexed from the CPU.
inline const void* prompt_exl3_host_blob(const std::vector<const void*>& host, int layer, int expert, int n_expert) {
    if (layer < 0 || expert < 0 || n_expert <= 0 || expert >= n_expert) return nullptr;
    const size_t at = (size_t) layer * (size_t) n_expert + (size_t) expert;
    return at < host.size() ? host[at] : nullptr;
}

inline constexpr int kExl3PromptMinChunk = 512;
inline constexpr int kExl3PromptMaxChunk = 16384;

/// Prompt buffers round a read up to the next 512-row step, capped at 16K.
inline int prompt_exl3_buf_rows(int rows) {
    const int want = (std::max(rows, 1) + kExl3PromptMinChunk - 1) / kExl3PromptMinChunk * kExl3PromptMinChunk;
    return std::min(want, kExl3PromptMaxChunk);
}

/// Scratch entries for the fused uniform-EXL3 kernel: the short-path slice, or
/// the compact fused remainder of a long chunk, whichever is larger.
inline int64_t prompt_exl3_scratch_entries(int buf_rows, int n_used, int n_expert) {
    const int used = std::max(n_used, 1);
    const int slice = std::max(1, kExl3PromptMaxChunk / used);
    const int64_t short_entries = (int64_t) std::min(std::max(buf_rows, 1), slice) * used;
    const int64_t fused_cap =
        std::min<int64_t>((int64_t) std::max(buf_rows, 1) * used, (int64_t) kExl3PromptFusedRows * std::max(n_expert, 0));
    return std::max(short_entries, fused_cap);
}

struct PromptExl3UniformBufs {
    int buf_rows = 0;
    int64_t host_pairs = 0;
    int64_t fuse_pairs = 0;
    int64_t scratch_entries = 0;
    int gemm_tile = 0;
    int gemm_wide = 0;
    int gemm_batch = 0;
};

inline PromptExl3UniformBufs prompt_exl3_uniform_bufs(const Geometry& g, int rows) {
    PromptExl3UniformBufs b;
    b.buf_rows = prompt_exl3_buf_rows(rows);
    b.host_pairs = (int64_t) b.buf_rows * std::max(g.n_used, 0);
    b.fuse_pairs = std::min(b.host_pairs, (int64_t) kExl3PromptFusedRows * std::max(g.n_expert, 0));
    b.scratch_entries = prompt_exl3_scratch_entries(b.buf_rows, g.n_used, g.n_expert);
    b.gemm_tile = kExl3PromptGemmTile;
    b.gemm_wide = std::max(g.n_latent, g.n_ff_exp);
    b.gemm_batch = kExl3PromptDq;
    return b;
}

/// Rows one grouped-GEMM wave can pack: every expert in the batch may fill a tile.
inline int prompt_exl3_wave_rows(int batch, int tile) {
    return std::max(batch, 0) * std::max(tile, 0);
}

/// Check a long uniform-EXL3 chunk against the buffers `begin()` opens for it.
inline bool prompt_exl3_uniform_fits(const Geometry& g, int rows, const int32_t* bounds, const char*& why) {
    why = nullptr;
    if (rows < 1 || !bounds || g.n_expert <= 0 || g.n_used <= 0) {
        why = "empty uniform EXL3 prompt plan";
        return false;
    }
    if (prompt_exl3_short_chunk(rows)) return true;
    const PromptExl3UniformBufs bufs = prompt_exl3_uniform_bufs(g, rows);
    if (rows > bufs.buf_rows) {
        why = "chunk rows exceed prompt buffers";
        return false;
    }
    const int64_t pairs = (int64_t) rows * g.n_used;
    if (pairs > bufs.host_pairs) {
        why = "sorted pairs exceed host tok/dst buffers";
        return false;
    }
    if (bounds[0] != 0 || bounds[g.n_expert] != (int32_t) pairs) {
        why = "expert bounds do not cover every pair";
        return false;
    }
    // Check monotonicity before computing any run lengths.
    for (int e = 0; e < g.n_expert; ++e) {
        if (bounds[e + 1] < bounds[e]) {
            why = "expert bounds are not monotonic";
            return false;
        }
    }
    std::vector<int> fused, gemm;
    prompt_exl3_split(bounds, g.n_expert, fused, gemm);
    int64_t fused_pairs = 0;
    int max_gemm = 0;
    for (int e : fused) fused_pairs += bounds[e + 1] - bounds[e];
    for (int e : gemm) max_gemm = std::max(max_gemm, bounds[e + 1] - bounds[e]);
    if (fused_pairs > bufs.fuse_pairs) {
        why = "fused pairs exceed compact plan buffers";
        return false;
    }
    if (fused_pairs > bufs.scratch_entries) {
        why = "fused pairs exceed expert scratch";
        return false;
    }
    if (max_gemm > 0 && (bufs.gemm_tile < 1 || bufs.gemm_wide < g.n_latent || bufs.gemm_wide < g.n_ff_exp)) {
        why = "GEMM tile does not cover the expert widths";
        return false;
    }
    return true;
}

/// The blocks of a layer pattern (M, *, - and E letters); false with `err` on a letter or order this engine does not run.
bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_moe, std::string& err);

/// Parses the experts.layout text (v6 uniform MXFP4/EXL3 or v8 mixed-rate per-expert EXL3) into `p.experts`.
bool parse_experts(const std::string& layout, Pack& p, std::string& err);

/// The expert-evaluation layout of the model's layers: the types the pack's layout table declares (carried in the
/// geometry), in the gateless squared-ReLU form every Mistral 5 expert takes. `bytes` is the blob's true stride, which
/// the EXL3 kernels need: their vector tail is the blob's final bytes, and a blob may carry alignment slack past the
/// trellises.
inline kernels::NativeExpertLayout expert_layout_for(const Geometry& g) {
    kernels::NativeExpertLayout L = kernels::native_expert_layout(g.ex_gu_type, g.ex_d_type, g.n_latent, g.n_ff_exp);
    kernels::native_expert_gateless(L, g.clamp);
    L.bytes = (size_t) g.ex_blob_bytes;
    return L;
}

/// Opens the pack and fills `p`. False with `err` when it is not a Mistral 5 pack, is malformed or has a layout this engine
/// does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

// Expert cache admission policy and per-layer slot weights (28 routed layers, then the MTP block) shared by one-card
// ExpertTier and tensor-mode TpExpertStore.
constexpr int kAdmitUses = 2;
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;
constexpr float kLayerSlotWeights[29] = {1.412f, 1.412f, 1.412f, 1.265f, 1.353f, 1.294f, 1.0f,   0.971f, 1.088f, 0.824f,
                                         0.882f, 0.824f, 0.912f, 0.853f, 1.0f,   0.735f, 0.971f, 0.794f, 1.059f, 1.0f,
                                         0.941f, 0.735f, 0.794f, 0.794f, 0.824f, 0.824f, 0.971f, 1.059f, 1.9f};

}  // namespace basalt::models::mistral5
