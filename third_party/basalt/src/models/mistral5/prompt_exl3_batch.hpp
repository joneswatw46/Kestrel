// Host-only policy for long, uniform EXL3 expert runs.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_tile.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/prefill_timing.hpp"

namespace basalt::models::mistral5 {

enum class Exl3Grouped { Auto, Off, On };

inline Exl3Grouped prompt_exl3_grouped(const char* value) {
    if (!value || !*value) return Exl3Grouped::Auto;
    return std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0 ? Exl3Grouped::On : Exl3Grouped::Off;
}

struct Exl3BatchPolicy {
    bool strided;
    bool tile;
    bool grouped;
    bool vector_activation;
    bool pipeline;
    bool mixed;
};

// The unset mode shares the pipeline self-check and FFN optimization.
// Its hot waves use "strided" semantics (vector activation for pitched
// waves, individual GEMMs for compact tails). Explicit "pipeline" keeps
// the full segmented schedule for A/B comparisons. "tile"
// selects the #168 hybrid. "fused"/"fused2" name older whole-chunk kernels.
inline Exl3BatchPolicy prompt_exl3_batch_policy(const char* mode, Exl3Grouped grouped) {
    const bool force_grouped = grouped == Exl3Grouped::On;
    const bool mixed = (!mode || !*mode) && !force_grouped;
    const bool pipeline = mixed || (mode && std::strcmp(mode, "pipeline") == 0);
    const bool tile = pipeline || (mode && std::strcmp(mode, "tile") == 0);
    const bool scalar = mode && std::strcmp(mode, "strided-scalar") == 0;
    return {tile || scalar || prompt_exl3_use_strided(mode, force_grouped), tile,
            force_grouped || (tile && !mixed && grouped == Exl3Grouped::Auto),
            mixed || prompt_exl3_strided(mode), pipeline, mixed};
}

// Decide on the original run, before either 320-row segmentation or
// 2048-row GEMM waves. A short final wave stays with its matrix batch.
inline constexpr int kExl3HotRows = 2048;

inline bool prompt_exl3_tile_supported(const Geometry& g, int gu, int dn) {
    return !g.exl3_v8 && kernels::cpu::exl3_k2(gu) == 6 && gu == dn && g.n_latent == 768 && g.n_ff_exp == 4096 &&
           g.n_expert > 0 && g.n_expert <= 65535;
}

// The product bank holds one full FP16 matrix at a time. The pair
// bank holds two disjoint hidden planes, FP32 then FP16. Sizes in
// half elements match PromptPath::alloc_all, including a short last chunk.
struct Exl3FfnPlan {
    size_t hidden_offset = 0;
    size_t weight_bytes = 0;
    explicit operator bool() const { return weight_bytes != 0; }
};
inline Exl3FfnPlan prompt_exl3_ffn(const Geometry& g, int capacity, int rows, int64_t input,
                                    int64_t hidden, int64_t output) {
    if (g.exl3_v8 || rows <= 0 || rows > capacity || input != g.n_embd || output != input ||
        hidden <= 0 || hidden > std::max(g.n_ff, g.n_ff_exp) || input <= 0 ||
        input % 128 || hidden % 128 || g.n_used <= 0 || g.n_ff_exp <= 0) return {};
    const size_t plane = (size_t) rows * hidden;
    const size_t bank = (size_t) capacity * g.n_used * g.n_ff_exp;
    const size_t bytes = (size_t) kExl3PromptDq * kExl3PromptGemmTile *
                         std::max(g.n_latent, g.n_ff_exp) * sizeof(float);
    if (plane > bank / 3 || (size_t) hidden * input > bytes / sizeof(uint16_t)) return {};
    return {2 * plane, bytes};
}

struct Exl3TilePlan {
    int small = 0, large = 0, rows = 0;
    struct Group {
        kernels::exl3_tile::Schedule schedule;
        int pairs = 0;
    };
    Group groups[kExpertBins];  // only group zero when stage timing is disabled
};

// Keep descending length order for remaining cuBLAS waves. Only the
// pipelined path needs the compact list for each 64-row capacity.
inline Exl3TilePlan prompt_exl3_tiles(const int32_t* bounds, std::vector<int>& gemm,
                                     bool pipeline = false, bool measure = false, bool mixed = false) {
    namespace tile = basalt::kernels::exl3_tile;
    static_assert(tile::capacity(kExl3PromptFusedRows) == 0 && tile::capacity(kExl3PromptFusedRows + 1));
    Exl3TilePlan plan;
    auto take = [&](int e) {
        const int n = bounds[e + 1] - bounds[e];
        const int cap = tile::capacity(n);
        if (pipeline && mixed && n >= kExl3HotRows) return false;
        if (!cap && !(pipeline && n > tile::kMax)) return false;
        if (cap == tile::kShort) ++plan.small;
        else ++plan.large;
        auto& group = plan.groups[measure ? expert_bin(n) : 0];
        group.pairs += n;
        if (pipeline) group.schedule.add(e, bounds[e], n);
        plan.rows += n;
        return true;
    };
    gemm.erase(std::remove_if(gemm.begin(), gemm.end(), take), gemm.end());
    return plan;
}

}  // namespace basalt::models::mistral5
