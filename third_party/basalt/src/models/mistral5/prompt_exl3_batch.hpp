// Host-only policy for long, uniform EXL3 expert runs.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_tile.hpp"
#include "models/mistral5/pack.hpp"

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
};

inline Exl3BatchPolicy prompt_exl3_batch_policy(const char* mode, Exl3Grouped grouped) {
    // Explicit strided reproduces the fixed eight-slot, vector-activation path.
    // A standalone grouped opt-in still selects the original compact layout.
    const bool force_grouped = grouped == Exl3Grouped::On;
    const bool tile = (!mode || !*mode) && !force_grouped;
    // Isolate the old scalar activation on identical waves, without
    // attributing fused epilogue work to a zero standalone interval.
    const bool scalar = mode && std::strcmp(mode, "strided-scalar") == 0;
    return {scalar || prompt_exl3_use_strided(mode, force_grouped), tile,
            force_grouped || (tile && grouped == Exl3Grouped::Auto), prompt_exl3_strided(mode)};
}

inline bool prompt_exl3_tile_supported(const Geometry& g, int gu, int dn) {
    return !g.exl3_v8 && kernels::cpu::exl3_k2(gu) == 6 && gu == dn && g.n_latent == 768 && g.n_ff_exp == 4096 &&
           g.n_expert > 0 && g.n_expert <= 65535;
}

struct Exl3TilePlan {
    int small = 0, large = 0, rows = 0;
};

// The kernels select the same runs from device bounds. Preserve descending
// length order and the fixed eight-slot batches for all remaining experts.
inline Exl3TilePlan prompt_exl3_tiles(const int32_t* bounds, std::vector<int>& gemm) {
    namespace tile = basalt::kernels::exl3_tile;
    static_assert(tile::capacity(kExl3PromptFusedRows) == 0 && tile::capacity(kExl3PromptFusedRows + 1));
    Exl3TilePlan plan;
    auto take = [&](int e) {
        const int n = bounds[e + 1] - bounds[e];
        const int cap = tile::capacity(n);
        if (!cap) return false;
        if (cap == tile::kShort) ++plan.small;
        else ++plan.large;
        plan.rows += n;
        return true;
    };
    gemm.erase(std::remove_if(gemm.begin(), gemm.end(), take), gemm.end());
    return plan;
}

}  // namespace basalt::models::mistral5
