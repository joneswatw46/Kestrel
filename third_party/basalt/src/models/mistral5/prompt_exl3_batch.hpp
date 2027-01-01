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
    bool pipeline;
};

bool prompt_exl3_pipeline_qualified();

// Empty mode automatically follows the qualification result. "tile" is
// the #168 hybrid, independent of qualification. "fused"/"fused2" already
// name the older whole-chunk kernels.
inline Exl3BatchPolicy prompt_exl3_batch_policy(const char* mode, Exl3Grouped grouped, bool qualified = false) {
    const bool force_grouped = grouped == Exl3Grouped::On;
    const bool automatic = (!mode || !*mode) && !force_grouped;
    const bool pipeline = (automatic && qualified) || (mode && std::strcmp(mode, "pipeline") == 0);
    const bool tile = automatic || pipeline || (mode && std::strcmp(mode, "tile") == 0);
    const bool scalar = mode && std::strcmp(mode, "strided-scalar") == 0;
    return {tile || scalar || prompt_exl3_use_strided(mode, force_grouped), tile,
            force_grouped || (tile && grouped == Exl3Grouped::Auto), prompt_exl3_strided(mode), pipeline};
}

// Keep a full-width FP32 up wave within 80 MiB for long runs. The
// original eight slots remain available for the common 321..640 case.
inline int prompt_exl3_slots(bool pipeline, int longest) {
    return pipeline ? std::min(kExl3PromptDq, 5120 / std::clamp(longest, 1, kExl3PromptGemmTile)) : kExl3PromptDq;
}

inline bool prompt_exl3_tile_supported(const Geometry& g, int gu, int dn) {
    return !g.exl3_v8 && kernels::cpu::exl3_k2(gu) == 6 && gu == dn && g.n_latent == 768 && g.n_ff_exp == 4096 &&
           g.n_expert > 0 && g.n_expert <= 65535;
}

struct Exl3TilePlan {
    int small = 0, large = 0, rows = 0;
};

// Keep descending length order for remaining cuBLAS waves. Only the
// pipelined path needs the compact list for each 64-row capacity.
inline Exl3TilePlan prompt_exl3_tiles(const int32_t* bounds, std::vector<int>& gemm,
                                     kernels::exl3_tile::Schedule* schedule = nullptr) {
    namespace tile = basalt::kernels::exl3_tile;
    static_assert(tile::capacity(kExl3PromptFusedRows) == 0 && tile::capacity(kExl3PromptFusedRows + 1));
    Exl3TilePlan plan;
    auto take = [&](int e) {
        const int n = bounds[e + 1] - bounds[e];
        const int cap = tile::capacity(n);
        if (!cap) return false;
        if (cap == tile::kShort) ++plan.small;
        else ++plan.large;
        if (schedule) schedule->add(e, n);
        plan.rows += n;
        return true;
    };
    gemm.erase(std::remove_if(gemm.begin(), gemm.end(), take), gemm.end());
    return plan;
}

}  // namespace basalt::models::mistral5
