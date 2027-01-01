// Host-only policy for long, uniform EXL3 expert runs.
#pragma once

#include "models/mistral5/pack.hpp"

namespace basalt::models::mistral5 {

enum class Exl3Grouped { Auto, Off, On };

inline Exl3Grouped prompt_exl3_grouped(const char* value) {
    if (!value || !*value) return Exl3Grouped::Auto;
    return std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0 ? Exl3Grouped::On : Exl3Grouped::Off;
}

struct Exl3BatchPolicy {
    bool strided;
    bool reuse;
    bool grouped;
};

inline Exl3BatchPolicy prompt_exl3_batch_policy(const char* mode, Exl3Grouped grouped) {
    // Explicit strided reproduces the fixed eight-slot, vector-activation path.
    // A standalone grouped opt-in still selects the original compact layout.
    const bool force_grouped = grouped == Exl3Grouped::On;
    const bool reuse = (!mode || !*mode) && !force_grouped;
    return {prompt_exl3_use_strided(mode, force_grouped), reuse,
            force_grouped || (reuse && grouped == Exl3Grouped::Auto)};
}

struct Exl3Batch {
    int count;
    bool overwrite_up;
};

// The reuse path consumes runs in descending length order. All up weights
// must survive a second tile, so keep both banks for a multi-tile batch.
inline Exl3Batch prompt_exl3_batch(const Geometry& g, const int32_t* bounds, const int* experts,
                                    int remaining, bool reuse) {
    const int limit = std::min(remaining, kExl3PromptDq);
    if (!reuse) return {limit, false};
    int longest = 0;
    for (int j = 0; j < limit; ++j) {
        const int e = experts[j];
        longest = std::max(longest, bounds[e + 1] - bounds[e]);
    }
    if (longest > kExl3PromptGemmTile) return {limit, false};

    // Target 64 MiB of frequently reused scratch. One FP16 weight bank,
    // one FP16 activation and one FP32 product, including any pitch padding.
    // A pair is the smallest useful strided group even if it exceeds budget.
    constexpr uint64_t budget = 64ull << 20;
    const uint64_t bytes = 2ull * g.n_latent * g.n_ff_exp + 6ull * longest * std::max(g.n_latent, g.n_ff_exp);
    int count = std::min(limit, std::max(2, int(budget / std::max<uint64_t>(1, bytes))));
    if (count > 2 && remaining == count + 1) --count;  // leave a pair
    return {count, true};
}

}  // namespace basalt::models::mistral5
