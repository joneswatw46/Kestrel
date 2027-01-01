#pragma once

#include "models/mistral5/work_scratch.hpp"

namespace exl3_case {
namespace nano = basalt::models::mistral5;

inline nano::Geometry geometry(bool mixed) {
    nano::Geometry g;
    g.n_embd = 3072;
    g.n_ff = 12288;
    g.n_expert = 512;
    g.n_used = 10;
    g.n_latent = 768;
    g.n_ff_exp = 4096;
    g.ex_gu_type = g.ex_d_type = 166;
    g.exl3_v8 = mixed;
    return g;
}

// ExpertBufs::hidden_bytes at this shape: the routed hidden planes dominate,
// with one scale per 32 codes and no padding for these widths.
inline size_t planes(const nano::Geometry& g, int rows) {
    return (size_t) rows * g.n_used * g.n_ff_exp / 32 * 33;
}

inline std::vector<int32_t> choices(const nano::Geometry& g, int rows) {
    std::vector<int32_t> ids((size_t) rows * g.n_used);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i % g.n_expert);
    return ids;
}
}  // namespace exl3_case
