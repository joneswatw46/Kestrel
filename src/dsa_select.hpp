#pragma once

#include "kv_page.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace kestrel {

// Nano 8b1fcd46 indexer width, independent of the addressable KV length.
inline constexpr std::size_t kDsaTopK = 2048;

// One aggregate score per absolute position. The current token is visible,
// but future scores in the same prefill chunk must not affect this query.
// Return ranked positions, highest score first and earliest position on ties.
inline std::vector<std::uint32_t> select_dsa_positions(
    std::span<const float> scores, std::size_t query, std::size_t top_k = kDsaTopK) {
    if (scores.size() > kMaxTokens || query >= scores.size())
        throw std::out_of_range("invalid Nano DSA history or query");
    if (!top_k || top_k > kDsaTopK)
        throw std::invalid_argument("invalid Nano DSA selection width");
    const auto visible = scores.first(query + 1);
    for (float score : visible)
        if (!std::isfinite(score)) throw std::invalid_argument("nonfinite DSA score");

    const auto better = [visible](std::uint32_t a, std::uint32_t b) {
        return visible[a] == visible[b] ? a < b : visible[a] > visible[b];
    };
    // Keep the worst retained entry at the root. Even at 256K, only top_k
    // positions need storage and every visible score competes for admission.
    std::vector<std::uint32_t> result(std::min(top_k, visible.size()));
    std::iota(result.begin(), result.end(), 0u);
    std::make_heap(result.begin(), result.end(), better);
    for (std::size_t i = result.size(); i < visible.size(); ++i) {
        const auto candidate = static_cast<std::uint32_t>(i);
        if (!better(candidate, result.front())) continue;
        std::pop_heap(result.begin(), result.end(), better);
        result.back() = candidate;
        std::push_heap(result.begin(), result.end(), better);
    }
    std::sort_heap(result.begin(), result.end(), better);
    return result;
}

} // namespace kestrel
