#pragma once

#include "kv_page.hpp"

#include <algorithm>
#include <array>
#include <bit>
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

// Restore causal accumulation order after checking the FP64 ranking.
// Validate the whole set before replacing any position. Physical page
// aliases are checked separately when mapping the logical positions.
inline void order_dsa_positions(std::span<std::uint32_t> ids, std::size_t visible) {
    if (!visible || visible > kMaxTokens || ids.size() != std::min(visible, kDsaTopK))
        throw std::invalid_argument("invalid DSA position count");
    // Ties can already be in position order. Check strict monotonicity
    // and the maximum before skipping the bitmap for either direction.
    const auto increasing = [](auto first, auto last) {
        return std::adjacent_find(first, last, [](auto a, auto b) { return a >= b; }) == last;
    };
    if (ids.back() < visible && increasing(ids.begin(), ids.end())) return;
    if (ids.front() < visible && increasing(ids.rbegin(), ids.rend())) {
        std::reverse(ids.begin(), ids.end());
        return;
    }
    std::array<std::uint64_t, (kMaxTokens + 63) / 64> seen;
    const auto words = (visible + 63) / 64;
    std::fill_n(seen.begin(), words, 0);
    for (const auto id : ids) {
        if (id >= visible) throw std::out_of_range("future DSA position");
        auto& word = seen[id / 64];
        const auto mask = std::uint64_t{1} << (id % 64);
        if (word & mask) throw std::invalid_argument("duplicate DSA position");
        word |= mask;
    }
    std::size_t next = 0;
    for (std::size_t i = 0; i < words; ++i) {
        for (auto bits = seen[i]; bits; bits &= bits - 1)
            ids[next++] = static_cast<std::uint32_t>(64 * i + std::countr_zero(bits));
    }
}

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
