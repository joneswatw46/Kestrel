#pragma once
#include "dsa_select.hpp"
#include "kv_page_codec.hpp"

namespace cutoff {

// Mirror indexer12.py on paged keys. Logical rows 2047 and 2048
// straddle a page boundary and differ only in their second component.
inline void encode(std::span<std::uint8_t> pages, std::span<const std::uint32_t> table,
                   std::size_t layer) {
    using namespace kestrel;
    const auto capacity = table.size() * kPageTokens;
    for (std::size_t t = 0; t <= kDsaTopK; ++t) {
        const auto p = table[t / kPageTokens];
        const auto physical = p * kPageTokens + t % kPageTokens;
        auto page = pages.subspan(p * kPageBytes, kPageBytes);
        KvRow row;
        row.dsa[0] = t < kDsaTopK - 1 ? 2.f : 1.f;
        row.dsa[1] = t == kDsaTopK ? 1.f : 0.f;
        store_row(page, p, layer, physical, capacity, row);
        if (load_row(page, p, layer, physical, capacity).dsa != row.dsa)
            throw std::runtime_error("cutoff key changed during FP8 round trip");
    }
}

inline std::vector<float> expected(float weight) {
    const auto unit = 1.0 / std::sqrt(512.0);
    std::vector<float> scores(kestrel::kDsaTopK + 1, float(2 * unit));
    scores[kestrel::kDsaTopK - 1] = float(unit);
    scores.back() = float((1.0 + weight) * unit);
    return scores;
}

} // namespace cutoff
