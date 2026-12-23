#pragma once
#include "indexer_key.hpp"

namespace bench {
// Captured from the live final selection. Independently recompute all FP64
// scores on the CPU from the actual page payload, outside both timed regions.
struct CurveRank {
    IndexQuery query{};
    IndexHeads heads{};
    std::vector<std::uint32_t> ranked;

    void verify(std::span<const std::uint8_t> pages, size_t layer, size_t count) const {
        if (count <= kestrel::kDsaTopK || pages.size() != kestrel::totalPageBytes(count) ||
            ranked.size() != kestrel::kDsaTopK)
            throw std::runtime_error("incomplete curve selection");
        std::vector<double> scores(count);
        for (size_t t=0; t<count; ++t) {
            const auto loc = kestrel::locate(layer,t,count);
            const auto* page = pages.data() + loc.page*kestrel::kPageBytes;
            float scale;
            std::memcpy(&scale,page + loc.offsets[5],sizeof(scale));
            if (!(scale > 0) || !std::isfinite(scale)) throw std::runtime_error("bad index scale");
            double dots[4]{};
            for (int c=0; c<128; ++c) {
                const float key = kestrel::fp8_kv_detail::decode(page[loc.offsets[2]+c])*scale;
                if (!std::isfinite(key)) throw std::runtime_error("bad index key");
                for (int h=0; h<4; ++h) dots[h] += double(query[128*h+c])*key;
            }
            double sum=0;
            for (int h=0; h<4; ++h) if (dots[h]>0) {
                const volatile double term = dots[h]*heads[h];
                sum += term;
            }
            scores[t] = sum/std::sqrt(512.);
            if (!std::isfinite(scores[t])) throw std::runtime_error("bad index score");
        }
        std::vector<std::uint32_t> order(count);
        std::iota(order.begin(),order.end(),0u);
        std::partial_sort(order.begin(),order.begin()+ranked.size(),order.end(),[&](auto a,auto b) {
            return scores[a]==scores[b] ? a<b : scores[a]>scores[b];
        });
        if (!std::equal(ranked.begin(),ranked.end(),order.begin()))
            throw std::runtime_error("curve final DSA rank mismatch layer="+std::to_string(layer));
    }
};
} // namespace bench
