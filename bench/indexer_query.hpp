#pragma once

#include "fp8_kv.hpp"

namespace bench {
// One power-of-two scale per head, independent of the direct page scale.
// The four signed mixing weights at the tail are never quantized.
using IndexQuery = std::array<float, 516>;

inline void round_index_query(IndexQuery& q) {
    for (float v : q)
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite index query");
    // Even a finite input can overflow during dequantization. Preserve
    // the original projection for diagnostics and retry until all heads pass.
    auto rounded = q;
    for (std::size_t offset = 0; offset < 512; offset += 128) {
        auto head = std::span(rounded).subspan(offset, 128);
        float peak = 0;
        for (float v : head) peak = std::max(peak, std::abs(v));
        const float ratio = peak / 448.f;
        int exponent;
        const float fraction = std::frexp(ratio, &exponent);
        const float scale = ratio == 0 ? 0 :
            std::max(0x1p-126f, std::ldexp(1.f, exponent - (fraction == .5f)));
        for (auto& v : head) {
            using namespace kestrel::fp8_kv_detail;
            v = scale == 0 ? std::copysign(0.f, v) : decode(encode(v / scale)) * scale;
            if (!std::isfinite(v)) throw std::runtime_error("FP8 query overflow");
        }
    }
    q = rounded;
}
} // namespace bench
