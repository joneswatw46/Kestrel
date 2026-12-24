#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace bench {
inline bool valid_f32_values(std::span<const std::uint8_t> raw, auto accept) {
    if (raw.empty() || raw.size() % sizeof(float) != 0) return false;
    for (std::size_t i = 0; i < raw.size(); i += sizeof(float)) {
        float s;
        std::memcpy(&s, raw.data() + i, sizeof(s));
        if (!std::isfinite(s) || !accept(s)) return false;
    }
    return true;
}

inline bool valid_fp8_scales(std::span<const std::uint8_t> raw) {
    return valid_f32_values(raw, [](float s) {
        int e;
        return std::frexp(s, &e) == .5f;
    });
}
} // namespace bench
