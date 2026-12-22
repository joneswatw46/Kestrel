#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace bench {
inline bool valid_fp8_scales(std::span<const std::uint8_t> raw) {
    if (raw.empty() || raw.size() % sizeof(float) != 0) return false;
    for (std::size_t i = 0; i < raw.size(); i += sizeof(float)) {
        float s;
        std::memcpy(&s, raw.data() + i, sizeof(s));
        int e;
        if (!std::isfinite(s) || std::frexp(s, &e) != .5f) return false;
    }
    return true;
}
} // namespace bench
