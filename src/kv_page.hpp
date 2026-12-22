#pragma once
#include <array>
#include <cstddef>
#include <stdexcept>

namespace kestrel {
inline constexpr std::size_t kLayers = 8;
inline constexpr std::size_t kPageTokens = 16;
inline constexpr std::size_t kMaxTokens = 262144;
inline constexpr std::size_t kPageBytes = 83456;
inline constexpr std::size_t kAlign = 256;
inline constexpr std::array<std::size_t, 6> kVecBytes{256, 256, 128, 4, 4, 4};
inline constexpr std::array<std::size_t, 6> kPartOffsets{0, 32768, 65536, 81920, 82432, 82944};

struct Placement {
    std::size_t page;
    std::array<std::size_t, 6> offsets;
};

inline std::size_t pageCount(std::size_t len) {
    if (len > kMaxTokens) throw std::out_of_range("logical length");
    return (len + kPageTokens - 1) / kPageTokens;
}

inline std::size_t totalPageBytes(std::size_t len) {
    return pageCount(len) * kPageBytes;
}

inline std::size_t pageTableBytes(std::size_t len) {
    const std::size_t n = pageCount(len);
    return ((n * 4 + kAlign - 1) / kAlign) * kAlign;
}

inline Placement locate(std::size_t layer, std::size_t token, std::size_t len) {
    if (layer >= kLayers || token >= kMaxTokens || len > kMaxTokens)
        throw std::out_of_range("layer/token/length");
    if (token >= len) throw std::out_of_range("token outside logical length");
    const std::size_t local = token % kPageTokens;
    const std::size_t slot = layer * kPageTokens + local;
    Placement p{token / kPageTokens, {}};
    for (std::size_t i = 0; i < p.offsets.size(); ++i)
        p.offsets[i] = kPartOffsets[i] + slot * kVecBytes[i];
    return p;
}
}
