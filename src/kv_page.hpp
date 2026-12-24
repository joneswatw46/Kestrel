#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace kestrel {
inline constexpr std::size_t kLayers = 8;
inline constexpr std::size_t kPageTokens = 16;
// Current Nano dispatch ceiling, also used by CUDA static storage.
// Host projections must not change this to simulate a different model.
inline constexpr std::size_t kMaxTokens = 262144;
inline constexpr std::size_t kPageBytes = 83456;
inline constexpr std::size_t kAlign = 256;
inline constexpr std::array<std::size_t, 6> kVecBytes{256, 256, 128, 4, 4, 4};
inline constexpr std::array<std::size_t, 6> kPartOffsets{0, 32768, 65536, 81920, 82432, 82944};

struct Placement {
    std::size_t page;
    std::array<std::size_t, 6> offsets;
};

struct PageFootprint {
    std::uint64_t count, data, table;
};

// Geometry only. Absolute row IDs and visible counts must fit the index ABI.
inline PageFootprint page_footprint(std::uint64_t len) {
    if (len > std::numeric_limits<std::uint32_t>::max())
        throw std::out_of_range("KV row count exceeds index width");
    const auto count = (len + kPageTokens - 1) / kPageTokens;
    return {count, count * kPageBytes, ((count * 4 + kAlign - 1) / kAlign) * kAlign};
}

inline std::size_t pageCount(std::size_t len) {
    if (len > kMaxTokens) throw std::out_of_range("logical length");
    return page_footprint(len).count;
}

inline std::size_t totalPageBytes(std::size_t len) {
    return pageCount(len) * kPageBytes;
}

inline std::size_t pageTableBytes(std::size_t len) {
    if (len > kMaxTokens) throw std::out_of_range("logical length");
    return page_footprint(len).table;
}

inline Placement projected_location(std::size_t layer, std::size_t token, std::size_t len) {
    (void)page_footprint(len);
    if (layer >= kLayers) throw std::out_of_range("layer");
    if (token >= len) throw std::out_of_range("token outside logical length");
    const std::size_t local = token % kPageTokens;
    const std::size_t slot = layer * kPageTokens + local;
    Placement p{token / kPageTokens, {}};
    for (std::size_t i = 0; i < p.offsets.size(); ++i)
        p.offsets[i] = kPartOffsets[i] + slot * kVecBytes[i];
    return p;
}

inline Placement locate(std::size_t layer, std::size_t token, std::size_t len) {
    if (layer >= kLayers || token >= kMaxTokens || len > kMaxTokens)
        throw std::out_of_range("layer/token/length");
    return projected_location(layer, token, len);
}
}
