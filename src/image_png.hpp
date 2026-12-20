#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace kestrel {
using PngBytes = std::span<const std::uint8_t>;

struct PngImage {
    int width, height, channels;
    std::vector<std::uint8_t> pixels;
};

struct PngLimits {
    std::size_t images, encoded_bytes, decoded_bytes, chw_bytes;
};

// Aggregate admission before decoding any pixels. Inputs must remain immutable
// until return. Non-interlaced RGB8/RGBA8, in stored orientation.
std::vector<PngImage> decode_png_batch(std::span<const PngBytes> files, PngLimits limits);
} // namespace kestrel
