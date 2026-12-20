#pragma once

#include "image_layout.hpp"

#include <cstdint>
#include <span>

namespace kestrel {
struct ImagePixels {
    ImageLayout layout;
    std::vector<float> chw;  // Normalized RGB, 3 x layout.height x layout.width.
};

// One already decoded, oriented image. Packed RGB8 or straight-alpha RGBA8.
// The decoder must enforce the request's source limits before allocating.
ImagePixels nano_image_pixels(int width, int height, int channels,
                              std::span<const std::uint8_t> pixels);
} // namespace kestrel
