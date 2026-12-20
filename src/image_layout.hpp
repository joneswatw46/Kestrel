#pragma once

#include <vector>

namespace kestrel {
struct ImageLayout {
    int width, height;  // Resized pixel dimensions, aligned to 2 x 2 patches.
    std::vector<int> tokens;  // One image, including all row and end markers.
};

// Nano 95B 8b1fcd46. Dimensions are after orientation correction.
// This computes only the layout, not admission for decoding the source image.
ImageLayout nano_image_layout(int width, int height);
} // namespace kestrel
