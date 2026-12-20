#include "image_layout.hpp"

#include <algorithm>
#include <stdexcept>

namespace kestrel {
ImageLayout nano_image_layout(int width, int height) {
    if (width <= 0 || height <= 0) throw std::invalid_argument("nonpositive image size");
    constexpr int cell = 14 * 2;
    constexpr int max_side = 1540;
    constexpr int image = 10, row_break = 12, image_end = 13;
    const double ratio = std::max(width, height) / double(max_side);
    auto cells = [ratio](int side) {
        if (ratio > 1) {
            // Match the processor's two divisions and round pixels to nearest
            // (ties to even) before covering them with whole merged patches.
            const double pixels = side / ratio;
            const int lower = static_cast<int>(pixels);
            const double fraction = pixels - lower;
            const bool up = fraction > 0.5 || (fraction == 0.5 && lower % 2);
            side = std::max(1, lower + int(up));
        }
        return (side + cell - 1) / cell;
    };
    const int columns = cells(width), rows = cells(height);
    ImageLayout result{columns * cell, rows * cell, {}};
    result.tokens.reserve(rows * (columns + 1));
    for (int row = 0; row < rows; ++row) {
        result.tokens.insert(result.tokens.end(), columns, image);
        result.tokens.push_back(row + 1 == rows ? image_end : row_break);
    }
    return result;
}
} // namespace kestrel
