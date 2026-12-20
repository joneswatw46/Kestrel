#include "checkpoint.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace kestrel {
Bytes interleave(std::span<const std::uint8_t> packed, std::span<const std::uint8_t> scales) {
    if (packed.empty() || packed.size() % 16 || packed.size() / 16 != scales.size() ||
        scales.size() > std::numeric_limits<std::size_t>::max() / 17)
        throw std::invalid_argument("invalid MXFP4 block count");

    Bytes blocks(17 * scales.size());
    for (std::size_t i = 0; i < scales.size(); ++i) {
        std::copy_n(packed.data() + 16 * i, 16, blocks.data() + 17 * i);
        blocks[17 * i + 16] = scales[i];
    }
    return blocks;
}

std::pair<Bytes, Bytes> separate(std::span<const std::uint8_t> blocks) {
    if (blocks.empty() || blocks.size() % 17)
        throw std::invalid_argument("incomplete MXFP4 block");
    Bytes scales(blocks.size() / 17), packed(16 * scales.size());
    for (std::size_t i = 0; i < scales.size(); ++i) {
        std::copy_n(blocks.data() + 17 * i, 16, packed.data() + 16 * i);
        scales[i] = blocks[17 * i + 16];
    }
    return {std::move(packed), std::move(scales)};
}
} // namespace kestrel
