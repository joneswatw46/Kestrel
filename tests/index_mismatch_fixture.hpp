#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>

namespace fixture {
inline std::array<float, 128> index_mismatch_key(std::size_t position) {
    if (position > 1762) {
        throw std::out_of_range("position exceeds 1762");
    }

    std::array<float, 128> result{};

    if (position == 908) {
        result[0] = 1.0f;
        result[1] = (1.0f / 448.0f) * 0x1p-9f;
        result[2] = -1.0f;
    }

    return result;
}
}
