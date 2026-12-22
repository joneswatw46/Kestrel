#pragma once
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

inline std::vector<std::pair<std::size_t, std::size_t>> rank_schedule(
    std::size_t rows,
    std::size_t bad_row,
    std::size_t missing_layer
) {
    if (rows < 1 || rows > 2049 || bad_row > rows || missing_layer >= 8) {
        throw std::invalid_argument("invalid rank schedule parameters");
    }

    std::vector<std::pair<std::size_t, std::size_t>> schedule;
    schedule.reserve(8 * rows);

    for (std::size_t token = 0; token < rows; ++token) {
        for (std::size_t layer = 0; layer < 8; ++layer) {
            std::size_t emitted_layer = layer;
            if (token == bad_row && layer == missing_layer) {
                emitted_layer = (layer + 1) % 8;
            }
            schedule.emplace_back(emitted_layer, token);
        }
    }

    return schedule;
}