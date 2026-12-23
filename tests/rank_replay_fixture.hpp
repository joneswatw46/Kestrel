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

inline std::vector<unsigned> rank_pair_fixture(std::size_t rows, std::size_t earlier, std::size_t later)
{
    if (rows < 2 || rows > 262144 || earlier >= later || later >= rows)
        throw std::invalid_argument("invalid rank pair fixture dimensions");

    std::vector<unsigned> markers;
    markers.reserve(rows);
    for (std::size_t index = 0; index < rows; ++index)
    {
        if (index < earlier)
            markers.push_back(2);
        else if (index == earlier)
            markers.push_back(0);
        else if (index == later)
            markers.push_back(1);
        else
            markers.push_back(3);
    }
    return markers;
}
