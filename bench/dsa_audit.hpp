#pragma once

#include <cstddef>

namespace bench {

// Each sampled query checks its entire causal prefix. Use the written
// length of this sequence, excluding unused capacity and prior resets.
constexpr bool sample_dsa(std::size_t token, std::size_t rows) {
    if (token >= rows) return false;
    if (token < 2 || rows - token <= 2 || token == rows / 2 || token % 4096 == 0)
        return true;
    return (token >= 15 && token <= 17) || token == 44 ||
           token == 907 || token == 908 || token == 1023 || token == 1024 ||
           (token >= 2047 && token <= 2049);
}

} // namespace bench
