#pragma once

#include "tp1.hpp"

#include <algorithm>

namespace bench {
// ImageRows retains the entire prompt's projection. All images share one
// encoder workspace sized for the largest patch grid.
struct VisionBudget {
    static constexpr std::uint64_t weight_ceiling = 3'340'763'136;
    static constexpr std::uint64_t protected_free = 1'878'470'656;
    static constexpr std::uint64_t row_bytes = 3072 * sizeof(float);
    std::uint64_t projection, pixels, features, planes, reserve;

    VisionBudget(std::uint64_t rows, std::uint64_t largest_patches, std::uint64_t resident_reserve = 0)
        : projection(kestrel::device_byte_product({rows, row_bytes})),
          pixels(kestrel::device_byte_product({largest_patches, 588, sizeof(float)})),
          features(kestrel::device_byte_product({largest_patches, 2048, sizeof(float)})),
          planes(kestrel::device_byte_product({6, features})),
          reserve(std::max(protected_free, resident_reserve)) {}

    kestrel::DeviceBudget peak(bool resident = false) const {
        return {resident ? 0 : weight_ceiling, 0, kestrel::sum_device_bytes({projection, pixels, features, planes}),
                reserve};
    }

    void check(std::uint64_t available, bool resident = false) const {
        if (available < peak(resident).required()) throw std::length_error("insufficient vision budget");
    }
};
} // namespace bench
