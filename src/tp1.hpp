#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>

namespace kestrel {

// The only supported execution topology. No communicator or staging copy.
struct Tp1 {
    explicit Tp1(int rank = 0, int world_size = 1) {
        if (rank != 0 || world_size != 1)
            throw std::invalid_argument("TP1 requires rank 0 and world size 1");
    }

    template<class T>
    std::span<T> all_reduce_sum(std::span<T> local) const { return local; }

    template<class T>
    std::span<T> all_gather(std::span<T> local) const { return local; }
};

inline std::uint64_t sum_device_bytes(std::initializer_list<std::uint64_t> sizes) {
    std::uint64_t bytes = 0;
    for (auto size : sizes) {
        if (size > std::numeric_limits<std::uint64_t>::max() - bytes)
            throw std::overflow_error("VRAM budget overflow");
        bytes += size;
    }
    return bytes;
}

// Element counts for one prefix Session. Only the convolution probe is
// always FP32, independent of the Session storage type.
struct PrefixWorkspace {
    std::uint64_t state_size, head_dim, other_values, probe_values;

    template<class T>
    std::uint64_t required(std::uint64_t slots, std::uint64_t attentions,
                           std::uint64_t capacity) const {
        auto product = [](std::initializer_list<std::uint64_t> factors) {
            std::uint64_t n = 1;
            for (auto factor : factors) {
                if (factor && n > std::numeric_limits<std::uint64_t>::max() / factor)
                    throw std::overflow_error("VRAM budget overflow");
                n *= factor;
            }
            return n;
        };
        // Keep the original prefix allowance as a floor, not an extra copy.
        return sum_device_bytes({
            product({std::max<std::uint64_t>(3, slots), state_size, sizeof(T)}),
            product({std::max<std::uint64_t>(1, attentions), 2, capacity, head_dim, sizeof(T)}),
            product({other_values, sizeof(T)}),
            product({probe_values, sizeof(float)})});
    }
};

// Additional, simultaneously live allocations on a discrete GPU. Host
// staging is accounted separately. Existing allocations already reduce free.
struct DeviceBudget {
    std::uint64_t weights, adapter, workspace, reserve;

    std::uint64_t required() const {
        return sum_device_bytes({weights, adapter, workspace, reserve});
    }
};

} // namespace kestrel
