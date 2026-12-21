#pragma once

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

// Additional, simultaneously live allocations on a discrete GPU. Host
// staging is accounted separately. Existing allocations already reduce free.
struct DeviceBudget {
    std::uint64_t weights, adapter, workspace, reserve;

    std::uint64_t required() const {
        auto bytes = weights;
        for (auto extra : {adapter, workspace, reserve}) {
            if (extra > std::numeric_limits<std::uint64_t>::max() - bytes)
                throw std::overflow_error("VRAM budget overflow");
            bytes += extra;
        }
        return bytes;
    }
};

} // namespace kestrel
