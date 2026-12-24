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

inline std::uint64_t device_byte_product(std::initializer_list<std::uint64_t> factors) {
    std::uint64_t n = 1;
    for (auto factor : factors) {
        if (factor && n > std::numeric_limits<std::uint64_t>::max() / factor)
            throw std::overflow_error("VRAM budget overflow");
        n *= factor;
    }
    return n;
}

// Element counts for one prefix Session. Only the convolution probe is
// always FP32, independent of the Session storage type.
struct PrefixWorkspace {
    std::uint64_t state_size, head_dim, other_values, probe_values;

    template<class T>
    std::uint64_t required(std::uint64_t slots, std::uint64_t attentions,
                           std::uint64_t capacity) const {
        // Keep the original prefix allowance as a floor, not an extra copy.
        return sum_device_bytes({
            device_byte_product({std::max<std::uint64_t>(3, slots), state_size, sizeof(T)}),
            device_byte_product({std::max<std::uint64_t>(1, attentions), 2, capacity, head_dim, sizeof(T)}),
            device_byte_product({other_values, sizeof(T)}),
            device_byte_product({probe_values, sizeof(float)})});
    }
};

// Additional, simultaneously live allocations on a discrete GPU. Host
// staging is accounted separately. Existing allocations already reduce free.
struct DeviceBudget {
    std::uint64_t weights, adapter, workspace, reserve;

    std::uint64_t required() const {
        return sum_device_bytes({weights, adapter, workspace, reserve});
    }

    void check_resident_capacity(std::uint64_t free_bytes) const {
        if (free_bytes < required())
            throw std::runtime_error("insufficient VRAM for resident layout");
    }

    // Once allocations are live, the free count already excludes their bytes.
    void check_resident_reserve(std::uint64_t free_bytes) const {
        if (free_bytes < reserve)
            throw std::runtime_error("insufficient VRAM to preserve resident reservation");
    }
};

// Nano 95B single-row greedy/step. PrefixWorkspace already covers Session.
// Each MoE owns its Gate and Experts scratch until the last token. Bias,
// scales and packed matrices are views into the aligned weight allocation.
template<class T>
DeviceBudget resident_budget(std::uint64_t aligned_weights, std::uint64_t session_bytes,
                             std::uint64_t moe_count, std::uint64_t routing_bytes,
                             std::uint64_t reserve) {
    constexpr std::uint64_t vocab = 262144, experts = 512, selected = 10;
    constexpr std::uint64_t latent = 768, expert_hidden = 4096, width = 3072;
    // Gate logits, then input, hidden_rows, outputs, merged, normalized, result.
    constexpr auto values = experts + latent + expert_hidden + selected * latent +
                            latent + latent + width;
    const auto per_moe = sum_device_bytes({values * sizeof(T), routing_bytes});
    const auto workspace = sum_device_bytes({
        session_bytes, vocab * sizeof(T), device_byte_product({moe_count, per_moe})});
    return {aligned_weights, 0, workspace, reserve};
}

} // namespace kestrel
