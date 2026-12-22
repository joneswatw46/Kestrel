#pragma once
#include "kv_prefill.hpp"
#include "service_budget.hpp"

namespace bench {
// Normalized metadata for one pinned model and position scheme. Zero means
// unknown, except that an absent extension leaves the native limit intact.
struct ContextLimits {
    size_t native, extended, verified_positions, path, service;

    void check(size_t requested) const {
        if (!native || !verified_positions || !path || !service)
            throw std::invalid_argument("unknown context capability");
        if (extended && extended < native)
            throw std::invalid_argument("inconsistent context extension");
        if (!requested || requested > std::max(native, extended))
            throw std::out_of_range("model context");
        if (requested > verified_positions) throw std::out_of_range("position encoding");
        if (requested > path) throw std::out_of_range("execution path");
        if (requested > service) throw std::out_of_range("service context");
    }
};

struct SlotDemand {
    size_t history, prompt, generation, guaranteed;
};

struct ContextProjection {
    kestrel::DeviceBudget budget;
    uint64_t allocated_pages, promised_pages;
};

// Pure pre-load projection, including idle slots with service guarantees.
// No page pool, model state or dispatch capability is modified here.
inline ContextProjection project_context(std::string_view pattern, ContextLimits limits,
                                         std::span<const SlotDemand> slots,
                                         kestrel::DeviceBudget shared, uint64_t free_bytes) {
    using namespace kestrel;
    if (slots.empty()) throw std::invalid_argument("empty service");
    ContextProjection result{shared, 0, 0};
    for (const auto& s : slots) {
        const auto end = reserved_positions(std::numeric_limits<size_t>::max(),
                                            s.history, s.prompt, s.generation);
        const auto committed = std::max(end, s.guaranteed);
        limits.check(committed);
        const auto one = project_service_budget(pattern, shared.weights, committed, 1, 0, 0);
        result.budget.workspace = sum_device_bytes({result.budget.workspace, one.per_slot});
        result.allocated_pages = sum_device_bytes({result.allocated_pages, page_footprint(s.history).count});
        result.promised_pages = sum_device_bytes({result.promised_pages, page_footprint(committed).count});
        // Both totals only grow. Report the first failing slot before inspecting
        // later demands. map_selected stores uint32 rows, but PagedVector::pair
        // takes an int, so the last promised row must fit both representations.
        constexpr auto max_row = std::min<uint64_t>(std::numeric_limits<uint32_t>::max(),
                                                    std::numeric_limits<int>::max());
        if (result.promised_pages > (max_row + 1) / kPageTokens)
            throw std::out_of_range("physical KV row index");
        result.budget.check_resident_capacity(free_bytes);
    }
    return result;
}
} // namespace bench
