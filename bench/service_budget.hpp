#pragma once
#include "kv_budget.hpp"
#include "kv_scratch.hpp"
#include "resident_layout.hpp"
#include "sm120.hpp"

namespace bench {
// A pre-load projection for pinned Nano. Shared allocations are counted once.
// Each slot owns its session, page table, staging and long-history scores.
struct ServiceBudget {
    kestrel::DeviceBudget device;
    uint64_t pages, tables, delta, per_slot;
};

inline void check_physical_kv_pages(uint64_t pages) {
    // map_selected stores uint32 rows, but PagedVector::pair takes an int.
    // The last physical row of the shared pool must fit both representations.
    constexpr auto max_row = std::min<uint64_t>(std::numeric_limits<uint32_t>::max(),
                                                std::numeric_limits<int>::max());
    if (pages > (max_row + 1) / kestrel::kPageTokens)
        throw std::out_of_range("physical KV row index");
}

inline ServiceBudget project_service_budget(std::string_view pattern, uint64_t weights,
                                    size_t context, uint64_t slots, uint64_t extra,
                                    uint64_t reserve) {
    using namespace kestrel;
    const auto count = [&](char kind) { return std::count(pattern.begin(), pattern.end(), kind); };
    if (pattern.size() != 72 || count('M') != 32 || count('*') != 8 ||
        count('E') != 28 || count('-') != 4 || !weights || !slots)
        throw std::invalid_argument("expected Nano trunk and non-empty service");
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        if ((pattern[i] == 'E' || pattern[i] == '-') &&
            (!i || (pattern[i-1] != 'M' && pattern[i-1] != '*')))
            throw std::invalid_argument("invalid hybrid stage order");
    }
    // Same double Session and Routing layout as resident FP8. One staging row
    // replaces the old contiguous history. Budget the selected path throughout.
    constexpr PrefixWorkspace work{247296, 256, 35424, 0};
    const auto base = resident_budget<double>(0, work.required<double>(32, 8, 1), 28, 120, 0);
    const auto scratch = sum_device_bytes({sizeof(device::ShortKvScratch), sizeof(int),
        sizeof(device::SelectedKvScratch), context > 2048 ? device_byte_product({context, sizeof(float)}) : 0});
    if (!context) throw std::out_of_range("empty context");
    const auto footprint = page_footprint(context);
    const auto one = sum_device_bytes({base.required(), footprint.data, footprint.table, scratch});
    const auto all = [&](uint64_t bytes) { return device_byte_product({slots, bytes}); };
    const DeviceBudget total{weights, 0, sum_device_bytes({extra, all(one)}), reserve};
    (void)total.required();
    check_physical_kv_pages(all(footprint.count));
    return {total, all(footprint.data), all(footprint.table),
            all(32 * work.state_size * sizeof(double)), one};
}

inline ServiceBudget service_budget(std::string_view pattern, uint64_t weights,
                                    size_t context, uint64_t slots, uint64_t extra,
                                    uint64_t reserve) {
    if (context > kestrel::kMaxTokens) throw std::out_of_range("Nano dispatch context limit");
    return project_service_budget(pattern, weights, context, slots, extra, reserve);
}

inline void check_expert_tiles(const std::map<string, kestrel::Tensor>& tensors) {
    // Checkpoint already paired every routed weight with its UE8M0 scale.
    for (const auto& [name, t] : tensors) {
        if (!name.ends_with(".weight_scale")) continue;
        if (t.dtype != "U8" || t.shape.size() != 2 ||
            t.shape[0] > std::numeric_limits<unsigned>::max() ||
            t.shape[1] > std::numeric_limits<unsigned>::max())
            throw std::invalid_argument("unsupported scale: " + name);
        device::mxfp4_launch(static_cast<unsigned>(t.shape[0]), static_cast<unsigned>(t.shape[1]));
    }
}
} // namespace bench
