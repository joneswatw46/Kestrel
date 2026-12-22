#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include "tp1.hpp"
#include "kv_page.hpp"

namespace kestrel {
inline DeviceBudget paged_budget(DeviceBudget base, std::size_t capacity, std::uint64_t scratch) {
    if (capacity == 0 || static_cast<std::uint64_t>(capacity) > kMaxTokens) {
        throw std::out_of_range("paged_budget capacity out of range");
    }
    const std::uint64_t page_bytes = totalPageBytes(capacity);
    const std::uint64_t table_bytes = pageTableBytes(capacity);
    base.workspace = sum_device_bytes({base.workspace, page_bytes, table_bytes, scratch});
    (void)base.required();
    return base;
}
}
