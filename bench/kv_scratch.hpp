#pragma once

#include "dsa_select.hpp"
#include "kv_page.hpp"
#include "tp1.hpp"

#include <cstdint>

namespace device {
// Same layout for host admission and SM120. Keep staging separate so a bad
// head cannot publish partial context. Reuse only after stream completion.
struct ShortKvScratch {
    float context[4096];
    int valid[16];
};

struct SelectedKvScratch {
    ShortKvScratch attention;
    std::uint32_t rows[2048];
    int valid;
};

// ShortKv has already allocated its context and acceptance flag when it
// constructs the page pool. These are the only two buffers still to come.
inline kestrel::DeviceBudget resident_kv_pending(std::size_t capacity, bool selected,
                                                 std::uint64_t reserve) {
    if (!capacity || capacity > kestrel::kMaxTokens)
        throw std::out_of_range("invalid resident KV capacity");
    const auto scores = capacity > kestrel::kDsaTopK ? capacity * sizeof(float) : 0;
    return {0, 0, scores + (selected ? sizeof(SelectedKvScratch) : 0), reserve};
}

// The input ranking and acceptance flag are separate from the mapped
// rows and per-head validity flags inside SelectedKvScratch.
inline constexpr std::uint64_t selected_kv_scratch_bytes =
    sizeof(SelectedKvScratch) + sizeof(SelectedKvScratch::rows) + sizeof(int);

// One scoring step, reused after each layer drains. The four restored
// queries and signed weights are inputs. Projection workspaces are separate.
inline std::uint64_t scored_kv_scratch_bytes(std::size_t visible) {
    if (!visible || visible > kestrel::kMaxTokens)
        throw std::out_of_range("invalid visible KV length");
    return kestrel::sum_device_bytes({
        selected_kv_scratch_bytes, sizeof(float[4][128]), sizeof(float[4]),
        kestrel::device_byte_product({visible, sizeof(float)})});
}
} // namespace device
