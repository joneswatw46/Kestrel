#pragma once

#include "dsa_select.hpp"
#include "kv_page.hpp"
#include "tp1.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace device {
// Same layout for host admission and SM120. Keep staging separate so a bad
// head cannot publish partial context. Reuse only after stream completion.
struct ShortKvScratch {
    float context[4096];
    int valid[16];
};

struct SelectedKvScratch {
    ShortKvScratch attention;
    int valid;
    std::uint32_t rows[kestrel::kDsaTopK];
};

// Stage one contiguous upload without narrowing the signed mixing weights.
struct SelectedQuery {
    float values[512];
    double heads[4];

    static SelectedQuery pack(const std::array<float, 516>& query,
                              const std::array<double, 4>& mixing) {
        SelectedQuery result;
        std::copy_n(query.begin(), 512, result.values);
        std::copy(mixing.begin(), mixing.end(), result.heads);
        return result;
    }
};
static_assert(offsetof(SelectedQuery, heads) == 512 * sizeof(float));
static_assert(sizeof(SelectedQuery) == 512 * sizeof(float) + 4 * sizeof(double));

// Before attention maps the pages, its scratch holds the selection verdict
// and the ranked prefix. A rejected tile can leave stale IDs in the buffer.
struct SelectedRank {
    int valid;
    std::uint32_t rows[kestrel::kDsaTopK];

    static std::size_t bytes(std::size_t keep) {
        if (!keep || keep > kestrel::kDsaTopK) throw std::out_of_range("invalid DSA rank length");
        return offsetof(SelectedRank, rows) + keep * sizeof(std::uint32_t);
    }

    std::span<std::uint32_t> checked_rows(std::size_t keep) {
        if (valid != 1) throw std::runtime_error("resident FP64 DSA selection rejected");
        bytes(keep);
        return {rows, keep};
    }
};
static_assert(offsetof(SelectedRank, rows) == sizeof(int));
static_assert(offsetof(SelectedKvScratch, rows) ==
              offsetof(SelectedKvScratch, valid) + offsetof(SelectedRank, rows));
static_assert(sizeof(SelectedKvScratch) == sizeof(ShortKvScratch) + sizeof(SelectedRank));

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
