#pragma once
#include "full_index.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <tuple>
#include <unordered_map>

namespace bench {
namespace resident_detail {
struct Index {
    std::unordered_map<string, uint64_t> offsets;
    std::vector<string> order;
    uint64_t bytes = 0;

    uint64_t offset(const string& name) const { return offsets.at(name); }
    std::span<const string> source_order() const { return order; }
};

// Checkpoint has already checked the file headers and exact payload coverage.
// Reconstruct those ranges from its table without reopening the shards.
inline Index build(const std::map<string, kestrel::Tensor>& tensors, size_t count,
                   size_t shards, uint64_t total, size_t scales) {
    if (tensors.size() != count) throw std::runtime_error("unexpected resident tensor count");
    std::vector<full_index::Entry> entries;
    entries.reserve(count);
    for (const auto& [name, t] : tensors) {
        size_t groups = name.ends_with(".weight_scale") ? t.shape.at(1) : 0;
        entries.push_back({name, {t.shard, t.offset, t.size}, groups, 0});
    }
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        return std::tie(a.source.shard, a.source.start) < std::tie(b.source.shard, b.source.start);
    });
    std::vector<Range> payloads;
    for (const auto& entry : entries) {
        const auto& r = entry.source;
        if (payloads.empty() || payloads.back().shard != r.shard)
            payloads.push_back({r.shard, r.start, 0});
        auto& used = payloads.back().bytes;
        if (r.bytes > total - used) throw std::runtime_error("oversized resident shard");
        used += r.bytes;
    }
    if (payloads.size() != shards) throw std::runtime_error("unexpected resident shard count");
    full_index::layout(entries, payloads, total, scales);

    // Keep raw expert scales in kernel order. A BF16 tail can otherwise
    // leave the next F32 view misaligned in the single device allocation.
    Index index;
    index.offsets.reserve(count);
    index.order.reserve(count);
    for (auto& entry : entries) {
        const uint64_t padding = (4 - index.bytes % 4) % 4;
        const auto left = std::numeric_limits<uint64_t>::max() - index.bytes;
        if (padding > left || entry.source.bytes > left - padding)
            throw std::overflow_error("resident allocation overflow");
        index.bytes += padding;
        index.offsets.emplace(entry.name, index.bytes);
        index.order.push_back(std::move(entry.name));
        index.bytes += entry.source.bytes;
    }
    return index;
}
} // namespace resident_detail

class ResidentLayout {
    resident_detail::Index index;
public:
    const uint64_t bytes;
    explicit ResidentLayout(const kestrel::Checkpoint& cp)
        : index(resident_detail::build(cp.tensors(), 60861, 4, 63283851710ULL, 29696)),
          bytes(index.bytes) {}

    uint64_t offset(const string& name) const { return index.offset(name); }
    std::span<const string> source_order() const { return index.source_order(); }
};
} // namespace bench
