#pragma once
#include "plan.hpp"

#include <charconv>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace bench::full_index {
constexpr size_t scale_size = 98304;

struct Entry {
    string name;
    Range source;
    size_t groups; // MXFP4 scales only
    size_t dest;
};

// The cache writer emits exactly five fields per tensor and a final newline.
// A failed extraction at EOF must not silently discard a partial last record.
inline std::vector<Entry> parse(std::string_view data, size_t count) {
    std::vector<Entry> entries;
    entries.reserve(count);
    auto field = [&](char delimiter) {
        auto n = data.find(delimiter);
        if (!n || n == data.npos) throw std::runtime_error("malformed cached index");
        auto value = data.substr(0, n);
        data.remove_prefix(n + 1);
        return value;
    };
    auto number = [&](char delimiter) {
        auto token = field(delimiter);
        uint64_t value;
        auto end = token.data() + token.size();
        auto [ptr, ec] = std::from_chars(token.data(), end, value);
        if (ec != std::errc{} || ptr != end) throw std::runtime_error("invalid cached integer");
        return value;
    };
    for (size_t i = 0; i < count; ++i) {
        auto name = field(' ');
        auto shard = field(' ');
        if (name.find_first_of("\n\t\r\0", 0, 4) != name.npos ||
            shard.find_first_of("\n\t\r\0", 0, 4) != shard.npos)
            throw std::runtime_error("invalid cached tensor or shard name");
        Range source{string(shard), number(' '), number(' ')};
        auto groups = number('\n');
        if (groups > std::numeric_limits<size_t>::max()) throw std::runtime_error("invalid groups");
        entries.push_back({string(name), std::move(source), size_t(groups), 0});
    }
    if (!data.empty()) throw std::runtime_error("trailing cached index data");
    return entries;
}

// Payloads exclude the Safetensors headers. TP1 maps every payload byte
// exactly once, in source order, into one contiguous device allocation.
inline void layout(std::span<Entry> entries, std::span<const Range> payloads,
                   uint64_t total, size_t expected_scales) {
    std::unordered_set<std::string_view> names, shards;
    names.reserve(entries.size());
    size_t tensor = 0, scales = 0, weights = 0;
    uint64_t bytes = 0;
    for (const auto& payload : payloads) {
        if (payload.shard.empty() || !shards.insert(payload.shard).second ||
            !payload.bytes || payload.bytes > total - bytes ||
            payload.start > std::numeric_limits<uint64_t>::max() - payload.bytes)
            throw std::runtime_error("invalid shard payload");
        uint64_t used = 0;
        while (used < payload.bytes) {
            if (tensor == entries.size()) throw std::runtime_error("missing tensor");
            auto& e = entries[tensor++];
            const auto& r = e.source;
            // Source offsets include the header. Only device offsets are bounded by total.
            if (r.shard != payload.shard || r.start != payload.start + used ||
                !r.bytes || r.bytes > payload.bytes - used)
                throw std::runtime_error("invalid extent: " + e.name);
            if (e.name.empty() || !names.insert(e.name).second)
                throw std::runtime_error("empty or duplicate tensor: " + e.name);
            if (e.name.ends_with(".weight_scale")) {
                const bool w1 = e.name.ends_with(".w1.weight_scale") && e.groups == 24;
                const bool w2 = e.name.ends_with(".w2.weight_scale") && e.groups == 128;
                if (r.bytes != scale_size || !(w1 || w2))
                    throw std::runtime_error("bad tile: " + e.name);
                ++scales;
            } else {
                if (e.groups) throw std::runtime_error("unexpected scale groups: " + e.name);
                if (e.name.find(".experts.") != string::npos) {
                    if (r.bytes != scale_size * 16 ||
                        !(e.name.ends_with(".w1.weight") || e.name.ends_with(".w2.weight")))
                        throw std::runtime_error("invalid expert: " + e.name);
                    ++weights;
                }
            }
            e.dest = bytes;
            used += r.bytes;
            bytes += r.bytes;
        }
    }
    if (tensor != entries.size() || bytes != total || scales != expected_scales || weights != scales)
        throw std::runtime_error("incomplete checkpoint");
    for (const auto& e : entries) {
        if (!e.groups) continue;
        auto name = std::string_view(e.name);
        name.remove_suffix(sizeof("_scale") - 1);
        if (name.find(".experts.") == name.npos || !names.contains(name))
            throw std::runtime_error("unpaired scale: " + e.name);
    }
}

// A matching blob digest does not guarantee a usable index. Never mix
// partially validated offsets with entries from the native checkpoint.
inline std::vector<Entry> load(std::string_view cached, size_t count,
                               std::span<const Range> payloads, uint64_t total,
                               size_t expected_scales, bool& hit, auto read_native) {
    hit = false;
    if (!cached.empty()) {
        try {
            auto entries = parse(cached, count);
            layout(entries, payloads, total, expected_scales);
            hit = true;
            return entries;
        } catch (const std::runtime_error&) {
            // Only cached row and layout validation can trigger a rebuild.
        }
    }
    auto entries = read_native();
    if (entries.size() != count) throw std::runtime_error("unexpected checkpoint size");
    layout(entries, payloads, total, expected_scales);
    return entries;
}
} // namespace bench::full_index
