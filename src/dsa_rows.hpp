#pragma once
#include "kv_page.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <unordered_set>
#include <vector>
namespace kestrel {
inline std::vector<Placement> dsa_rows(
    std::size_t layer, std::size_t len,
    std::span<const std::uint32_t> selected,
    std::span<const std::uint32_t> table,
    std::size_t physical_pages) {
    if (layer >= kLayers || len > kMaxTokens)
        throw std::invalid_argument("layer or len out of range");
    if (selected.size() > 2048)
        throw std::invalid_argument("too many selected tokens");
    const auto logical_pages = pageCount(len);
    if (table.size() < logical_pages)
        throw std::invalid_argument("page table too short");
    std::unordered_set<std::uint64_t> seen;
    seen.reserve(selected.size());
    for (const auto token : selected) {
        if (token >= len)
            throw std::invalid_argument("selected token out of range");
        if (!seen.insert(token).second)
            throw std::invalid_argument("duplicate selected token");
    }
    std::vector<Placement> result;
    result.reserve(selected.size());
    seen.clear();
    for (const auto token : selected) {
        Placement placement = locate(layer, token, len);
        if (placement.page >= table.size())
            throw std::invalid_argument("logical page out of table range");
        const auto physical = table[placement.page];
        if (physical >= physical_pages)
            throw std::invalid_argument("physical page out of range");
        const std::uint64_t row =
            static_cast<std::uint64_t>(physical) * static_cast<std::uint64_t>(kPageTokens) +
            static_cast<std::uint64_t>(token % kPageTokens);
        if (!seen.insert(row).second) {
            throw std::invalid_argument(
                "dsa_rows refused: distinct logical tokens map onto one physical row");
        }
        placement.page = physical;
        result.push_back(placement);
    }
    return result;
}
}
