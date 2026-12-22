#pragma once

#include "checkpoint.hpp"
#include "tp1.hpp"

namespace bench {
// The key branch uses unscaled BF16, unlike the query projection.
// Validate the complete set before opening any of the three ranges.
inline std::uint64_t indexer_key_bytes(const std::map<std::string, kestrel::Tensor>& tensors,
                                       const std::string& prefix) {
    auto bytes = [&](const char* suffix, std::vector<std::uint64_t> shape) {
        const auto name = prefix + suffix;
        const auto& t = tensors.at(name);
        std::uint64_t expected = sizeof(std::uint16_t);
        for (auto extent : shape) expected *= extent;
        if (t.dtype != "BF16" || t.shape != shape || !t.scale.empty() || t.size != expected)
            throw std::runtime_error("invalid indexer key layout: " + name);
        return expected;
    };
    return kestrel::sum_device_bytes({bytes("wk.weight", {128, 3072}),
                                      bytes("k_norm.weight", {128}),
                                      bytes("k_norm.bias", {128})});
}
} // namespace bench
