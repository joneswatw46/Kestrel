#pragma once

#include <cstddef>
#include <functional>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace kestrel {
using Bytes = std::vector<std::uint8_t>;

// Single additive adapter for Nano 95B layer 0's query projection.
struct Lora {
    std::vector<float> a, b;
    unsigned rank;
    float scale;
    std::uint64_t device_bytes() const {
        return (a.size() + b.size() + rank) * sizeof(float);
    }
};

Lora read_lora(const std::filesystem::path& directory);

struct Tensor {
    std::string shard, dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t offset, size;  // absolute file offset and byte count
    std::string scale;           // empty for unscaled tensors and scales
};

class Checkpoint {
public:
    explicit Checkpoint(std::filesystem::path root);
    const auto& tensors() const { return tensors_; }
    const std::string& layer_pattern() const { return pattern_; }
    const Tensor& at(const std::string& name) const;
    Bytes read(const std::string& name) const;
    // Stream tensor bytes synchronously in bounded chunks; sink owns no storage.
    void read_chunks(const std::string& name, std::size_t chunk_bytes,
                     const std::function<void(std::uint64_t, std::span<const std::uint8_t>)>& sink) const;

private:
    std::filesystem::path root_;
    std::string pattern_;
    std::map<std::string, Tensor> tensors_;
};

// One block stores 32 original nibbles followed by its UE8M0 byte.
Bytes interleave(std::span<const std::uint8_t> packed, std::span<const std::uint8_t> scales);
std::pair<Bytes, Bytes> separate(std::span<const std::uint8_t> blocks);
} // namespace kestrel
