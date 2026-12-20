#pragma once

#include "checkpoint.hpp"
#include <cuda_runtime.h>
#include <optional>

namespace startup {
struct Options {
    std::filesystem::path cache, adapter;
    unsigned chunk_mib = 0, reserve_mib = 256;
    bool enabled = false;
    int parse(int argc, char** argv);
};

struct Upload {
    std::filesystem::path root;
    kestrel::Bytes staging;
    void copy(const kestrel::Tensor& t, std::uint8_t* dest);
};

Upload configure(const Options& options, const std::filesystem::path& root,
                 const kestrel::Checkpoint& cp, const cudaDeviceProp& gpu,
                 const std::optional<kestrel::Lora>& adapter, std::uint64_t work_bytes);
} // namespace startup
