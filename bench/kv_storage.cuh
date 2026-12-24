#pragma once

#include "device.hpp"
#include "kv_storage.hpp"

namespace device {
namespace kv_detail {
struct CudaStorage {
    using Allocation = Buffer;

    std::size_t available() const {
        std::size_t free, total;
        check(cudaMemGetInfo(&free, &total));
        return free;
    }

    Allocation allocate(std::size_t bytes) const { return Allocation(bytes); }

    void upload(std::uint8_t* destination, std::span<const std::uint32_t> table) const {
        check(cudaMemcpy(destination, table.data(), table.size_bytes(), cudaMemcpyHostToDevice));
        // A pageable host transfer may return after staging. Complete it
        // before publishing the table to callers on non-default streams.
        check(cudaStreamSynchronize(nullptr));
    }
};
} // namespace kv_detail

using KvStorage = kv_detail::Storage<kv_detail::CudaStorage>;
} // namespace device
