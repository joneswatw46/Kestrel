#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace device {
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Buffer {
    std::uint8_t* ptr = nullptr;
    explicit Buffer(std::size_t n) { check(cudaMalloc(&ptr, n)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }
};

void init();
void self_test();
void verify(const std::uint8_t* packed, const std::uint8_t* tiled,
            const std::uint8_t* host, const std::uint8_t* linear, unsigned rows, unsigned groups);
} // namespace device
