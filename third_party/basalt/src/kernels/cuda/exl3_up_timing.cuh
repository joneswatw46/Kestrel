#pragma once

#include "basalt/kernels/exl3_tile.hpp"
#include <cuda_runtime.h>

namespace basalt::kernels::exl3_tile {

// CUDA events cannot split the MMA and the in-register activation. Bracket
// the complete epilogue, including BF16 rounding and the packed store, with
// a common CTA boundary. No global scratch writes or extra barriers unless
// timing was requested. Only compare timestamps from the same CTA.
__device__ __forceinline__ unsigned long long timestamp_ns() {
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
}

struct UpClock {
    unsigned long long begin, activation;

    __device__ __forceinline__ void start() {
        if (threadIdx.x == 0) begin = timestamp_ns();
        __syncthreads();
    }
    __device__ __forceinline__ void before_store() {
        __syncthreads();
        if (threadIdx.x == 0) activation = timestamp_ns();
        __syncthreads();
    }
    __device__ __forceinline__ void finish(UpTiming* total, int count) {
        __syncthreads();
        if (threadIdx.x == 0) {
            const auto end = timestamp_ns();
            atomicAdd(&total->active_ns, end - begin);
            atomicAdd(&total->epilogue_ns, end - activation);
            atomicAdd(&total->row_bands, (unsigned long long) count);
        }
    }
};

}  // namespace basalt::kernels::exl3_tile
