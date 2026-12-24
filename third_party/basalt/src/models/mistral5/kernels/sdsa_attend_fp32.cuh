// Native-only FP32 SDSA attention over FP32 KV cache rows. The pack / .basalt
// path keeps the BF16 MMA kernels in sdsa_attend.cuh and sdsa_attend_tc.cuh.
// One block owns one (row, head). Warps compute independent FP32 QK dots so a
// key no longer waits on a block-wide reduction.
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

constexpr int kFp32AttnThreads = 256;

__device__ __forceinline__ float fp32_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float fp32_warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ float fp32_block_sum(float v, float* scratch) {
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    v = fp32_warp_sum(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    v = threadIdx.x < 8 ? scratch[threadIdx.x] : 0.f;
    if (threadIdx.x < 32) v = fp32_warp_sum(v);
    if (threadIdx.x == 0) scratch[0] = v;
    __syncthreads();
    return scratch[0];
}

__device__ float fp32_block_max(float v, float* scratch) {
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    v = fp32_warp_max(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    v = threadIdx.x < 8 ? scratch[threadIdx.x] : -INFINITY;
    if (threadIdx.x < 32) v = fp32_warp_max(v);
    if (threadIdx.x == 0) scratch[0] = v;
    __syncthreads();
    return scratch[0];
}

/// One block per (row, head), 256 threads. Q, K and V stay FP32.
template <bool Q8>
__global__ void __launch_bounds__(kFp32AttnThreads) attend_fp32_kernel(
    const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
    int heads, int top_k, float scale, const uint8_t* __restrict__ cache0,
    const uint8_t* const* __restrict__ row_cache, int64_t cs, float* __restrict__ out,
    ::basalt::kernels::Q81Fm* __restrict__ out_q8, int r0) {
    ::basalt::kernels::pdl_wait();
    const int r = r0 + (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    if (h >= heads) return;
    const uint8_t* __restrict__ cache = row_cache ? row_cache[r] : cache0;
    const int32_t n = pos[r] + 1;
    const int32_t nk = n > top_k ? top_k : n;
    const bool use_sel = n > top_k;
    const int d = (int) threadIdx.x;
    const int warp = d >> 5, lane = d & 31;
    extern __shared__ float fp32_smem[];
    float* scores = fp32_smem;
    float* qsm = fp32_smem + top_k;
    float* scratch = qsm + kSdsaHeadDim;

    const float* qh = q + (size_t) r * ld_q + (size_t) h * kSdsaHeadDim;
    qsm[d] = qh[d];
    __syncthreads();

    for (int32_t j0 = 0; j0 < nk; j0 += 8) {
        const int32_t j = j0 + warp;
        if (j < nk) {
            const int32_t key = use_sel ? sel[(size_t) r * top_k + j] : j;
            const float* krow = reinterpret_cast<const float*>(cache + (size_t) key * cs);
            float dot = 0.f;
#pragma unroll
            for (int t = 0; t < kSdsaHeadDim / 32; ++t) {
                const int i = lane + t * 32;
                dot += qsm[i] * krow[i];
            }
            dot = fp32_warp_sum(dot);
            if (lane == 0) scores[j] = scale * dot;
        }
    }
    __syncthreads();

    float local_max = -INFINITY;
    for (int32_t j = d; j < nk; j += kFp32AttnThreads) local_max = fmaxf(local_max, scores[j]);
    const float mx = fp32_block_max(local_max, scratch);
    float local_sum = 0.f;
    for (int32_t j = d; j < nk; j += kFp32AttnThreads) {
        const float p = expf(scores[j] - mx);
        scores[j] = p;
        local_sum += p;
    }
    const float denom = fp32_block_sum(local_sum, scratch);
    const float inv = denom == 0.f ? 0.f : 1.f / denom;
    for (int32_t j = d; j < nk; j += kFp32AttnThreads) scores[j] *= inv;
    __syncthreads();

    float acc = 0.f;
    for (int32_t j = 0; j < nk; ++j) {
        const int32_t key = use_sel ? sel[(size_t) r * top_k + j] : j;
        const float* vrow = reinterpret_cast<const float*>(cache + (size_t) key * cs) + kSdsaHeadDim;
        acc += scores[j] * vrow[d];
    }
    if constexpr (Q8) {
        const size_t blk = ((size_t) r * heads + h) * (kSdsaHeadDim / 32) + (size_t) (d >> 5);
        ::basalt::kernels::q8_1_store_fm(acc, out_q8, blk, d & 31);
    } else {
        out[((size_t) r * heads + h) * kSdsaHeadDim + d] = acc;
    }
}

inline size_t attend_fp32_smem_bytes(int top_k) {
    return ((size_t) top_k + (size_t) kSdsaHeadDim + 32u) * sizeof(float);
}

inline dim3 attend_fp32_grid(int rows, int heads) {
    return dim3((unsigned) rows, (unsigned) heads);
}

}  // namespace
}  // namespace basalt::models::mistral5
