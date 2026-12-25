// src/kernels/cuda/bf16_vhead.cu - BF16 verify head: pack a 2-bit proxy from restored
// BF16 rows, score with mx_vhead_score, rescore candidates with the BF16 MMVF reduction.
#include "basalt/kernels/bf16_vhead.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {


__host__ __device__ constexpr int v_xblk(int n_in) { return n_in / 32; }
__host__ __device__ constexpr int v_quads(int n_in) { return n_in / 128; }
__host__ __device__ inline size_t vtiles(int64_t n) { return (size_t) (n / 16); }
__host__ __device__ inline size_t vlevels_bytes(int n_in, int64_t n) {
    return vtiles(n) * (size_t) v_quads(n_in) * 32 * 16;
}

constexpr bool supported_width(int n_in) { return n_in == 2048 || n_in == 3072 || n_in == 4096; }

// One thread per 32-weight group: fit BF16 weights into the 2-bit proxy layout used by mx_vhead_score.
template <int N_IN>
__global__ void bf16_vproxy_pack_kernel(const uint16_t* __restrict__ head, int64_t n, uint32_t* __restrict__ wq,
                                        __half* __restrict__ sc) {
    constexpr int XBLK = v_xblk(N_IN);
    constexpr int VQ = v_quads(N_IN);
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * XBLK) return;
    const int64_t row = i / XBLK;
    const int g = (int) (i % XBLK);
    const uint16_t* src = head + (size_t) row * (size_t) N_IN + (size_t) g * 32;
    float w[32];
#pragma unroll
    for (int l = 0; l < 32; ++l) w[l] = f32_from_bf16(src[l]);
    float sh;
    const __half hs = px::fit_group<true>(w, sh);
    const size_t tile = (size_t) (row >> 4);
    const int rr = (int) (row & 15), gg = rr & 7, hi8 = rr >> 3, quad = g / 4, k = g % 4;
    for (int t = 0; t < 4; ++t) {
        uint32_t word = 0u;
        for (int half = 0; half < 2; ++half)
            for (int bb = 0; bb < 4; ++bb)
                word |= (uint32_t) px::level(w[16 * half + 4 * t + bb], sh) << (8 * bb + 2 * (2 * half + hi8));
        atomicOr(wq + ((tile * VQ + quad) * 32 + gg * 4 + t) * 4 + k, word);
    }
    sc[(((tile * VQ + quad) * 8 + gg) * 4 + k) * 2 + hi8] = hs;
}

__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

// Exact BF16·FP32 row, same pair FMAs and 256-thread reduction as bf16_gemv_fp32_mmvf for n_in 2048/3072/4096.
// Blocks stride over vocabulary rows so decode does not launch one block per row.
template <int N_IN>
__global__ void __launch_bounds__(256) bf16_vrescore_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                            float* __restrict__ y, int n_out, int ncols,
                                                            const float* __restrict__ thr, int64_t ld_y) {
    pdl_wait();
    const int t = threadIdx.x;
    const int npairs = N_IN / 2;
    __shared__ float partials[32];
    for (int col = 0; col < ncols; ++col) {
        const float* xc = x + (size_t) col * (size_t) N_IN;
        const float2* inputs2 = reinterpret_cast<const float2*>(xc);
        float* yc = y + (size_t) col * (size_t) ld_y;
        const float cut = thr[col];
        for (int row = (int) blockIdx.x; row < n_out; row += (int) gridDim.x) {
            if (yc[row] < cut) continue;
            const uint16_t* wr = w + (size_t) row * (size_t) N_IN;
            const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(wr);
            float acc = 0.0f;
            for (int pair = t; pair < npairs; pair += 256) {
                const uint32_t weight = weights2[pair];
                const float2 input = inputs2[pair];
                acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
                acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
            }
            acc = mmvf_warp_sum(acc);
            if (t < 32) partials[t] = 0.0f;
            __syncthreads();
            if ((t & 31) == 0) partials[t / 32] = acc;
            __syncthreads();
            if (t < 32) acc = mmvf_warp_sum(partials[t]);
            if (t == 0) yc[row] = acc;
            __syncthreads();
        }
    }
}

template <int N_IN>
void pack_dispatch(const uint16_t* bf16_rows, int64_t n, void* proxy, cudaStream_t s) {
    cudaMemsetAsync(proxy, 0, vlevels_bytes(N_IN, n), s);
    const int64_t total = n * v_xblk(N_IN);
    bf16_vproxy_pack_kernel<N_IN><<<(unsigned) ((total + 127) / 128), 128, 0, s>>>(
        bf16_rows, n, (uint32_t*) proxy, (__half*) ((char*) proxy + vlevels_bytes(N_IN, n)));
}

int rescore_grid() {
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (sms <= 0) sms = 1;
    return 2 * sms;
}

template <int N_IN>
void rescore_launch(const uint16_t* w, const float* x, float* y, int n_out, int ncols, const float* thr, int64_t ld_y,
                    cudaStream_t s) {
    const int grid = rescore_grid();
    launch_pdl(bf16_vrescore_kernel<N_IN>, dim3((unsigned) grid), dim3(256), 0, s, w, x, y, n_out, ncols, thr, ld_y);
}

void vhead_fail(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void bf16_vproxy_pack(const uint16_t* bf16_rows, int n_in, int64_t n, void* proxy, void* stream) {
    if (!supported_width(n_in) || n <= 0 || n % 16 != 0 || !bf16_rows || !proxy) {
        basalt::log::error("basalt", "bf16_vproxy_pack: unsupported shape (n_in %d, rows %lld)", n_in, (long long) n);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) pack_dispatch<2048>(bf16_rows, n, proxy, s);
    else if (n_in == 3072) pack_dispatch<3072>(bf16_rows, n, proxy, s);
    else pack_dispatch<4096>(bf16_rows, n, proxy, s);
    vhead_fail("bf16_vproxy_pack");
}

void bf16_vhead(const void* proxy, const uint16_t* bf16_weights, const float* x, const void* x_q8_1, float* y, int n_in,
                int n_out, int ncols, void* scratch, void* stream, float depth) {
    if (!bf16_weights || !x) {
        basalt::log::error("basalt", "bf16_vhead: BF16 head weights and FP32 activations are required");
        std::exit(1);
    }
    mx_vhead_score(proxy, x_q8_1, y, n_in, n_out, ncols, scratch, stream, nullptr, 0, depth);
    const int64_t ld = n_out;
    const float* thr = mx_vhead_cutoffs(scratch);
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) rescore_launch<2048>(bf16_weights, x, y, n_out, ncols, thr, ld, s);
    else if (n_in == 3072) rescore_launch<3072>(bf16_weights, x, y, n_out, ncols, thr, ld, s);
    else rescore_launch<4096>(bf16_weights, x, y, n_out, ncols, thr, ld, s);
    vhead_fail("bf16_vhead");
}

}  // namespace basalt::kernels
