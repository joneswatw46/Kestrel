// Native official MXFP4 experts with FP32 activations. Pack / Basalt decode
// keeps native_expert_grouped's q8_1 path. Weights stay MXFP4. The kernels
// batch every token of a grouped expert and vectorize the 32-wide MXFP4 dots.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float mxfp4_scale_half(uint8_t e) {
    const uint32_t bits = e < 2 ? (uint32_t)0x00200000 << e : (uint32_t)(e - 1) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float mxfp4_kvalue(int code) {
    // ggml kvalues_mxfp4: magnitude from the low 3 bits, sign from bit 3.
    // Codes 8..14 are 0,-1,-2,-3,-4,-6,-8; only code 15 is -12.
    const int c = code & 15;
    const int mag_i = c & 7;
    const float mag = mag_i == 0 ? 0.f : mag_i == 1 ? 1.f : mag_i == 2 ? 2.f : mag_i == 3 ? 3.f
                                      : mag_i == 4 ? 4.f : mag_i == 5 ? 6.f : mag_i == 6 ? 8.f
                                                                                         : 12.f;
    return (c & 8) ? -mag : mag;
}

__device__ __forceinline__ float mxfp4_row_at(const uint8_t* row, int i) {
    const int b = i >> 5;
    const int j = i & 31;
    const uint8_t* blk = row + (size_t)b * 17;
    const float d = mxfp4_scale_half(blk[0]);
    const uint8_t packed = blk[1 + (j & 15)];
    const int code = (j < 16) ? (packed & 0x0f) : (packed >> 4);
    return d * mxfp4_kvalue(code);
}

__device__ __forceinline__ float mxfp4_colmajor_down_at(const uint8_t* down, int n_embd, int row, int col) {
    const int cg = col >> 5;
    const int m = col & 31;
    const uint8_t* g = down + (size_t)cg * (size_t)n_embd * 17u;
    const float d = mxfp4_scale_half(g[row]);
    const uint8_t* cols = g + n_embd;
    const int ch = row >> 6;
    const int k = row & 63;
    const uint8_t packed = cols[(size_t)m * (size_t)(n_embd >> 1) + (size_t)ch * 32u + (size_t)(k & 31)];
    const int code = (k < 32) ? (packed & 0x0f) : (packed >> 4);
    return d * mxfp4_kvalue(code);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float relu2_cap(float u, float cap) {
    const float r = u <= 0.f ? 0.f : fmaxf(cap * tanhf(u / cap), 0.f);
    return r * r;
}

__device__ __forceinline__ void load_f32(const float* src, float* dst, int n) {
    if ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0) {
        const int n4 = n >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dst);
        for (int i = (int)threadIdx.x; i < n4; i += (int)blockDim.x) d4[i] = s4[i];
        for (int i = (n4 << 2) + (int)threadIdx.x; i < n; i += (int)blockDim.x) dst[i] = src[i];
        return;
    }
    for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x) dst[i] = src[i];
}

// One block owns a tile of up-rows of one expert group. Tokens of that expert
// reuse the same MXFP4 rows; activations stay FP32 in shared memory.
__global__ void __launch_bounds__(256) native_expert_fp32_up_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const float* __restrict__ lat, int n_embd,
    int n_ff, int up_row, float* __restrict__ w1) {
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31, nwarps = (int)blockDim.x >> 5;
    const int g = (int)blockIdx.x;
    if (g >= *n_groups) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int row = (int)blockIdx.y * nwarps + warp;
    extern __shared__ float sm_x[];
    for (int e = e0; e < e1; ++e) {
        const float* x = lat + (size_t)ent_tok[e] * (size_t)n_embd;
        load_f32(x, sm_x, n_embd);
        __syncthreads();
        if (row < n_ff) {
            const uint8_t* wrow = blob + (size_t)row * (size_t)up_row;
            float acc = 0.f;
            for (int i = lane; i < n_embd; i += 32) acc += mxfp4_row_at(wrow, i) * sm_x[i];
            acc = warp_sum(acc);
            if (lane == 0) w1[(size_t)e * (size_t)n_ff + (size_t)row] = acc;
        }
        __syncthreads();
    }
}

__global__ void native_expert_fp32_relu2_kernel(const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                               int n_ff, float cap, const float* __restrict__ w1, float* __restrict__ act) {
    const int n = grp_start[*n_groups] * n_ff;
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += (int)(gridDim.x * blockDim.x))
        act[i] = relu2_cap(w1[i], cap);
}

__global__ void __launch_bounds__(256) native_expert_fp32_down_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst, const float* __restrict__ act, int n_embd,
    int n_ff, int down_off, int down_row, bool colmajor, float* __restrict__ out) {
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31, nwarps = (int)blockDim.x >> 5;
    const int g = (int)blockIdx.x;
    if (g >= *n_groups) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint8_t* down = blob + down_off;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int row = (int)blockIdx.y * nwarps + warp;
    extern __shared__ float sm_h[];
    for (int e = e0; e < e1; ++e) {
        const float* h = act + (size_t)e * (size_t)n_ff;
        load_f32(h, sm_h, n_ff);
        __syncthreads();
        if (row < n_embd) {
            float acc = 0.f;
            if (colmajor) {
                for (int c = lane; c < n_ff; c += 32) acc += mxfp4_colmajor_down_at(down, n_embd, row, c) * sm_h[c];
            } else {
                const uint8_t* wrow = down + (size_t)row * (size_t)down_row;
                for (int c = lane; c < n_ff; c += 32) acc += mxfp4_row_at(wrow, c) * sm_h[c];
            }
            acc = warp_sum(acc);
            if (lane == 0) out[(size_t)ent_dst[e] * (size_t)n_embd + (size_t)row] = acc;
        }
        __syncthreads();
    }
}

}  // namespace

void native_expert_grouped_fp32(const basalt::kernels::NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* lat,
                                void* scratch, float* out, void* stream) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!lat || !scratch || !out) throw std::runtime_error("mistral5 native_expert_grouped_fp32: null buffer");
    if (L.gu_type != 39 || L.up_type != 39 || L.d_type != 39)
        throw std::runtime_error("mistral5 native_expert_grouped_fp32: MXFP4 experts only");
    if (L.n_embd % 32 != 0 || L.n_ff % 32 != 0)
        throw std::runtime_error("mistral5 native_expert_grouped_fp32: n_embd/n_ff");
    if (L.down_sectors)
        throw std::runtime_error("mistral5 native_expert_grouped_fp32: sector W_down is not on the native FP32 path");
    const size_t f = (size_t)cap_entries * (size_t)L.n_ff * sizeof(float);
    const size_t fa = (f + 255) & ~(size_t)255;
    float* act = static_cast<float*>(scratch);
    float* w1 = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + 2 * fa);
    const cudaStream_t st = (cudaStream_t)stream;
    const int gx = (int)(cap_groups < 1 ? 1 : cap_groups);
    const int up_tiles = (int)((L.n_ff + 7) / 8);
    const int down_tiles = (int)((L.n_embd + 7) / 8);
    native_expert_fp32_up_kernel<<<dim3((unsigned)gx, (unsigned)up_tiles), 256, (size_t)L.n_embd * sizeof(float), st>>>(
        grp_ptr, grp_start, n_groups, ent_tok, lat, (int)L.n_embd, (int)L.n_ff, (int)L.up_row, w1);
    check("native_expert_fp32_up");
    const int nrelu = (int)((cap_entries * L.n_ff + 255) / 256);
    native_expert_fp32_relu2_kernel<<<nrelu, 256, 0, st>>>(grp_start, n_groups, (int)L.n_ff,
                                                          L.relu2_cap > 0.f ? L.relu2_cap : 16.f, w1, act);
    check("native_expert_fp32_relu2");
    native_expert_fp32_down_kernel<<<dim3((unsigned)gx, (unsigned)down_tiles), 256, (size_t)L.n_ff * sizeof(float), st>>>(
        grp_ptr, grp_start, n_groups, ent_dst, act, (int)L.n_embd, (int)L.n_ff, (int)L.down_off, (int)L.d_row,
        L.colmajor_down, out);
    check("native_expert_fp32_down");
}

}  // namespace basalt::models::mistral5
