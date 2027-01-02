// src/kernels/cuda/exl3_gateless_v8.cuh - v8 mixed-width gateless EXL3 (mul1) device-descriptor kernels & Mul1LaneWin.
// Ported from abliter8-ai/basalt (MIT) onto Nest-LLM / Basalt's exl3_rows_dev.cuh primitives.
#pragma once

#include "exl3_rows_dev.cuh"

#include <cuda_bf16.h>

namespace basalt::kernels {
namespace {

__global__ void __launch_bounds__(kHad) exl3_in_gateless_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                        const int32_t* __restrict__ grp_start,
                                                                        const int32_t* __restrict__ n_groups,
                                                                        const int32_t* __restrict__ ent_tok,
                                                                        const int32_t* __restrict__ ent_dst,
                                                                        const int32_t* __restrict__ ent_expert_ids,
                                                                        const Exl3GatelessDesc* __restrict__ descs,
                                                                        const float* __restrict__ x, ActRef xa,
                                                                        int n_in, int n_out, long long cap) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    pdl_launch_dependents();
    const int e = (int) blockIdx.y, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int ex = ent_expert_ids[ent_dst[e]];
    if (ex < 0) return;
    const int i = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const __half* suh = (const __half*) (grp_ptr[g] + (size_t) descs[ex].vec_off);
    const float v = fwht128(x[(size_t) ent_tok[e] * n_in + i] * __half2float(suh[i]), sm, (int) threadIdx.x);
    split128(v, smax, xa, (size_t) e, n_in, (int) blockIdx.x, threadIdx.x);
}

__global__ void __launch_bounds__(kHad) exl3_mid_gateless_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                         const int32_t* __restrict__ grp_start,
                                                                         const int32_t* __restrict__ n_groups,
                                                                         const int32_t* __restrict__ ent_dst,
                                                                         const int32_t* __restrict__ ent_expert_ids,
                                                                         const Exl3GatelessDesc* __restrict__ descs,
                                                                         const float* __restrict__ up, ActRef down,
                                                                         int n_in, int n_out, long long cap,
                                                                         float cap_relu) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    pdl_launch_dependents();
    pdl_wait();
    const int e = (int) blockIdx.y, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int ex = ent_expert_ids[ent_dst[e]];
    if (ex < 0) return;
    const int i = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const __half* vec = (const __half*) (grp_ptr[g] + (size_t) descs[ex].vec_off);
    const float u = fwht128(up[(size_t) e * n_out + i], sm, (int) threadIdx.x) * __half2float(vec[n_in + i]);
    const float y = cap_relu > 0.f ? cap_relu * tanhf(u / cap_relu) : u;
    const float c = __bfloat162float(__float2bfloat16(y));
    const float h = c > 0.f ? c * c : 0.f;
    const float v = fwht128(h * __half2float(vec[n_in + n_out + i]), sm, (int) threadIdx.x);
    split128(v, smax, down, (size_t) e, n_out, (int) blockIdx.x, threadIdx.x);
}

__global__ void __launch_bounds__(kHad) exl3_out_gateless_v8_dev_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                         const int32_t* __restrict__ grp_start,
                                                                         const int32_t* __restrict__ n_groups,
                                                                         const int32_t* __restrict__ ent_dst,
                                                                         const int32_t* __restrict__ ent_expert_ids,
                                                                         const Exl3GatelessDesc* __restrict__ descs,
                                                                         const float* __restrict__ down,
                                                                         float* __restrict__ out, int n_in, int n_out) {
    __shared__ float sm[kHad];
    pdl_wait();
    const int e = (int) blockIdx.y, g = group_of(grp_start, *n_groups, e);
    if (g < 0) return;
    const int ex = ent_expert_ids[ent_dst[e]];
    if (ex < 0) return;
    const int i = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const __half* vec = (const __half*) (grp_ptr[g] + (size_t) descs[ex].vec_off);
    const __half* svh = vec + n_in + 2 * n_out;
    out[(size_t) ent_dst[e] * n_in + i] = fwht128(down[(size_t) e * n_in + i], sm, (int) threadIdx.x) * __half2float(svh[i]);
}

template<int KIND>
struct Mul1LaneWin {
    static constexpr int NW = KIND == 1 ? 2 : (KIND == 2 ? 4 : 6);
    int idx[NW];
    int sh[KIND == 1 ? 1 : 2];
    int off[8];
    __device__ __forceinline__ Mul1LaneWin(int lane, int k2) {
        const int W = 4 * k2;
        const int e0 = 4 * lane * k2;
        int end[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) end[i] = step_end(k2, i);
        if constexpr (KIND == 1) {
            const int e = e0 + end[7];
            const int hi = (e - 1) >> 5;
            idx[0] = hi;
            idx[1] = hi == 0 ? W - 1 : hi - 1;
            sh[0] = ((hi + 1) << 5) - e;
#pragma unroll
            for (int i = 0; i < 8; ++i) off[i] = end[7] - end[i];
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int e = e0 + end[4 * g + 3];
                const int hi = (e - 1) >> 5;
                const int m1 = hi == 0 ? W - 1 : hi - 1;
                sh[g] = ((hi + 1) << 5) - e;
                if constexpr (KIND == 2) {
                    idx[2 * g] = hi;
                    idx[2 * g + 1] = m1;
                } else {
                    idx[3 * g] = hi;
                    idx[3 * g + 1] = m1;
                    idx[3 * g + 2] = m1 == 0 ? W - 1 : m1 - 1;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) off[4 * g + i] = end[4 * g + 3] - end[4 * g + i];
            }
        }
    }
    __device__ __forceinline__ void states(const uint32_t (&w)[NW], uint32_t (&st)[8]) const {
        if constexpr (KIND == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
#pragma unroll
            for (int i = 0; i < 8; ++i) st[i] = (v >> off[i]) & 0xffffu;
        } else if constexpr (KIND == 2) {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint32_t v = __funnelshift_r(w[2 * g], w[2 * g + 1], sh[g]);
#pragma unroll
                for (int i = 0; i < 4; ++i) st[4 * g + i] = (v >> off[4 * g + i]) & 0xffffu;
            }
        } else {
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const uint64_t x = ((uint64_t) w[3 * g + 1] << 32) | w[3 * g];
                const uint64_t hi_w = sh[g] == 0 ? 0ull : ((uint64_t) w[3 * g + 2] << (64 - sh[g]));
                const uint64_t v = (x >> sh[g]) | hi_w;
#pragma unroll
                for (int i = 0; i < 4; ++i) st[4 * g + i] = (uint32_t) (v >> off[4 * g + i]) & 0xffffu;
            }
        }
    }
};

// KIND 0 is the fixed K2=6 rows variant. Keep the v8 MMA and warp reduction verbatim.
template<>
struct Mul1LaneWin<0> : exl3_core::TwoWordWindow {
    int idx[NW];
    __device__ __forceinline__ Mul1LaneWin(int lane, int) : exl3_core::TwoWordWindow(lane) {
        idx[0] = hi;
        idx[1] = hi ? hi - 1 : 23;
    }
};

template<int KIND, bool NARROW>
__device__ __forceinline__ void band_rows_mul1_dyn(const uint32_t* __restrict__ tiles, int k2, int b0, int b1,
                                                   const ActRef& x, size_t row0, int nc, int n_in, float (*part)[16],
                                                   int lane) {
    using LW = Mul1LaneWin<KIND>;
    const LW lw(lane, k2);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad, W = 4 * k2;
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * (size_t) W;
        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
        if constexpr (KIND == 3) {
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const uint32_t* __restrict__ th = tb + (size_t) (4 * half) * (size_t) W;
                uint32_t w[4][LW::NW];
                uint2 h[4], l[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(th + (size_t) i * (size_t) W + lw.idx[j]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    h[i] = __ldg(xh + 32 * b + 16 * half + 4 * i);
                    if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 16 * half + 4 * i);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t st[8], a[4];
                    lw.states(w[i], st);
                    tile_frag<0, 0>(st, a);
                    mma16816(dh, a, h[i].x, h[i].y);
                    if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
                }
            }
        } else {
            uint32_t w[8][LW::NW];
            uint2 h[8], l[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w[i][j] = __ldg(tb + (size_t) i * (size_t) W + lw.idx[j]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                h[i] = __ldg(xh + 32 * b + 4 * i);
                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t st[8], a[4];
                lw.states(w[i], st);
                tile_frag<0, 0>(st, a);
                mma16816(dh, a, h[i].x, h[i].y);
                if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
        }
    }
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
    if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
}

template<int KIND, int NWARP>
__device__ __forceinline__ void band_entries_mul1_dyn(const uint32_t* __restrict__ tiles, int k2, const ActRef& x,
                                                      size_t row0, int nc, int n_in, float* __restrict__ out,
                                                      int n_out, int band, float (*part)[8][16], bool more) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    if (nc <= 4)
        band_rows_mul1_dyn<KIND, true>(tiles, k2, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in,
                                       part[warp], lane);
    else
        band_rows_mul1_dyn<KIND, false>(tiles, k2, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in,
                                        part[warp], lane);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    if (more) __syncthreads();
}

struct Mul1V8DevArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* ent_dst;
    const int32_t* ent_expert_ids;
    const Exl3GatelessDesc* descs;
    ActRef x;
    float* out;
    int n_in, n_out;
    int is_down;
};

template<int NWARP, bool Fixed = false, bool Down = false>
__global__ void __launch_bounds__(32 * NWARP, NWARP == 4 ? 8 : (NWARP == 5 ? 6 : 4)) exl3_mul1_rows_v8_dev_kernel(
    Mul1V8DevArgs a) {
    __shared__ float part[NWARP][8][16];
    if constexpr (Fixed) {
        a.n_in = Down ? 4096 : 768;
        a.n_out = Down ? 768 : 4096;
    }
    const int band = (int) blockIdx.x, kt_n = a.n_in / 16;
    pdl_launch_dependents();
    const int ng0 = *a.n_groups;
    if ((int) blockIdx.y < ng0) {
        const int e0 = a.grp_start[blockIdx.y];
        if (e0 < a.grp_start[blockIdx.y + 1]) {
            const int ex0 = a.ent_expert_ids[a.ent_dst[e0]];
            if (ex0 >= 0) {
                const int k2_0 = Fixed ? 6 : (a.is_down ? a.descs[ex0].down_k2 : a.descs[ex0].up_k2);
                const size_t moff0 = Fixed ? (Down ? exl3_core::matrix_bytes : 0) : (a.is_down ? a.descs[ex0].down_off : 0);
                const char* t0 = (const char*) (a.grp_ptr[blockIdx.y] + moff0) +
                                 (size_t) band * (size_t) kt_n * (size_t) (4 * k2_0) * sizeof(uint32_t);
                for (int o = 128 * threadIdx.x; o < kt_n * (4 * k2_0) * 4; o += 128 * blockDim.x)
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(t0 + o));
            }
        }
    }
    pdl_wait();
    const int ng = *a.n_groups;
    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const int k2 = Fixed ? 6 : (a.is_down ? a.descs[ex].down_k2 : a.descs[ex].up_k2);
        const size_t moff = Fixed ? (Down ? exl3_core::matrix_bytes : 0) : (a.is_down ? a.descs[ex].down_off : 0);
        const uint32_t* tiles = (const uint32_t*) (a.grp_ptr[g] + moff) + (size_t) band * (size_t) kt_n * (size_t) (4 * k2);
        const bool more_groups = g + (int) gridDim.y < ng;
        if constexpr (Fixed) {
            for (int e = e0; e < e1; e += 8)
                band_entries_mul1_dyn<0, NWARP>(tiles, 6, a.x, (size_t) e, min(8, e1 - e), a.n_in,
                                                a.out + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else if (k2 <= 4) {
            for (int e = e0; e < e1; e += 8)
                band_entries_mul1_dyn<1, NWARP>(tiles, k2, a.x, (size_t) e, min(8, e1 - e), a.n_in,
                                                a.out + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else if (k2 <= 10) {
            for (int e = e0; e < e1; e += 8)
                band_entries_mul1_dyn<2, NWARP>(tiles, k2, a.x, (size_t) e, min(8, e1 - e), a.n_in,
                                                a.out + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        } else {
            for (int e = e0; e < e1; e += 8)
                band_entries_mul1_dyn<3, NWARP>(tiles, k2, a.x, (size_t) e, min(8, e1 - e), a.n_in,
                                                a.out + (size_t) e * a.n_out, a.n_out, band, part,
                                                e + 8 < e1 || more_groups);
        }
    }
}

__device__ __forceinline__ uint4 exl3_ld_cs_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    return *p;
#endif
}

template<int KIND>
__device__ __forceinline__ void exl3_states_smem(const uint32_t* sm_tile, const Mul1LaneWin<KIND>& lw,
                                                 uint32_t (&st)[8]) {
    uint32_t w[Mul1LaneWin<KIND>::NW];
#pragma unroll
    for (int j = 0; j < Mul1LaneWin<KIND>::NW; ++j) w[j] = sm_tile[lw.idx[j]];
    lw.states(w, st);
}

// Evaluate Hadamard blocks [b_abs0, b_abs0 + b_count) using tiles preloaded in SMEM starting at sm_blocks
// (where block b_abs0 starts at sm_blocks[b_rel0 * 8 * 4 * k2]).
template<int KIND, bool NARROW, bool DIRECT_OUT>
__device__ __forceinline__ void exl3_smem_band_eval(
    const uint32_t* __restrict__ sm_blocks, int k2, int b_rel0, int b_count, int b_abs0, const ActRef& x,
    size_t row0, int nc, int n_in, float* __restrict__ out, int n_out, int band, float (*part)[16], int lane) {
    using LW = Mul1LaneWin<KIND>;
    const LW lw(lane, k2);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad, W = 4 * k2;
    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    const size_t xrow = (row0 + min(eb, nc - 1)) * (size_t) n_in;
    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
    const uint2* __restrict__ xl = (const uint2*) (x.lo + xrow) + tig;
    const float* __restrict__ inv0 = x.inv + (row0 + min(ec0, nc - 1)) * (size_t) nb;
    const float* __restrict__ inv1 = x.inv + (row0 + min(ec1, nc - 1)) * (size_t) nb;
    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
    for (int bi = 0; bi < b_count; ++bi) {
        const int b = b_abs0 + bi;
        const uint32_t* __restrict__ tb = sm_blocks + (size_t) (8 * (b_rel0 + bi)) * (size_t) W;
        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
        uint2 h[8], l[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            h[i] = __ldg(xh + 32 * b + 4 * i);
            if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t st[8], a[4];
            exl3_states_smem<KIND>(tb + (size_t) i * (size_t) W, lw, st);
            tile_frag<0, 0>(st, a);
            mma16816(dh, a, h[i].x, h[i].y);
            if constexpr (!NARROW) mma16816(dl, a, l[i].x, l[i].y);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
        }
    }
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
    if (NARROW && tig >= 2) return;
    if constexpr (DIRECT_OUT) {
        if (ec0 < nc) {
            out[(size_t) ec0 * n_out + 16 * band + gid] = run[0];
            out[(size_t) ec0 * n_out + 16 * band + gid + 8] = run[2];
        }
        if (ec1 < nc) {
            out[(size_t) ec1 * n_out + 16 * band + gid] = run[1];
            out[(size_t) ec1 * n_out + 16 * band + gid + 8] = run[3];
        }
    } else {
        if (ec0 < nc) {
            part[ec0][gid] = run[0];
            part[ec0][gid + 8] = run[2];
        }
        if (ec1 < nc) {
            part[ec1][gid] = run[1];
            part[ec1][gid + 8] = run[3];
        }
    }
}

// Coalesced SMEM-uint4 per-warp Hadamard-block kernel (1 warp = 1 band, no cross-warp K split).
// Supports k2 in 2..16 via [WPB][128] uint4s (8 KiB total SMEM at WPB=4). Ideal for narrow-K UP at low active groups.
template<int V> struct Exl3IntTag { static constexpr int value = V; };
template<bool V> struct Exl3BoolTag { static constexpr bool value = V; };

template<int WPB, int MIN_BLKS>
__global__ void __launch_bounds__(32 * WPB, MIN_BLKS) exl3_up_warpblock_smem_kernel(Mul1V8DevArgs a) {
    __shared__ uint4 sm4[WPB][128];
    pdl_launch_dependents();
    pdl_wait();
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int band = (int) blockIdx.x * WPB + warp;
    if (16 * band >= a.n_out) return;
    const int kt_n = a.n_in / 16, nb = a.n_in / kHad;
    const int ng = *a.n_groups;
    uint32_t* my_sm = reinterpret_cast<uint32_t*>(sm4[warp]);

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3GatelessDesc& d = a.descs[ex];
        const int k2 = a.is_down ? (int) d.down_k2 : (int) d.up_k2;
        const size_t moff = a.is_down ? (size_t) d.down_off : (size_t) 0;
        const int blk_u4 = 8 * k2;
        const uint4* base4 = reinterpret_cast<const uint4*>(
            (const uint32_t*) (a.grp_ptr[g] + moff) + (size_t) band * (size_t) kt_n * (size_t) (4 * k2));
        for (int e = e0; e < e1; e += 8) {
            const int nc = min(8, e1 - e);
            float* out_e = a.out + (size_t) e * a.n_out;
            auto run_e = [&](auto tag_k, auto tag_n) {
                constexpr int KIND = decltype(tag_k)::value;
                constexpr bool NARROW = decltype(tag_n)::value;
                using LW = Mul1LaneWin<KIND>;
                const LW lw(lane, k2);
                const int gid = lane >> 2, tig = lane & 3, W = 4 * k2;
                const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
                const size_t xrow = ((size_t) e + min(eb, nc - 1)) * (size_t) a.n_in;
                const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? a.x.lo : a.x.hi) + xrow) + tig;
                const uint2* __restrict__ xl = (const uint2*) (a.x.lo + xrow) + tig;
                const float* __restrict__ inv0 = a.x.inv + ((size_t) e + min(ec0, nc - 1)) * (size_t) nb;
                const float* __restrict__ inv1 = a.x.inv + ((size_t) e + min(ec1, nc - 1)) * (size_t) nb;
                float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
                for (int b = 0; b < nb; ++b) {
                    const uint4* bsrc = base4 + (size_t) b * (size_t) blk_u4;
                    for (int idx = lane; idx < blk_u4; idx += 32) sm4[warp][idx] = exl3_ld_cs_u4(bsrc + idx);
                    __syncwarp();
                    const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
                    float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
                    uint2 h[8], l[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        h[i] = __ldg(xh + 32 * b + 4 * i);
                        if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        uint32_t st[8], a4[4];
                        exl3_states_smem<KIND>(my_sm + (size_t) i * (size_t) W, lw, st);
                        tile_frag<0, 0>(st, a4);
                        mma16816(dh, a4, h[i].x, h[i].y);
                        if constexpr (!NARROW) mma16816(dl, a4, l[i].x, l[i].y);
                    }
                    __syncwarp();
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
                        if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
                    }
                }
                float run[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
                if (NARROW && tig >= 2) return;
                if (ec0 < nc) {
                    out_e[(size_t) ec0 * a.n_out + 16 * band + gid] = run[0];
                    out_e[(size_t) ec0 * a.n_out + 16 * band + gid + 8] = run[2];
                }
                if (ec1 < nc) {
                    out_e[(size_t) ec1 * a.n_out + 16 * band + gid] = run[1];
                    out_e[(size_t) ec1 * a.n_out + 16 * band + gid + 8] = run[3];
                }
            };
            if (k2 <= 4) {
                if (nc <= 4) run_e(Exl3IntTag<1>{}, Exl3BoolTag<true>{});
                else run_e(Exl3IntTag<1>{}, Exl3BoolTag<false>{});
            } else if (k2 <= 10) {
                if (nc <= 4) run_e(Exl3IntTag<2>{}, Exl3BoolTag<true>{});
                else run_e(Exl3IntTag<2>{}, Exl3BoolTag<false>{});
            } else {
                if (nc <= 4) run_e(Exl3IntTag<3>{}, Exl3BoolTag<true>{});
                else run_e(Exl3IntTag<3>{}, Exl3BoolTag<false>{});
            }
        }
    }
}

// Cooperative full-band SMEM-uint4 kernel for narrow-K UP (nb = 6, WPB = BW warps = BW bands).
// Loads all BW consecutive bands in a single coalesced uint4 sweep (<= 24 KiB dynamic SMEM at BW=4, k2<=8).
// For k2 > 8, falls back to chunked 3-block rounds inside the same 24 KiB SMEM budget.
template<int BW, int MIN_BLKS>
__global__ void __launch_bounds__(32 * BW, MIN_BLKS) exl3_up_fullband_smem_kernel(Mul1V8DevArgs a) {
    extern __shared__ uint4 sm4[];
    uint32_t* sm32 = reinterpret_cast<uint32_t*>(sm4);
    pdl_launch_dependents();
    pdl_wait();
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int band0 = (int) blockIdx.x * BW;
    const int kt_n = a.n_in / 16, nb = a.n_in / kHad;
    const int ng = *a.n_groups;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3GatelessDesc& d = a.descs[ex];
        const int k2 = (int) d.up_k2;
        const int band = band0 + warp;
        if (k2 <= 8 && a.n_in == 768) {
            const size_t band_u4 = (size_t) kt_n * (size_t) k2;
            const size_t tot_u4 = (size_t) BW * band_u4;
            const uint4* src4 = reinterpret_cast<const uint4*>(
                (const uint32_t*) (a.grp_ptr[g]) + (size_t) band0 * (size_t) kt_n * (size_t) (4 * k2));
            for (size_t idx = tid; idx < tot_u4; idx += 32 * BW) sm4[idx] = exl3_ld_cs_u4(src4 + idx);
            __syncthreads();
            const uint32_t* band_sm = sm32 + (size_t) warp * band_u4 * 4;
            for (int e = e0; e < e1; e += 8) {
                const int nc = min(8, e1 - e);
                float* out_e = a.out + (size_t) e * a.n_out;
                if (k2 <= 4) {
                    if (nc <= 4) exl3_smem_band_eval<1, true, true>(band_sm, k2, 0, nb, 0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, nullptr, lane);
                    else exl3_smem_band_eval<1, false, true>(band_sm, k2, 0, nb, 0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, nullptr, lane);
                } else {
                    if (nc <= 4) exl3_smem_band_eval<2, true, true>(band_sm, k2, 0, nb, 0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, nullptr, lane);
                    else exl3_smem_band_eval<2, false, true>(band_sm, k2, 0, nb, 0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, nullptr, lane);
                }
            }
            if (g + (int) gridDim.y < ng) __syncthreads();
        } else {
            // Safe 1-block-per-warp streaming for k2 > 8 (8*k2 <= 128 uint4s -> 8 KiB for 4 warps).
            const int blk_u4 = 8 * k2;
            const uint4* base4 = reinterpret_cast<const uint4*>(
                (const uint32_t*) (a.grp_ptr[g]) + (size_t) band * (size_t) kt_n * (size_t) (4 * k2));
            uint4* my_sm4 = sm4 + (size_t) warp * 128;
            uint32_t* my_sm = reinterpret_cast<uint32_t*>(my_sm4);
            for (int e = e0; e < e1; e += 8) {
                const int nc = min(8, e1 - e);
                float* out_e = a.out + (size_t) e * a.n_out;
                const int kind_tag = k2 <= 10 ? 2 : 3;
                auto run_e = [&](auto tag_k, auto tag_n) {
                    constexpr int KIND = decltype(tag_k)::value;
                    constexpr bool NARROW = decltype(tag_n)::value;
                    using LW = Mul1LaneWin<KIND>;
                    const LW lw(lane, k2);
                    const int gid = lane >> 2, tig = lane & 3, W = 4 * k2;
                    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
                    const size_t xrow = ((size_t) e + min(eb, nc - 1)) * (size_t) a.n_in;
                    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? a.x.lo : a.x.hi) + xrow) + tig;
                    const uint2* __restrict__ xl = (const uint2*) (a.x.lo + xrow) + tig;
                    const float* __restrict__ inv0 = a.x.inv + ((size_t) e + min(ec0, nc - 1)) * (size_t) nb;
                    const float* __restrict__ inv1 = a.x.inv + ((size_t) e + min(ec1, nc - 1)) * (size_t) nb;
                    float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
                    for (int b = 0; b < nb; ++b) {
                        const uint4* bsrc = base4 + (size_t) b * (size_t) blk_u4;
                        for (int idx = lane; idx < blk_u4; idx += 32) my_sm4[idx] = exl3_ld_cs_u4(bsrc + idx);
                        __syncwarp();
                        const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
                        float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
                        uint2 h[8], l[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            h[i] = __ldg(xh + 32 * b + 4 * i);
                            if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
                        }
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            uint32_t st[8], a4[4];
                            exl3_states_smem<KIND>(my_sm + (size_t) i * (size_t) W, lw, st);
                            tile_frag<0, 0>(st, a4);
                            mma16816(dh, a4, h[i].x, h[i].y);
                            if constexpr (!NARROW) mma16816(dl, a4, l[i].x, l[i].y);
                        }
                        __syncwarp();
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, rh[j]);
                            if constexpr (!NARROW) rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, rl[j]);
                        }
                    }
                    float run[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
                    if (NARROW && tig >= 2) return;
                    if (ec0 < nc) {
                        out_e[(size_t) ec0 * a.n_out + 16 * band + gid] = run[0];
                        out_e[(size_t) ec0 * a.n_out + 16 * band + gid + 8] = run[2];
                    }
                    if (ec1 < nc) {
                        out_e[(size_t) ec1 * a.n_out + 16 * band + gid] = run[1];
                        out_e[(size_t) ec1 * a.n_out + 16 * band + gid + 8] = run[3];
                    }
                };
                if (kind_tag == 2) {
                    if (nc <= 4) run_e(Exl3IntTag<2>{}, Exl3BoolTag<true>{});
                    else run_e(Exl3IntTag<2>{}, Exl3BoolTag<false>{});
                } else {
                    if (nc <= 4) run_e(Exl3IntTag<3>{}, Exl3BoolTag<true>{});
                    else run_e(Exl3IntTag<3>{}, Exl3BoolTag<false>{});
                }
            }
            if (g + (int) gridDim.y < ng) __syncthreads();
        }
    }
}

// Cooperative full/chunked SMEM-uint4 CTA kernel for wide-K DOWN (nb = 32, WPB = 8 -> 1 band/CTA).
// Loads all 32 Hadamard blocks in 1 coalesced sweep (<= 32 KiB SMEM) for k2 <= 8, or 2x16-block chunks for k2 > 8.
template<int WPB, int MIN_BLKS>
__global__ void __launch_bounds__(32 * WPB, MIN_BLKS) exl3_down_smem_kernel(Mul1V8DevArgs a) {
    extern __shared__ uint4 sm4[];
    __shared__ float part[WPB][8][16];
    uint32_t* sm32 = reinterpret_cast<uint32_t*>(sm4);
    pdl_launch_dependents();
    pdl_wait();
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int band = (int) blockIdx.x;
    const int kt_n = a.n_in / 16, nb = a.n_in / kHad;
    const int ng = *a.n_groups;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = a.grp_start[g], e1 = a.grp_start[g + 1];
        if (e0 >= e1) continue;
        const int ex = a.ent_expert_ids[a.ent_dst[e0]];
        if (ex < 0) continue;
        const Exl3GatelessDesc& d = a.descs[ex];
        const int k2 = (int) d.down_k2;
        const int W = 4 * k2;
        const uint4* base4 = reinterpret_cast<const uint4*>(
            (const uint32_t*) (a.grp_ptr[g] + d.down_off) + (size_t) band * (size_t) kt_n * (size_t) W);
        if (k2 <= 8 && nb == 32) {
            constexpr int W_PER = 32 / WPB;
            const size_t chunk_u4 = (size_t) 32 * 8 * (size_t) k2;
            for (size_t idx = tid; idx < chunk_u4; idx += 32 * WPB) sm4[idx] = exl3_ld_cs_u4(base4 + idx);
            __syncthreads();
            for (int e = e0; e < e1; e += 8) {
                const int nc = min(8, e1 - e);
                float* out_e = a.out + (size_t) e * a.n_out;
                const int b0 = warp * W_PER;
                if (k2 <= 4) {
                    if (nc <= 4) exl3_smem_band_eval<1, true, false>(sm32, k2, b0, W_PER, b0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, part[warp], lane);
                    else exl3_smem_band_eval<1, false, false>(sm32, k2, b0, W_PER, b0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, part[warp], lane);
                } else {
                    if (nc <= 4) exl3_smem_band_eval<2, true, false>(sm32, k2, b0, W_PER, b0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, part[warp], lane);
                    else exl3_smem_band_eval<2, false, false>(sm32, k2, b0, W_PER, b0, a.x, (size_t) e, nc, a.n_in, out_e, a.n_out, band, part[warp], lane);
                }
                __syncthreads();
                if (tid < 16 * nc) {
                    const int c = tid >> 4, o = tid & 15;
                    float v = part[0][c][o];
#pragma unroll
                    for (int w = 1; w < WPB; ++w) v += part[w][c][o];
                    out_e[(size_t) c * a.n_out + 16 * band + o] = v;
                }
                if (e + 8 < e1) __syncthreads();
            }
            if (g + (int) gridDim.y < ng) __syncthreads();
        } else {
            // 16-block chunked path (fits k2 <= 16 inside 32 KiB SMEM).
            constexpr int CH = 16;
            constexpr int W_PER = CH / WPB;
            const size_t chunk_u4 = (size_t) CH * 8 * (size_t) k2;
            for (int e = e0; e < e1; e += 8) {
                const int nc = min(8, e1 - e);
                float* out_e = a.out + (size_t) e * a.n_out;
                float acc_rh[4] = {0.f, 0.f, 0.f, 0.f}, acc_rl[4] = {0.f, 0.f, 0.f, 0.f};
                auto eval_chunk = [&](auto tag_k, auto tag_n) {
                    constexpr int KIND = decltype(tag_k)::value;
                    constexpr bool NARROW = decltype(tag_n)::value;
                    using LW = Mul1LaneWin<KIND>;
                    const LW lw(lane, k2);
                    const int gid = lane >> 2, tig = lane & 3;
                    const int eb = NARROW ? (gid & 3) : gid, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
                    const size_t xrow = ((size_t) e + min(eb, nc - 1)) * (size_t) a.n_in;
                    const uint2* __restrict__ xh = (const uint2*) ((NARROW && gid >= 4 ? a.x.lo : a.x.hi) + xrow) + tig;
                    const uint2* __restrict__ xl = (const uint2*) (a.x.lo + xrow) + tig;
                    const float* __restrict__ inv0 = a.x.inv + ((size_t) e + min(ec0, nc - 1)) * (size_t) nb;
                    const float* __restrict__ inv1 = a.x.inv + ((size_t) e + min(ec1, nc - 1)) * (size_t) nb;
                    for (int bc = 0; bc < nb; bc += CH) {
                        const uint4* csrc = base4 + (size_t) bc * 8 * (size_t) k2;
                        for (size_t idx = tid; idx < chunk_u4; idx += 32 * WPB) sm4[idx] = exl3_ld_cs_u4(csrc + idx);
                        __syncthreads();
                        const int b0_rel = warp * W_PER;
                        for (int bi = 0; bi < W_PER; ++bi) {
                            const int b = bc + b0_rel + bi;
                            const uint32_t* tb = sm32 + (size_t) (8 * (b0_rel + bi)) * (size_t) W;
                            const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
                            float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
                            uint2 h[8], l[8];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                h[i] = __ldg(xh + 32 * b + 4 * i);
                                if constexpr (!NARROW) l[i] = __ldg(xl + 32 * b + 4 * i);
                            }
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                uint32_t st[8], a4[4];
                                exl3_states_smem<KIND>(tb + (size_t) i * (size_t) W, lw, st);
                                tile_frag<0, 0>(st, a4);
                                mma16816(dh, a4, h[i].x, h[i].y);
                                if constexpr (!NARROW) mma16816(dl, a4, l[i].x, l[i].y);
                            }
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                acc_rh[j] = fmaf(dh[j], j & 1 ? s1 : s0, acc_rh[j]);
                                if constexpr (!NARROW) acc_rl[j] = fmaf(dl[j], j & 1 ? s1 : s0, acc_rl[j]);
                            }
                        }
                        if (bc + CH < nb) __syncthreads();
                    }
                    float run[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        run[j] = acc_rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, acc_rh[j], 2) : acc_rl[j]);
                    if (!(NARROW && tig >= 2)) {
                        if (ec0 < nc) {
                            part[warp][ec0][gid] = run[0];
                            part[warp][ec0][gid + 8] = run[2];
                        }
                        if (ec1 < nc) {
                            part[warp][ec1][gid] = run[1];
                            part[warp][ec1][gid + 8] = run[3];
                        }
                    }
                };
                if (k2 <= 4) {
                    if (nc <= 4) eval_chunk(Exl3IntTag<1>{}, Exl3BoolTag<true>{});
                    else eval_chunk(Exl3IntTag<1>{}, Exl3BoolTag<false>{});
                } else if (k2 <= 10) {
                    if (nc <= 4) eval_chunk(Exl3IntTag<2>{}, Exl3BoolTag<true>{});
                    else eval_chunk(Exl3IntTag<2>{}, Exl3BoolTag<false>{});
                } else {
                    if (nc <= 4) eval_chunk(Exl3IntTag<3>{}, Exl3BoolTag<true>{});
                    else eval_chunk(Exl3IntTag<3>{}, Exl3BoolTag<false>{});
                }
                __syncthreads();
                if (tid < 16 * nc) {
                    const int c = tid >> 4, o = tid & 15;
                    float v = part[0][c][o];
#pragma unroll
                    for (int w = 1; w < WPB; ++w) v += part[w][c][o];
                    out_e[(size_t) c * a.n_out + 16 * band + o] = v;
                }
                if (e + 8 < e1 || g + (int) gridDim.y < ng) __syncthreads();
            }
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
