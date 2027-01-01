// Fused EXL3 prefill, register-decode path. A warp loads one 16x16 trellis tile
// as a coalesced word run, shuffles each lane its window, and decodes straight
// into the mma A fragment. Activations are the decode path's Hadamard-split
// form. K-split partials reduce through shared memory in warp order. No
// reconstructed weight tile, no atomics.
// The trellis layout, mul1 codebook and tile order follow ExLlamaV3 (MIT).
#include "basalt/kernels/exl3_prefill.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"

#include "exl3_rows_dev.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 128;
constexpr int kWarps = 4;
constexpr int kTileRows = 64;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float relu2_prompt(float v, float cap) {
    const float c = __bfloat162float(__float2bfloat16(cap * tanhf(v / cap)));
    return c > 0.f ? c * c : 0.f;
}

// Load the tile as one or two coalesced 32-word runs. Every lane shuffles the
// same run, then picks the word its own window needs. A per-lane window base
// would make the shuffle return another lane's word once TW exceeds 32.
template<int TW>
__device__ __forceinline__ uint32_t tile_word_shfl(const uint32_t* tile, int lane, int idx) {
    const uint32_t w0 = lane < TW ? __ldg(tile + lane) : 0u;
    uint32_t w1 = 0u;
    if constexpr (TW > 32) w1 = lane + 32 < TW ? __ldg(tile + lane + 32) : 0u;
    const uint32_t got0 = __shfl_sync(0xffffffffu, w0, idx & 31);
    if constexpr (TW > 32) {
        const uint32_t got1 = __shfl_sync(0xffffffffu, w1, idx & 31);
        return idx < 32 ? got0 : got1;
    } else {
        return got0;
    }
}

constexpr int kGridY = 65535;

inline int grid_y(int n) { return n < kGridY ? n : kGridY; }

template<int K2>
__device__ __forceinline__ void decode_tile_frag(const uint32_t* tile, int lane, uint32_t (&a)[4]) {
    constexpr int TW = tile_words<K2, 0>();
    LaneWin<K2, 0> lw(lane);
    uint32_t w[LaneWin<K2, 0>::NW];
#pragma unroll
    for (int j = 0; j < LaneWin<K2, 0>::NW; ++j) w[j] = tile_word_shfl<TW>(tile, lane, lw.idx[j]);
    uint32_t st[8];
    lw.states(w, st);
    tile_frag<K2, 0>(st, a);
}

// x[row] * suh, Hadamard, split to hi/lo. Grid (n_in/128, rows), 128 threads.
__global__ void __launch_bounds__(kHad) prefill_in_kernel(
    const float* x_f32, const __half* x_f16, const int32_t* tok, const unsigned long long* blobs, size_t suh_off,
    const __half* suh, int n_in, int rows, __half* hi, __half* lo, float* inv) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    const int blk = (int) blockIdx.x;
    const int tx = (int) threadIdx.x;
    for (int row = (int) blockIdx.y; row < rows; row += (int) gridDim.y) {
        const int src = tok ? tok[row] : row;
        const int i = blk * kHad + tx;
        float v = 0.f;
        if (x_f16) v = __half2float(x_f16[(size_t) src * n_in + i]);
        else v = x_f32[(size_t) src * n_in + i];
        v *= __half2float(suh[i]);
        v = fwht128(v, sm, tx);
        ActRef a{hi, lo, inv};
        split128(v, smax, a, (size_t) row, n_in, blk, (unsigned) tx);
    }
}

// MoE input: each sorted pair uses its expert's suh.
__global__ void __launch_bounds__(kHad) prefill_in_moe_kernel(
    const float* x_f32, const __half* x_f16, const int32_t* tok, const int32_t* pair_expert,
    const unsigned long long* blobs, size_t suh_off, int n_in, int rows, __half* hi, __half* lo, float* inv) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    const int blk = (int) blockIdx.x;
    const int tx = (int) threadIdx.x;
    for (int row = (int) blockIdx.y; row < rows; row += (int) gridDim.y) {
        const int expert = pair_expert[row];
        const int i = blk * kHad + tx;
        float v = 0.f;
        if (expert >= 0) {
            const int src = tok ? tok[row] : row;
            const __half* scale = (const __half*) ((const uint8_t*) blobs[expert] + suh_off);
            if (x_f16) v = __half2float(x_f16[(size_t) src * n_in + i]);
            else v = x_f32[(size_t) src * n_in + i];
            v *= __half2float(scale[i]);
        }
        // Every row runs the Hadamard so the block's barriers stay matched.
        v = fwht128(v, sm, tx);
        ActRef a{hi, lo, inv};
        split128(v, smax, a, (size_t) row, n_in, blk, (unsigned) tx);
    }
}

// Inner product of one 16-output band. Grid (n_out/16, tiles), 128 threads.
// Warps split the input Hadamard blocks. Each warp decodes its tiles into mma
// fragments and walks the tile's rows in groups of 8, the same fragment order
// as the decode rows kernel, so a row does not depend on its neighbours.
template<int K2>
__global__ void __launch_bounds__(kThreads) prefill_mma_kernel(
    const uint32_t* trellis, const unsigned long long* blobs, size_t mat_off, const Exl3PrefillTile* tiles,
    const int32_t* n_tiles, const __half* hi, const __half* lo, const float* inv, int n_in, int n_out, int dense_rows,
    float* inner) {
    const int band = (int) blockIdx.x;
    if (band * 16 >= n_out) return;
    const int tile_limit = tiles ? *n_tiles : (dense_rows + kTileRows - 1) / kTileRows;
    __shared__ float part[kWarps][kTileRows][16];
    for (int tile_id = (int) blockIdx.y; tile_id < tile_limit; tile_id += (int) gridDim.y) {
    int rows = dense_rows, row0 = 0;
    const uint32_t* wbits = trellis;
    if (tiles) {
        const Exl3PrefillTile tile = tiles[tile_id];
        rows = tile.count;
        row0 = tile.start;
        wbits = (const uint32_t*) ((const uint8_t*) blobs[tile.expert] + mat_off);
    } else {
        row0 = tile_id * kTileRows;
        rows = dense_rows - row0;
        if (rows > kTileRows) rows = kTileRows;
    }
    if (rows <= 0) continue;

    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int nb = n_in / kHad;
    const int b0 = warp * nb / kWarps, b1 = (warp + 1) * nb / kWarps;
    const int kt_n = n_in / 16;
    const uint32_t* band_tiles = wbits + band_words<K2, 0>(band, kt_n);

    for (int g0 = 0; g0 < rows; g0 += 8) {
        const int nc = rows - g0 < 8 ? rows - g0 : 8;
        float rh[4] = {0.f, 0.f, 0.f, 0.f}, rl[4] = {0.f, 0.f, 0.f, 0.f};
        if (b0 < b1) {
            const int eb = gid;
            const int ec0 = 2 * tig, ec1 = ec0 + 1;
            const int row_b = row0 + g0 + min(eb, nc - 1);
            const int row_c0 = row0 + g0 + min(ec0, nc - 1);
            const int row_c1 = row0 + g0 + min(ec1, nc - 1);
            const uint2* xh = (const uint2*) (hi + (size_t) row_b * n_in) + tig;
            const uint2* xl = (const uint2*) (lo + (size_t) row_b * n_in) + tig;
            const float* inv0 = inv + (size_t) row_c0 * nb;
            const float* inv1 = inv + (size_t) row_c1 * nb;
#pragma unroll 1
            for (int b = b0; b < b1; ++b) {
                float dh[4] = {0.f, 0.f, 0.f, 0.f}, dl[4] = {0.f, 0.f, 0.f, 0.f};
                uint2 h[8], l[8];
                uint32_t a[8][4];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t* tile = band_tiles + (size_t) (8 * b + i) * tile_stride<K2, 0>();
                    decode_tile_frag<K2>(tile, lane, a[i]);
                    h[i] = __ldg(xh + 32 * b + 4 * i);
                    l[i] = __ldg(xl + 32 * b + 4 * i);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    mma16816(dh, a[i], h[i].x, h[i].y);
                    mma16816(dl, a[i], l[i].x, l[i].y);
                }
                const float s0 = __ldg(inv0 + b), s1 = __ldg(inv1 + b);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sc = j & 1 ? s1 : s0;
                    rh[j] = fmaf(dh[j], sc, rh[j]);
                    rl[j] = fmaf(dl[j], sc, rl[j]);
                }
            }
        }
        float run[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) run[j] = rh[j] + rl[j];
        const int ec0 = 2 * tig, ec1 = ec0 + 1;
        if (ec0 < nc) {
            part[warp][g0 + ec0][gid] = run[0];
            part[warp][g0 + ec0][gid + 8] = run[2];
        }
        if (ec1 < nc) {
            part[warp][g0 + ec1][gid] = run[1];
            part[warp][g0 + ec1][gid + 8] = run[3];
        }
        if (b0 >= b1) {
            for (int r = g0; r < g0 + nc; ++r) {
                part[warp][r][lane & 15] = 0.f;
            }
        }
    }
    __syncthreads();
    // Fixed warp order, no atomics.
    for (int i = (int) threadIdx.x; i < rows * 16; i += kThreads) {
        const int r = i >> 4, o = i & 15;
        float v = part[0][r][o];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) v += part[w][r][o];
        inner[(size_t) (row0 + r) * n_out + band * 16 + o] = v;
    }
    __syncthreads();
    }
}

__global__ void __launch_bounds__(kHad) prefill_out_kernel(
    const float* inner, const int32_t* dst, const int32_t* pair_expert, const unsigned long long* blobs, size_t svh_off,
    const __half* svh, int n_out, int rows, float* out_f32, __half* out_f16, int out_width, int ld_y, float relu2_cap,
    int scatter) {
    __shared__ float sm[kHad];
    const int blk = (int) blockIdx.x;
    const int tx = (int) threadIdx.x;
    for (int row = (int) blockIdx.y; row < rows; row += (int) gridDim.y) {
        const int i = blk * kHad + tx;
        const bool live = !pair_expert || pair_expert[row] >= 0;
        float v = fwht128(live ? inner[(size_t) row * n_out + i] : 0.f, sm, tx);
        if (!live) continue;
        const __half* scale = svh;
        if (blobs) scale = (const __half*) ((const uint8_t*) blobs[pair_expert[row]] + svh_off);
        v *= __half2float(scale[i]);
        if (relu2_cap > 0.f) v = relu2_prompt(v, relu2_cap);
        if (out_f16) {
            out_f16[(size_t) row * out_width + i] = __float2half(v);
        } else {
            const int out_row = scatter ? dst[row] : row;
            out_f32[(size_t) out_row * ld_y + i] = v;
        }
    }
}

// Device map from sorted pair row to expert, built from the tile plan.
__global__ void prefill_pair_expert_kernel(const Exl3PrefillTile* tiles, const int32_t* n_tiles, int32_t* pair_expert,
                                           int max_rows) {
    const int t = (int) blockIdx.x;
    if (t >= *n_tiles) return;
    const Exl3PrefillTile tile = tiles[t];
    for (int r = (int) threadIdx.x; r < tile.count; r += (int) blockDim.x) {
        const int row = tile.start + r;
        if (row >= 0 && row < max_rows) pair_expert[row] = tile.expert;
    }
}

struct Workspace {
    __half* hi = nullptr;
    __half* lo = nullptr;
    float* inv = nullptr;
    float* inner = nullptr;
    int32_t* pair_expert = nullptr;
    size_t hi_n = 0, inv_n = 0, inner_n = 0, pair_n = 0;
};

Workspace& workspace() {
    static Workspace w;
    return w;
}

void* grow(void* p, size_t& have, size_t need) {
    if (need <= have) return p;
    if (p) {
        cudaDeviceSynchronize();
        cudaFree(p);
    }
    void* n = nullptr;
    if (cudaMalloc(&n, need) != cudaSuccess) {
        basalt::log::error("basalt", "exl3 prefill fused2: cannot allocate %zu bytes", need);
        std::exit(1);
    }
    have = need;
    return n;
}

void ensure_workspace(int rows, int n_in, int n_out) {
    Workspace& w = workspace();
    const size_t halves = (size_t) rows * (size_t) n_in;
    w.hi = (__half*) grow(w.hi, w.hi_n, halves * sizeof(__half) * 2);
    // hi and lo share one allocation: lo follows hi.
    w.lo = w.hi + halves;
    w.inv = (float*) grow(w.inv, w.inv_n, (size_t) rows * (size_t) (n_in / kHad) * sizeof(float));
    w.inner = (float*) grow(w.inner, w.inner_n, (size_t) rows * (size_t) n_out * sizeof(float));
    w.pair_expert = (int32_t*) grow(w.pair_expert, w.pair_n, (size_t) rows * sizeof(int32_t));
}

template<int K2>
void launch_mma(const uint32_t* trellis, const unsigned long long* blobs, size_t mat_off, const Exl3PrefillTile* tiles,
                const int32_t* n_tiles, int grid_y, int n_in, int n_out, int dense_rows, cudaStream_t s) {
    Workspace& w = workspace();
    const dim3 grid((unsigned) (n_out / 16), (unsigned) (grid_y < kGridY ? grid_y : kGridY));
    prefill_mma_kernel<K2><<<grid, kThreads, 0, s>>>(trellis, blobs, mat_off, tiles, n_tiles, w.hi, w.lo, w.inv, n_in,
                                                     n_out, dense_rows, w.inner);
}

void launch_mma_type(int type, const uint32_t* trellis, const unsigned long long* blobs, size_t mat_off,
                     const Exl3PrefillTile* tiles, const int32_t* n_tiles, int grid_y, int n_in, int n_out,
                     int dense_rows, cudaStream_t s) {
    switch (cpu::exl3_k2(type)) {
#define X(K2)                                                                                                          \
    case K2:                                                                                                           \
        launch_mma<K2>(trellis, blobs, mat_off, tiles, n_tiles, grid_y, n_in, n_out, dense_rows, s);                    \
        break;
        X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(10) X(12) X(14) X(16)
#undef X
        default:
            basalt::log::error("basalt", "exl3 prefill fused2: type %d", type);
            std::exit(1);
    }
}

}  // namespace

void exl3_prefill_dense_fused2(int type, int n_in, int n_out, const void* trellis, const void* suh, const void* svh,
                               const uint16_t* x, int rows, float* y, int ld_y, void* stream) {
    if (rows <= 0 || n_in <= 0 || n_out <= 0) return;
    if (!cpu::exl3_supported(type) || n_in % kHad || n_out % kHad) {
        basalt::log::error("basalt", "exl3_prefill_dense_fused2: type %d geometry %d x %d", type, n_in, n_out);
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    ensure_workspace(rows, n_in, n_out);
    Workspace& w = workspace();
    prefill_in_kernel<<<dim3((unsigned) (n_in / kHad), (unsigned) grid_y(rows)), kHad, 0, s>>>(
        nullptr, (const __half*) x, nullptr, nullptr, 0, (const __half*) suh, n_in, rows, w.hi, w.lo, w.inv);
    const int tiles = (rows + kTileRows - 1) / kTileRows;
    launch_mma_type(type, (const uint32_t*) trellis, nullptr, 0, nullptr, nullptr, tiles, n_in, n_out, rows, s);
    prefill_out_kernel<<<dim3((unsigned) (n_out / kHad), (unsigned) grid_y(rows)), kHad, 0, s>>>(
        w.inner, nullptr, nullptr, nullptr, 0, (const __half*) svh, n_out, rows, y, nullptr, ld_y, ld_y, 0.f, 0);
    check("exl3 prefill fused2 dense");
}

void exl3_prefill_moe_fused2(int type, int n_in, int n_out, size_t mat_off, size_t suh_off, size_t svh_off,
                             const unsigned long long* blobs, const Exl3PrefillTile* tiles, const int32_t* n_tiles,
                             int max_tiles, int pair_rows, const float* x_f32, const uint16_t* x_f16, const int32_t* tok,
                             const int32_t* dst, int x_width, float* out_f32, uint16_t* out_f16, int out_width,
                             float relu2_cap, void* stream) {
    exl3_prefill_moe_fused2_timed(type, n_in, n_out, mat_off, suh_off, svh_off, blobs, tiles, n_tiles,
                                  max_tiles, pair_rows, x_f32, x_f16, tok, dst, x_width, out_f32,
                                  out_f16, out_width, relu2_cap, stream, {});
}

void exl3_prefill_moe_fused2_timed(int type, int n_in, int n_out, size_t mat_off, size_t suh_off, size_t svh_off,
                                   const unsigned long long* blobs, const Exl3PrefillTile* tiles, const int32_t* n_tiles,
                                   int max_tiles, int pair_rows, const float* x_f32, const uint16_t* x_f16, const int32_t* tok,
                                   const int32_t* dst, int x_width, float* out_f32, uint16_t* out_f16, int out_width,
                                   float relu2_cap, void* stream, Exl3PrefillTiming timing) {
    if (max_tiles <= 0 || pair_rows <= 0) return;
    if (!cpu::exl3_supported(type) || n_in % kHad || n_out % kHad) {
        basalt::log::error("basalt", "exl3_prefill_moe_fused2: type %d geometry %d x %d", type, n_in, n_out);
        std::exit(1);
    }
    (void) x_width;
    cudaStream_t s = (cudaStream_t) stream;
    const int rows = pair_rows;
    ensure_workspace(rows, n_in, n_out);
    Workspace& w = workspace();
    cudaMemsetAsync(w.pair_expert, 0xff, (size_t) rows * sizeof(int32_t), s);
    prefill_pair_expert_kernel<<<(unsigned) max_tiles, 64, 0, s>>>(tiles, n_tiles, w.pair_expert, rows);
    prefill_in_moe_kernel<<<dim3((unsigned) (n_in / kHad), (unsigned) grid_y(rows)), kHad, 0, s>>>(
        x_f32, (const __half*) x_f16, tok, w.pair_expert, blobs, suh_off, n_in, rows, w.hi, w.lo, w.inv);
    launch_mma_type(type, nullptr, blobs, mat_off, tiles, n_tiles, max_tiles, n_in, n_out, 0, s);
    if (timing.before_output) timing.before_output(timing.context);
    prefill_out_kernel<<<dim3((unsigned) (n_out / kHad), (unsigned) grid_y(rows)), kHad, 0, s>>>(
        w.inner, dst, w.pair_expert, blobs, svh_off, nullptr, n_out, rows, out_f32, (__half*) out_f16, out_width,
        out_width, relu2_cap, dst ? 1 : 0);
    check("exl3 prefill fused2 moe");
}

}  // namespace basalt::kernels
