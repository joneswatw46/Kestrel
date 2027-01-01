// Fused EXL3 trellis prefill: reconstruct a 128x128 weight tile into shared
// memory, then reuse those FP16 fragments across a 32/64-row activation tile.
// The trellis layout, mul1 codebook and tile order follow ExLlamaV3 (MIT).
// The reconstruct math matches the prompt dequantizer so the product stays
// within tolerance of the FP16-GEMM reference.
#include "basalt/kernels/exl3_prefill.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/mma_f16.cuh"
#include "basalt/log.hpp"

#include "exl3_codes.cuh"
#include "exl3_up_timing.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>

namespace basalt::kernels {
namespace {

constexpr int kTileN = 128;
constexpr int kTileK = 128;
constexpr int kTileM = 64;
constexpr int kLd = 136;   // 8-half pad so ldmatrix rows do not share banks
// Peak shared memory is the float reconstruct tile plus the FP16 weight tile.
// After reconstruct, the activation tile reuses the float scratch.
constexpr size_t kPrefillSmem = (size_t) kTileN * kTileK * sizeof(float) + (size_t) kTileN * kLd * sizeof(__half);
static_assert(kPrefillSmem <= 99 * 1024, "prefill kernel shared memory must fit the SM120/SM89 per-block limit");
static_assert(kTileM * kLd * sizeof(__half) <= (size_t) kTileN * kTileK * sizeof(float),
              "the activation tile must fit in the reconstruct scratch");
constexpr int kThreads = 256;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ int exl3_perm(int t) {
    constexpr int kRowOf4[4] = {0, 1, 8, 9};
    const int j = t & 7, g = t >> 3;
    return ((g % 4) * 2 + kRowOf4[j % 4]) * 16 + g / 4 + 8 * (j / 4);
}

__device__ __forceinline__ void hadamard128_unnorm(float* v) {
    for (int len = 1; len < kHad; len <<= 1)
        for (int i = 0; i < kHad; i += len << 1)
            for (int j = i; j < i + len; ++j) {
                const float a = v[j], c = v[j + len];
                v[j] = a + c;
                v[j + len] = a - c;
            }
}

template<int K2>
__device__ void reconstruct_tile(const uint32_t* trellis, const __half* suh, const __half* svh, int n_in, int ob,
                                 int ib, __half* w, float* scratch) {
    const int kt_n = n_in / 16;
    const int t = (int) threadIdx.x;
    // Decode the 8x8 inner tiles of this 128x128 block into scratch[row][col].
    for (int idx = t; idx < 64; idx += (int) blockDim.x) {
        const int nt = idx >> 3, kt = idx & 7;
        const uint32_t* tile = trellis + ((size_t) (ob * 8 + nt) * kt_n + (ib * 8 + kt)) * (size_t) (4 * K2);
        uint16_t st[256];
        // Device-side copy of cpu::exl3_tile_states.
        const int nw = 4 * K2;
        for (int s = 0; s < 256; ++s) {
            const int e = step_end(K2, s), hi = (e - 1) >> 5, lo = (hi + nw - 1) % nw;
            const uint64_t v = ((uint64_t) tile[lo] << 32) | tile[hi];
            st[s] = (uint16_t) (v >> (((hi + 1) << 5) - e));
        }
        for (int s = 0; s < 256; ++s) {
            const int p = exl3_perm(s);
            const int in = p / 16, out = p % 16;
            scratch[(nt * 16 + out) * kTileK + kt * 16 + in] = mul1(st[s]);
        }
    }
    __syncthreads();
    // Input Hadamard on each of the 128 output rows.
    for (int r = t; r < kTileN; r += (int) blockDim.x) hadamard128_unnorm(scratch + r * kTileK);
    __syncthreads();
    // Output Hadamard on each of the 128 input columns, then scale and round.
    for (int c = t; c < kTileK; c += (int) blockDim.x) {
        float col[kTileN];
        for (int r = 0; r < kTileN; ++r) col[r] = scratch[r * kTileK + c];
        hadamard128_unnorm(col);
        const float sk = __half2float(suh[ib * kHad + c]);
        for (int r = 0; r < kTileN; ++r) {
            const float v = col[r] * 0.0078125f * sk * __half2float(svh[ob * kHad + r]);
            w[r * kLd + c] = __float2half(v);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ float relu2_prompt(float v, float cap) {
    const float c = __bfloat162float(__float2bfloat16(cap * tanhf(v / cap)));
    return c > 0.f ? c * c : 0.f;
}

template<int K2>
__global__ void __launch_bounds__(kThreads, 1) prefill_mma_accum_kernel(
    const uint32_t* trellis, const __half* suh, const __half* svh, const unsigned long long* blobs, size_t mat_off,
    size_t suh_off, size_t svh_off, const Exl3PrefillTile* tiles, const int32_t* n_tiles, const float* x_f32,
    const __half* x_f16, const int32_t* tok, const int32_t* dst, int n_in, int n_out, int x_width, float* out_f32,
    __half* out_f16, int out_width, float relu2_cap, int dense_rows, exl3_tile::UpTiming* timing) {
    const int tile_id = (int) blockIdx.y;
    const int ob = (int) blockIdx.x;
    int rows = dense_rows, row0 = 0;
    const uint32_t* wbits = trellis;
    const __half* suh_p = suh;
    const __half* svh_p = svh;
    if (tiles) {
        if (tile_id >= *n_tiles) return;
        const Exl3PrefillTile tile = tiles[tile_id];
        rows = tile.count;
        row0 = tile.start;
        const uint8_t* blob = (const uint8_t*) blobs[tile.expert];
        wbits = (const uint32_t*) (blob + mat_off);
        suh_p = (const __half*) (blob + suh_off);
        svh_p = (const __half*) (blob + svh_off);
    }
    if (rows <= 0 || ob * kTileN >= n_out) return;

    __shared__ exl3_tile::UpClock clock;
    if (timing) clock.start();
    extern __shared__ unsigned char smem[];
    float* scratch = reinterpret_cast<float*>(smem);
    __half* wsm = reinterpret_cast<__half*>(scratch + kTileN * kTileK);
    __half* xsm = reinterpret_cast<__half*>(scratch);

    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int rg = warp >> 1, nh = warp & 1;
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

    const int nkb = n_in / kTileK;
    for (int ib = 0; ib < nkb; ++ib) {
        reconstruct_tile<K2>(wbits, suh_p, svh_p, n_in, ob, ib, wsm, scratch);
        // reconstruct_tile ends in a barrier, so the float scratch is free for activations.
        for (int i = (int) threadIdx.x; i < kTileM * kTileK; i += (int) blockDim.x) {
            const int r = i / kTileK, c = i % kTileK;
            __half h = __float2half(0.f);
            if (r < rows) {
                const int src_row = tok ? tok[row0 + r] : (dense_rows > 0 && !tiles ? r : row0 + r);
                if (x_f16) h = x_f16[(size_t) src_row * x_width + ib * kTileK + c];
                else h = __float2half(x_f32[(size_t) src_row * x_width + ib * kTileK + c]);
            }
            xsm[r * kLd + c] = h;
        }
        __syncthreads();
        if (rg < 4) {
            const int id = lane >> 3, r8 = lane & 7;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                uint32_t a[4], b[4][4];
                mma_f16::ldsm4(a, xsm + (rg * 16 + (id & 1) * 8 + r8) * kLd + kk * 16 + (id >> 1) * 8);
#pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    // K is already contiguous in wsm. Transposing the
                    // 8x8 fragments here would swap output and K.
                    const int at = exl3_tile::fused_b_address(nh * 64 + nb * 16, kk * 16, lane, kLd);
                    mma_f16::ldsm4(b[nb], wsm + at);
                }
#pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    mma_f16::mma16816h(acc[nb * 2], a, b[nb][0], b[nb][1]);
                    mma_f16::mma16816h(acc[nb * 2 + 1], a, b[nb][2], b[nb][3]);
                }
            }
        }
        __syncthreads();
    }

    // All eight warps emit results and reach both clock barriers.
    static_assert(kThreads == 8 * 32 && kTileN == exl3_tile::kWidth);
    if (timing) clock.before_store();
    const int row = rg * 16 + (lane >> 2);
    const int col0 = nh * 64 + (lane & 3) * 2;
    auto emit = [&](int r, int c, float v) {
        if (r >= rows || c >= n_out - ob * kTileN) return;
        if (relu2_cap > 0.f) v = relu2_prompt(v, relu2_cap);
        const int out_row = dst ? dst[row0 + r] : (tiles ? row0 + r : r);
        if (out_f16) out_f16[(size_t) (tiles ? row0 + r : r) * out_width + ob * kTileN + c] = __float2half(v);
        else out_f32[(size_t) out_row * out_width + ob * kTileN + c] = v;
    };
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int c = col0 + nb * 16 + half * 8;
            emit(row, c, acc[nb * 2 + half][0]);
            emit(row, c + 1, acc[nb * 2 + half][1]);
            emit(row + 8, c, acc[nb * 2 + half][2]);
            emit(row + 8, c + 1, acc[nb * 2 + half][3]);
        }
    }
    if (timing) clock.finish(timing, rows);
}

__global__ void prefill_plan_kernel(const int32_t* bounds, int n_expert, Exl3PrefillTile* tiles, int32_t* n_tiles,
                                    int max_tiles) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int n = 0;
    for (int e = 0; e < n_expert; ++e) {
        int at = bounds[e];
        const int end = bounds[e + 1];
        while (at < end && n < max_tiles) {
            const int left = end - at;
            const int count = left >= 64 ? 64 : (left >= 32 ? 32 : left);
            tiles[n++] = {e, at, count};
            at += count;
        }
    }
    *n_tiles = n;
}

template<int K2>
void launch_prefill(const uint32_t* trellis, const __half* suh, const __half* svh, const unsigned long long* blobs,
                    size_t mat_off, size_t suh_off, size_t svh_off, const Exl3PrefillTile* tiles, const int32_t* n_tiles,
                    int max_tiles, const float* x_f32, const uint16_t* x_f16, const int32_t* tok, const int32_t* dst,
                    int n_in, int n_out, int x_width, float* out_f32, uint16_t* out_f16, int out_width, float relu2_cap,
                    int dense_rows, cudaStream_t s, exl3_tile::UpTiming* timing) {
    const int gy = tiles ? max_tiles : (dense_rows + kTileM - 1) / kTileM;
    if (gy <= 0 || n_out <= 0) return;
    const dim3 grid((unsigned) ((n_out + kTileN - 1) / kTileN), (unsigned) gy);
    const size_t smem = kPrefillSmem;
    if (cudaFuncSetAttribute(prefill_mma_accum_kernel<K2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) !=
        cudaSuccess) {
        basalt::log::error("basalt", "exl3 prefill: cannot raise dynamic shared memory to %zu bytes", smem);
        std::exit(1);
    }
    prefill_mma_accum_kernel<K2><<<grid, kThreads, smem, s>>>(
        trellis, suh, svh, blobs, mat_off, suh_off, svh_off, tiles, n_tiles, x_f32, (const __half*) x_f16, tok, dst,
        n_in, n_out, x_width, out_f32, (__half*) out_f16, out_width, relu2_cap, dense_rows, timing);
}

void launch_prefill_type(int type, const uint32_t* trellis, const __half* suh, const __half* svh,
                         const unsigned long long* blobs, size_t mat_off, size_t suh_off, size_t svh_off,
                         const Exl3PrefillTile* tiles, const int32_t* n_tiles, int max_tiles, const float* x_f32,
                         const uint16_t* x_f16, const int32_t* tok, const int32_t* dst, int n_in, int n_out,
                         int x_width, float* out_f32, uint16_t* out_f16, int out_width, float relu2_cap, int dense_rows,
                         cudaStream_t s, exl3_tile::UpTiming* timing = nullptr) {
    switch (cpu::exl3_k2(type)) {
#define X(K2)                                                                                                          \
    case K2:                                                                                                           \
        launch_prefill<K2>(trellis, suh, svh, blobs, mat_off, suh_off, svh_off, tiles, n_tiles, max_tiles, x_f32,       \
                           x_f16, tok, dst, n_in, n_out, x_width, out_f32, out_f16, out_width, relu2_cap, dense_rows,  \
                           s, timing);                                                                                 \
        break;
        X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(10) X(12) X(14) X(16)
#undef X
        default:
            basalt::log::error("basalt", "exl3 prefill: type %d", type);
            std::exit(1);
    }
    check("exl3 prefill");
}

}  // namespace

void exl3_prefill_plan(const int32_t* bounds, int n_expert, Exl3PrefillTile* tiles, int32_t* n_tiles, int max_tiles,
                       void* stream) {
    if (n_expert <= 0 || max_tiles <= 0) return;
    prefill_plan_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n_expert, tiles, n_tiles, max_tiles);
    check("exl3 prefill plan");
}

static bool prefill_legacy_smem() {
    const char* env = std::getenv("KESTREL_EXL3_PREFILL");
    return env && std::strcmp(env, "fused") == 0;
}

void exl3_prefill_dense(int type, int n_in, int n_out, const void* trellis, const void* suh, const void* svh,
                        const uint16_t* x, int rows, float* y, int ld_y, void* stream) {
    if (!prefill_legacy_smem()) {
        exl3_prefill_dense_fused2(type, n_in, n_out, trellis, suh, svh, x, rows, y, ld_y, stream);
        return;
    }
    if (rows <= 0 || n_in <= 0 || n_out <= 0) return;
    if (!cpu::exl3_supported(type) || n_in % kHad || n_out % kHad) {
        basalt::log::error("basalt", "exl3_prefill_dense: type %d geometry %d x %d", type, n_in, n_out);
        std::exit(1);
    }
    // Dense rows are launched as 64-row tiles on grid.y.
    for (int r0 = 0; r0 < rows; r0 += kTileM) {
        const int nr = rows - r0 < kTileM ? rows - r0 : kTileM;
        launch_prefill_type(type, (const uint32_t*) trellis, (const __half*) suh, (const __half*) svh, nullptr, 0, 0, 0,
                            nullptr, nullptr, 0, nullptr, x + (size_t) r0 * n_in, nullptr, nullptr, n_in, n_out, n_in,
                            y + (size_t) r0 * ld_y, nullptr, ld_y, 0.f, nr, (cudaStream_t) stream);
    }
}

void exl3_prefill_moe(int type, int n_in, int n_out, size_t mat_off, size_t suh_off, size_t svh_off,
                      const unsigned long long* blobs, const Exl3PrefillTile* tiles, const int32_t* n_tiles,
                      int max_tiles, int pair_rows, const float* x_f32, const uint16_t* x_f16, const int32_t* tok,
                      const int32_t* dst, int x_width, float* out_f32, uint16_t* out_f16, int out_width, float relu2_cap,
                      void* stream) {
    exl3_prefill_moe_timed(type, n_in, n_out, mat_off, suh_off, svh_off, blobs, tiles, n_tiles,
                           max_tiles, pair_rows, x_f32, x_f16, tok, dst, x_width, out_f32,
                           out_f16, out_width, relu2_cap, stream, {});
}

void exl3_prefill_moe_timed(int type, int n_in, int n_out, size_t mat_off, size_t suh_off, size_t svh_off,
                            const unsigned long long* blobs, const Exl3PrefillTile* tiles, const int32_t* n_tiles,
                            int max_tiles, int pair_rows, const float* x_f32, const uint16_t* x_f16, const int32_t* tok,
                            const int32_t* dst, int x_width, float* out_f32, uint16_t* out_f16, int out_width, float relu2_cap,
                            void* stream, Exl3PrefillTiming timing) {
    if (!prefill_legacy_smem()) {
        exl3_prefill_moe_fused2_timed(type, n_in, n_out, mat_off, suh_off, svh_off, blobs, tiles, n_tiles, max_tiles, pair_rows,
                                      x_f32, x_f16, tok, dst, x_width, out_f32, out_f16, out_width,
                                      relu2_cap, stream, timing);
        return;
    }
    (void) pair_rows;
    if (max_tiles <= 0) return;
    if (!cpu::exl3_supported(type) || n_in % kHad || n_out % kHad) {
        basalt::log::error("basalt", "exl3_prefill_moe: type %d geometry %d x %d", type, n_in, n_out);
        std::exit(1);
    }
    launch_prefill_type(type, nullptr, nullptr, nullptr, blobs, mat_off, suh_off, svh_off, tiles, n_tiles, max_tiles,
                        x_f32, x_f16, tok, dst, n_in, n_out, x_width, out_f32, out_f16, out_width, relu2_cap, 0,
                        (cudaStream_t) stream, timing.fused);
}

}  // namespace basalt::kernels
