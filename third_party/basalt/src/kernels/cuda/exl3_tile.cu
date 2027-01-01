// Uniform Nano EXL3 prefill. Keep the dequantizer's original-basis FP16
// tile on chip and consume it across the entire expert run before advancing K.
#include "basalt/kernels/exl3_tile.hpp"
#include "basalt/kernels/mma_f16.cuh"
#include "exl3_common.cuh"
#include "exl3_dequant.cuh"

namespace basalt::kernels::exl3_tile {
namespace {

static_assert(kThreads == kDqT && kWidth == kHad && kDqHalfRow == 72);
// The largest up projection needs 80 accumulators plus the trellis
// transform. Park eight FP32 values per thread in a disjoint shared tail
// during the transform, avoiding local-memory spills on SM120.
template<int Rows, bool Up>
constexpr int parked = Rows == kMax && Up ? 8 : 0;
template<int Rows, bool Up>
constexpr size_t shared_bytes = kDqSmem + Rows * kHalf * sizeof(__half) + parked<Rows, Up> * kThreads * sizeof(float);
static_assert(shared_bytes<kMax, true> <= 99 * 1024);

// states4<6, b> has one three-bit step per weight. Use one dynamic
// window endpoint for both warp parities to keep the register footprint
// of the 320-row product down while the 80 FP32 sums are live.
struct TileCodes : DqMul1<6> {
    __device__ __forceinline__ void weights(const uint32_t* tile, int lane, int b,
                                            float (&a)[2], float (&c)[2]) const {
        const uint32_t u = window32<6>(tile, step_end(6, 8 * lane + 4 * b + 3));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            a[i] = mul1((u >> (9 - 6 * i)) & 0xffffu);
            c[i] = mul1((u >> (6 - 6 * i)) & 0xffffu);
        }
    }
};

// Sixteen warps share the 128x64 weight half-tile. A thread carries
// 16 FP32 sums per 64-row strip across every K step.
template<int Rows, bool Up>
struct Consumer {
    const __half* x;
    __half* act;
    const int32_t* tok;
    int start, count;
    float sums[Rows / 64][4][4];

    // Recompute lane offsets at each phase instead of keeping them live
    // across the whole transform and MMA loop.
    __device__ __forceinline__ static int tid() {
        int t;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
        return t;
    }

    // Each lane is its own sole reader. Interleave by thread for
    // conflict-free banks. Restore before the very first MMA of this K tile.
    template<bool Save>
    __device__ __forceinline__ void park() {
        if constexpr (parked<Rows, Up> != 0) {
            auto* tail = reinterpret_cast<volatile float*>(act + Rows * kHalf);
#pragma unroll
            for (int j = 0; j < parked<Rows, Up>; ++j) {
                float& sum = sums[Rows / 64 - 1][j / 4][j % 4];
                if constexpr (Save) tail[j * kThreads + threadIdx.x] = sum;
                else sum = tail[j * kThreads + threadIdx.x];
            }
        }
    }

    // Overlap the input gather with the output-axis Hadamard transform.
    // Zero-fill the last strip without fetching an invalid pair or token.
    __device__ __forceinline__ void prefetch(int k) {
        const int t = tid(), col = (t & 7) * 8;
#pragma unroll 1
        for (int i = 0; i < Rows / 64; ++i) {
            const int r = i * 64 + t / 8;
            const bool valid = r < count;
            const int src = valid ? (Up ? tok[start + r] : start + r) : 0;
            const auto sm = (uint32_t) __cvta_generic_to_shared(act + activation(r, col));
            const auto* from = x + (size_t) src * (Up ? 768 : 4096) + k + col;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                         "r"(sm), "l"(from), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    __device__ __forceinline__ void consume(const __half* w, int half_index) {
        if (half_index == 0) park<false>();
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int t = tid(), warp = t / 32, lane = t % 32;
#pragma unroll 1
        for (int k = 0; k < kHalf; k += 16) {
            uint32_t b[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j)
                mma_f16::ldsm4(b[j], w + b_address(col_base(warp) + j * 16, k, lane));
#pragma unroll
            for (int i = 0; i < Rows / 64; ++i) {
                const int row = row_base(warp, i);
                if (row >= count) break;  // uniform within a warp
                uint32_t a[4];
                mma_f16::ldsm4(a, act + a_address(row, k, lane));
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_f16::mma16816h(sums[i][j], a, b[j / 2][2 * (j % 2)], b[j / 2][2 * (j % 2) + 1]);
            }
        }
    }
};

__device__ __forceinline__ float capped_square(float v, float cap) {
    const float c = __bfloat162float(__float2bfloat16(cap * tanhf(v / cap)));
    return c > 0.f ? c * c : 0.f;
}

template<int Rows, bool Up>
__global__ void __launch_bounds__(kThreads, 1) tile_product(Product p) {
    const int expert = blockIdx.y, ob = blockIdx.x;
    const int start = p.bounds[expert], count = p.bounds[expert + 1] - start;
    if (capacity(count) != Rows) return;
    constexpr int K = Up ? 768 : 4096;
    const auto* blob = static_cast<const uint8_t*>(p.blobs[expert]);
    DqMat m{};
    m.w = reinterpret_cast<const uint32_t*>(blob + (Up ? 0 : p.down_offset));
    m.suh = reinterpret_cast<const __half*>(blob + p.vector_offset) + (Up ? 0 : 768 + 4096);
    m.svh = m.suh + K;
    m.n_in = K;
    extern __shared__ __align__(16) float sm[];
    Consumer<Rows, Up> product{reinterpret_cast<const __half*>(Up ? p.latent : p.hidden),
                               reinterpret_cast<__half*>(sm + kDqSmemF), p.tok, start, count, {}};
#pragma unroll 1
    for (int kb = 0; kb < K / kWidth; ++kb) {
        product.template park<true>();
        exl3_dequant_stage(TileCodes{}, m, kb, ob, sm, &product);
        __syncthreads();  // last MMA readers before reuse of both shared buffers
    }

    const int t = product.tid(), warp = t / 32, lane = t % 32;
#pragma unroll
    for (int i = 0; i < Rows / 64; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = row_base(warp, i) + lane / 4 + 8 * h;
            if (r >= count) continue;
            const int dst = Up ? start + r : p.dst[start + r];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = ob * kWidth + col_base(warp) + j * 8 + (lane % 4) * 2;
                const float a = product.sums[i][j][2 * h], b = product.sums[i][j][2 * h + 1];
                if constexpr (Up) {
                    auto* y = reinterpret_cast<__half2*>(p.hidden + (size_t) dst * 4096 + c);
                    *y = __floats2half2_rn(capped_square(a, p.cap), capped_square(b, p.cap));
                } else {
                    auto* y = reinterpret_cast<float2*>(p.output + (size_t) dst * 768 + c);
                    *y = make_float2(a, b);
                }
            }
        }
    }
}

template<int Rows, bool Up>
bool opt_in() {
    static mma_f16::MmaSmemCache cache;
    return mma_f16::mma_smem_ready(cache, tile_product<Rows, Up>, shared_bytes<Rows, Up>);
}

template<bool Up>
void launch(const Product& p, int experts, bool small, bool large, cudaStream_t st) {
    const dim3 grid((Up ? 4096 : 768) / kWidth, experts);
    if (small) {
        tile_product<kShort, Up><<<grid, kThreads, shared_bytes<kShort, Up>, st>>>(p);
        check("EXL3 short tile product");
    }
    if (large) {
        tile_product<kMax, Up><<<grid, kThreads, shared_bytes<kMax, Up>, st>>>(p);
        check("EXL3 large tile product");
    }
}

}  // namespace

bool ready() {
    return opt_in<kShort, true>() && opt_in<kShort, false>() && opt_in<kMax, true>() && opt_in<kMax, false>();
}

void project(const Product& p, int experts, bool up, bool short_runs, bool long_runs, void* stream) {
    if (up) launch<true>(p, experts, short_runs, long_runs, (cudaStream_t) stream);
    else launch<false>(p, experts, short_runs, long_runs, (cudaStream_t) stream);
}

}  // namespace basalt::kernels::exl3_tile
