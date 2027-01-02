// Uniform Nano EXL3 prefill. Keep the dequantizer's original-basis FP16
// tile on chip and consume it across the segment owned by the CTA before advancing K.
#include "basalt/kernels/exl3_tile.hpp"
#include "basalt/kernels/exl3_core.hpp"
#include <stdexcept>
#include "basalt/kernels/mma_f16.cuh"
#include "exl3_common.cuh"
#include "exl3_dequant.cuh"
#include "exl3_up_timing.cuh"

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

// Recompute lane offsets at each phase instead of keeping them live
// across the whole transform and MMA loop.
__device__ __forceinline__ int lane_thread() {
    int t;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return t;
}

// Sixteen warps share the 128x64 weight half-tile. A thread carries
// 16 FP32 sums per 64-row strip across every K step.
template<int Rows, bool Up>
struct Consumer {
    const __half* x;
    __half* act;
    const int32_t* tok;
    int start, count;
    float sums[Rows / 64][4][4];

    __device__ __forceinline__ static int tid() { return lane_thread(); }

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
        const int t = lane_thread(), col = (t & 7) * 8;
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

    template<bool Bucketed>
    __device__ __forceinline__ void step(const __half* w, int k, int t) {
        const int warp = t / 32, lane = t % 32;
        uint32_t b[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = col_base(warp) + j * 16;
            mma_f16::ldsm4(b[j], w + (Bucketed ? pipeline_b_address(n, k, lane) : b_address(n, k, lane)));
        }
#pragma unroll
        for (int i = 0; i < Rows / 64; ++i) {
            const int row = row_base(warp, i);
            if ((!Bucketed || i == Rows / 64 - 1) && row >= count) break;  // uniform within a warp
            uint32_t a[4];
            mma_f16::ldsm4(a, act + a_address(row, k, lane));
#pragma unroll
            for (int j = 0; j < 4; ++j)
                mma_f16::mma16816h(sums[i][j], a, b[j / 2][2 * (j % 2)], b[j / 2][2 * (j % 2) + 1]);
        }
    }

    __device__ __forceinline__ void consume(const __half* w, int half_index) {
        if (half_index == 0) park<false>();
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int t = lane_thread();
#pragma unroll 1
        for (int k = 0; k < kHalf; k += 16) step<false>(w, k, t);
    }
};

__device__ __forceinline__ float capped_square(float v, float cap) {
    const float c = __bfloat162float(__float2bfloat16(cap * tanhf(v / cap)));
    return c > 0.f ? c * c : 0.f;
}

// One 6 KiB panel (8 output bands x 8 input tiles x 24 words).
// Double buffer between registers (this panel's windows) and shared
// memory (the next panel). Keeping two full shared panels would exceed
// SM120's opt-in limit at 320 rows.
constexpr int panel_words = 8 * 8 * tile_words<6, 0>();
constexpr int stage_bytes = 8 * kDqHalfK * sizeof(__half);
template<int Rows>
constexpr size_t pipeline_bytes = kDqSmem + stage_bytes + panel_words * sizeof(uint32_t)
                                + Rows * kHalf * sizeof(__half);
static_assert(pipeline_bytes<kMax> == 98 * 1024);

__device__ __forceinline__ void copy_codes(uint32_t* panel, const DqMat& m, int kb, int nb) {
    const int t = lane_thread();
    if (t < panel_words / 4) {
        constexpr int band = panel_words / 8;
        const auto* src = m.w + band_words<6, 0>(8 * nb + 4 * t / band, m.n_in / 16)
                          + kb * band + 4 * t % band;
        const auto sm = (uint32_t) __cvta_generic_to_shared(panel + 4 * t);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

struct Windows {
    uint32_t u[8];

    __device__ __forceinline__ void read(const uint32_t* panel) {
        const int t = lane_thread();
        const int e = step_end(6, 8 * (t & 31) + 4 * ((t >> 5) & 1) + 3);
        const int hi = (e - 1) >> 5, lo = hi == 0 ? 23 : hi - 1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto* tile = panel + (8 * (t >> 6) + i) * 24;
            u[i] = __funnelshift_r(tile[hi], tile[lo], 32 * (hi + 1) - e);
        }
    }

    __device__ __forceinline__ void transform(float (&v)[8][2][2]) const {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float a = mul1((u[i] >> (9 - 6 * j)) & 0xffffu);
                const float b = mul1((u[i] >> (6 - 6 * j)) & 0xffffu);
                v[i][j][0] = a + b;
                v[i][j][1] = a - b;
            }
        }
        dq_input_butterflies(v, threadIdx.x & 31);
    }
};

// Only permute the FP32 scratch. Keep the logical K for scales and B.
static_assert(kDqColStride == 136 && kDqRowGrp == 17);
template<int H, bool Swizzle>
__device__ __forceinline__ void transpose(float* sm, const float (&v)[8][2][2]) {
    const int t = lane_thread();
    const int row = (t >> 6) * kDqRowGrp +
                    exl3_core::physical_row<Swizzle>(2 * (t & 3), (t >> 2) & 15);
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int col = 16 * k + 8 * j + 2 * (t & 3) + i;
                sm[col * kDqColStride + row] = v[4 * H + k][j][i];
            }
}

// All 16 warps participate in both products. Interleave independent
// instructions of the second output transform with the first four MMA
// steps. Consume the second half in a tight loop to limit live registers.
template<bool Swizzle, int Rows, bool Up>
__device__ __forceinline__ void pipeline_loop(Consumer<Rows, Up>& c, const DqMat& m, float* sm, int nb) {
    constexpr int blocks = (Up ? 768 : 4096) / kWidth;
    auto* w = reinterpret_cast<__half*>(sm + kDqSmemF);
    auto* panel = reinterpret_cast<uint32_t*>(w + 8 * kDqHalfK);
    Windows windows;
    copy_codes(panel, m, 0, nb);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll 1
    for (int kb = 0; kb < blocks; ++kb) {
        // B is free during input FWHT. Park eight sums per lane there
        // during the 320-row transform and restore before writing B.
        constexpr int park = Rows == 320 ? 8 : 0;
        auto* tail = reinterpret_cast<volatile float*>(w);
#pragma unroll
        for (int i = 0; i < park; ++i) tail[i * kThreads + threadIdx.x] = c.sums[0][i / 4][i % 4];
        windows.read(panel);
        c.prefetch(kb * kWidth);
        float v[8][2][2];
        windows.transform(v);
        // Keep linear addresses at 320: 80 live accumulators already
        // compete with the two FWHT halves. Use packed scales in every bucket.
        constexpr bool rotate = Swizzle && Rows < 320;
        transpose<0, rotate>(sm, v);
        __syncthreads();
        if (kb + 1 < blocks) copy_codes(panel, m, kb + 1, nb);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = lane_thread(), col = t / 8, group = t % 8;
            const float* cp = sm + col * kDqColStride + group * kDqRowGrp;
            float x[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) x[r] = cp[exl3_core::physical_row<rotate>(col, r)];

            dq_bfly<16>(x);
            if (h) c.template step<true>(w, 0, t);
#pragma unroll 1
            for (int stage = 1; stage <= 3; ++stage) {
                const int bit = 1 << (stage - 1);
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const float o = __shfl_xor_sync(0xffffffffu, x[r], bit);
                    x[r] = (group & bit) ? o - x[r] : x[r] + o;
                }
                if (h) c.template step<true>(w, 16 * stage, t);
            }
            const float sc = __half2float(m.suh[kb * kWidth + 64 * h + col]);
            __half2 packed[8];
            if constexpr (Swizzle) {
                // Aligned 16-half scale row. Round at the same point as
                // the scalar store, before restoring sums and reusing B.
                const auto* scale = reinterpret_cast<const __half2*>(m.svh + nb * kWidth + 16 * group);
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const float2 s = __half22float2(scale[p]);
                    packed[p] = __floats2half2_rn(x[2 * p] * 0.0078125f * sc * s.x,
                                                  x[2 * p + 1] * 0.0078125f * sc * s.y);
                }
            } else {
#pragma unroll
                for (int r = 0; r < 16; ++r)
                    x[r] = x[r] * 0.0078125f * sc * __half2float(m.svh[nb * kWidth + 16 * group + r]);
            }

            if (!h) {
#pragma unroll
                for (int i = 0; i < park; ++i) c.sums[0][i / 4][i % 4] = tail[i * kThreads + threadIdx.x];
            }
            __syncthreads(); // finish reads of transpose or previous A/B before reuse
            if (!h) transpose<1, rotate>(sm, v);
            else c.prefetch(kb * kWidth + kHalf);
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int dst = pipeline_weight(16 * group + r, col);
                if constexpr (Swizzle)
                    w[dst] = (r & 1) ? __high2half(packed[r / 2]) : __low2half(packed[r / 2]);
                else w[dst] = __float2half(x[r]);
            }
            // A0 was committed before the speculative code copy. Let it
            // stay in flight until A1 is needed. The final K has no lookahead.
            if (!h && kb + 1 < blocks) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        const int t = lane_thread();
#pragma unroll 1
        for (int k = 0; k < 64; k += 16) c.template step<true>(w, k, t);
        __syncthreads();
    }
}

template<bool Cap16 = false, int Rows, bool Up>
__device__ __forceinline__ void store_product(Consumer<Rows, Up>& product, const Product& p, int ob,
                                              int start, int count) {
    const int t = lane_thread(), warp = t / 32, lane = t % 32;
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
                    const float cap = Cap16 ? 16.f : p.cap;
                    *y = __floats2half2_rn(capped_square(a, cap), capped_square(b, cap));
                } else {
                    auto* y = reinterpret_cast<float2*>(p.output + (size_t) dst * 768 + c);
                    *y = make_float2(a, b);
                }
            }
        }
    }
}

template<bool Up>
__device__ __forceinline__ DqMat matrix(const Product& p, int expert) {
    constexpr int K = Up ? 768 : 4096;
    const auto* blob = static_cast<const uint8_t*>(p.blobs[expert]);
    DqMat m{};
    m.w = reinterpret_cast<const uint32_t*>(blob + (Up ? 0 : p.down_offset));
    m.suh = reinterpret_cast<const __half*>(blob + p.vector_offset) + (Up ? 0 : 768 + 4096);
    m.svh = m.suh + K;
    m.n_in = K;
    return m;
}

template<int Rows, bool Up, bool Swizzle = false>
__global__ void __launch_bounds__(kThreads, 1) pipelined_product(Product p, const __grid_constant__ Bucket bucket) {
    const auto segment = bucket.segments[blockIdx.y];
    const int expert = segment.expert, ob = blockIdx.x;
    const int start = segment.start, count = segment.count;
    __shared__ UpClock clock;
    if constexpr (Up) if (p.timing) clock.start();
    extern __shared__ __align__(16) float sm[];
    auto* act = reinterpret_cast<__half*>(sm + (pipeline_bytes<Rows> - Rows * kHalf * sizeof(__half)) / sizeof(float));
    Consumer<Rows, Up> product{reinterpret_cast<const __half*>(Up ? p.latent : p.hidden),
                               act, p.tok, start, count, {}};
    pipeline_loop<Swizzle>(product, matrix<Up>(p, expert), sm, ob);
    if constexpr (Up) if (p.timing) clock.before_store();
    // Preserve the exact quotient for every cap. The common power of
    // two lets the compiler replace each per-element division by a scale.
    if (Up && p.cap == 16.f) store_product<true>(product, p, ob, start, count);
    else store_product(product, p, ob, start, count);
    if constexpr (Up) if (p.timing) clock.finish(p.timing, count);
}

// Each CTA branches once on its own immutable segment. No rounding of
// the actual row count, no cross-CTA communication or shared output rows.
template<int Rows>
__device__ __forceinline__ void wave_segment(const Product& p, Segment s, float* sm) {
    auto* act = reinterpret_cast<__half*>(sm + (pipeline_bytes<Rows> - Rows * kHalf * sizeof(__half)) / sizeof(float));
    Consumer<Rows, false> product{reinterpret_cast<const __half*>(p.hidden), act, p.tok, s.start, s.count, {}};
    pipeline_loop<true>(product, matrix<false>(p, s.expert), sm, blockIdx.x);
    store_product(product, p, blockIdx.x, s.start, s.count);
}

__global__ void __launch_bounds__(kThreads, 1) wave_down(Product p, const __grid_constant__ Bucket bucket) {
    extern __shared__ __align__(16) float sm[];
    const Segment s = bucket.segments[blockIdx.y];
    if (s.count <= 64) wave_segment<64>(p, s, sm);
    else if (s.count <= 128) wave_segment<128>(p, s, sm);
    else if (s.count <= 192) wave_segment<192>(p, s, sm);
    else if (s.count <= 256) wave_segment<256>(p, s, sm);
    else wave_segment<320>(p, s, sm);
}

template<int Rows, bool Up>
__global__ void __launch_bounds__(kThreads, 1) tile_product(Product p) {
    const int expert = blockIdx.y, ob = blockIdx.x;
    const int start = p.bounds[expert], count = p.bounds[expert + 1] - start;
    if (capacity(count) != Rows || count < p.min_rows || count > p.max_rows) return;
    constexpr int K = Up ? 768 : 4096;
    const DqMat m = matrix<Up>(p, expert);
    __shared__ UpClock clock;
    if constexpr (Up) if (p.timing) clock.start();
    extern __shared__ __align__(16) float sm[];
    Consumer<Rows, Up> product{reinterpret_cast<const __half*>(Up ? p.latent : p.hidden),
                               reinterpret_cast<__half*>(sm + kDqSmemF), p.tok, start, count, {}};
#pragma unroll 1
    for (int kb = 0; kb < K / kWidth; ++kb) {
        product.template park<true>();
        exl3_dequant_stage(TileCodes{}, m, kb, ob, sm, &product);
        __syncthreads();  // last MMA readers before reuse of both shared buffers
    }

    if constexpr (Up) if (p.timing) clock.before_store();
    store_product(product, p, ob, start, count);
    if constexpr (Up) if (p.timing) clock.finish(p.timing, count);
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

template<int Rows, bool Up, bool Swizzle>
bool pipeline_opt_in() {
    static mma_f16::MmaSmemCache cache;
    return mma_f16::mma_smem_ready(cache, pipelined_product<Rows, Up, Swizzle>, pipeline_bytes<Rows>);
}

template<int Rows, bool Swizzle>
bool pipeline_available() {
    if (!pipeline_opt_in<Rows, true, Swizzle>() || !pipeline_opt_in<Rows, false, Swizzle>()) return false;
    if constexpr (Rows < kMax) return pipeline_available<Rows + kBucketRows, Swizzle>();
    return true;
}

template<int Rows, bool Up, bool Swizzle>
void dispatch(const Product& p, const Schedule& schedule, cudaStream_t st) {
    for (const auto& b : schedule.buckets[Rows / kBucketRows - 1]) {
        const dim3 grid((Up ? 4096 : 768) / kWidth, b.size);
        pipelined_product<Rows, Up, Swizzle><<<grid, kThreads, pipeline_bytes<Rows>, st>>>(p, b);
        check("EXL3 pipelined product");
        if (exl3_core::observe)
            exl3_core::observe(reinterpret_cast<const void*>(pipelined_product<Rows, Up, Swizzle>),
                               Swizzle, Up, 0, Rows, pipeline_bytes<Rows>);
    }
    if constexpr (Rows < kMax) dispatch<Rows + kBucketRows, Up, Swizzle>(p, schedule, st);
}

template<int Rows = kBucketRows>
void launch_down(const Product& p, const Bucket& page, unsigned mask, cudaStream_t st) {
    const dim3 grid(768 / kWidth, page.size);
    if (mask == (1u << (Rows / kBucketRows - 1))) {
        pipelined_product<Rows, false, true><<<grid, kThreads, pipeline_bytes<Rows>, st>>>(p, page);
        check("EXL3 swizzled down");
        if (exl3_core::observe)
            exl3_core::observe(reinterpret_cast<const void*>(pipelined_product<Rows, false, true>),
                               true, false, 0, Rows, pipeline_bytes<Rows>);
    } else if (mask < (1u << (Rows / kBucketRows))) {
        wave_down<<<grid, kThreads, pipeline_bytes<Rows>, st>>>(p, page);
        check("EXL3 mixed down");
        if (observe_wave)
            observe_wave(reinterpret_cast<const void*>(wave_down), page, grid.x, kThreads, pipeline_bytes<Rows>);
    } else if constexpr (Rows < kMax) launch_down<Rows + kBucketRows>(p, page, mask, st);
}

template<class Kernel>
Resources query(Kernel fn, int shared) {
    int device, threads, active;
    cudaFuncAttributes a{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device) != cudaSuccess ||
        cudaFuncGetAttributes(&a, fn) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, kThreads, shared) != cudaSuccess)
        throw std::runtime_error("EXL3 occupancy query failed");
    return {a.numRegs, (int)a.localSizeBytes, shared, active, threads / 32};
}

template<int Rows, bool Up>
Resources describe(bool pipeline, int count) {
    if (pipeline && count <= Rows) return query(pipelined_product<Rows, Up>, pipeline_bytes<Rows>);
    if constexpr (Rows == kShort || Rows == kMax)
        if (!pipeline && count <= Rows) return query(tile_product<Rows, Up>, shared_bytes<Rows, Up>);
    if constexpr (Rows < kMax) return describe<Rows + kBucketRows, Up>(pipeline, count);
    throw std::runtime_error("invalid EXL3 tile size");
}

}  // namespace

bool pipeline_ready() { return pipeline_available<kBucketRows, false>(); }
bool swizzled_ready() {
    if (!pipeline_available<kBucketRows, true>()) return false;
    // Called before the existing 321-row verification, outside graph capture.
    if (cudaFuncSetAttribute(wave_down, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             pipeline_bytes<kMax>) == cudaSuccess) return true;
    cudaGetLastError();
    return false;  // caller verifies the original pipeline instead
}

void pipeline_project(const Product& p, const Schedule& schedule, bool up, void* stream) {
    if (up) dispatch<kBucketRows, true, false>(p, schedule, (cudaStream_t) stream);
    else dispatch<kBucketRows, false, false>(p, schedule, (cudaStream_t) stream);
}

void swizzled_project(const Product& p, const Schedule& schedule, bool up, void* stream) {
    if (up) dispatch<kBucketRows, true, true>(p, schedule, (cudaStream_t) stream);
    else if (!down_pages(schedule, [&](const Bucket& b, unsigned mask) {
        launch_down(p, b, mask, (cudaStream_t) stream);
    })) dispatch<kBucketRows, false, true>(p, schedule, (cudaStream_t) stream);
}

Resources resources(bool pipeline, bool up, int rows) {
    if (!(pipeline ? pipeline_ready() : ready())) throw std::runtime_error("EXL3 tile unavailable");
    return up ? describe<kBucketRows, true>(pipeline, rows) : describe<kBucketRows, false>(pipeline, rows);
}

bool ready() {
    return opt_in<kShort, true>() && opt_in<kShort, false>() && opt_in<kMax, true>() && opt_in<kMax, false>();
}

void project(const Product& p, int experts, bool up, bool short_runs, bool long_runs, void* stream) {
    if (up) launch<true>(p, experts, short_runs, long_runs, (cudaStream_t) stream);
    else launch<false>(p, experts, short_runs, long_runs, (cudaStream_t) stream);
}

}  // namespace basalt::kernels::exl3_tile
