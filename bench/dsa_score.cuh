#pragma once

#include "kv_page.hpp"
#if defined(__CUDACC__) || defined(__CUDA__)
#include "device.hpp"
#include <cuda_fp8.h>
#include <math_constants.h>
#endif
#include <cmath>
#include <span>
#include <type_traits>

namespace device {
namespace kv_detail {

// Cancellation between signed heads makes a fused multiply-add observable
// even after narrowing the final score to FP32. Round the product first.
#if defined(__CUDACC__) || defined(__CUDA__)
__device__
#endif
inline double add_head(double total, double weight, double dot) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(total, __dmul_rn(weight, dot));
#else
    volatile double product = weight * dot;
    return total + product;
#endif
}

#if defined(__CUDACC__) || defined(__CUDA__)
// One warp per logical row. Reuse the dequantized key across the four
// heads; never materialize a dense key history or a query-by-token matrix.
template<class Head, class Score>
static __global__ void dsa_scores(const std::uint8_t* codes, const std::uint8_t* scales,
                                  const std::uint32_t* table, unsigned physical_pages,
                                  const float* q, const Head* weights, Score* scores,
                                  unsigned first, unsigned count) {
    const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned lane = threadIdx.x % 32;
    if (index >= count) return;
    const unsigned token = first + index;
    const auto physical = table[token / kestrel::kPageTokens];
    if (physical >= physical_pages) {
        if (lane == 0) scores[index] = CUDART_INF_F;
        return;
    }
    const auto page = physical * kestrel::kPageBytes;
    const auto row = token % kestrel::kPageTokens;
    const float scale = reinterpret_cast<const float*>(scales + page)[row];
    bool failed = !(scale > 0.f) || !isfinite(scale);
    double dots[4]{};
    for (unsigned i = lane; i < 128; i += 32) {
        const auto code = codes[page + 128 * row + i];
        const __half value = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
        // Match the FP32 page read before FP64 reference accumulation.
        const float key = __half2float(value) * scale;
        failed |= (code & 127) == 127 || !isfinite(key);
        for (unsigned h = 0; h < 4; ++h) {
            const float query = q[h * 128 + i];
            failed |= !isfinite(query);
            dots[h] += double(query) * key;
        }
    }
    failed = __any_sync(0xffffffffu, failed);
    for (unsigned step = 16; step; step >>= 1)
        for (unsigned h = 0; h < 4; ++h)
            dots[h] += __shfl_down_sync(0xffffffffu, dots[h], step);
    if (lane == 0) {
        double total = 0;
        for (unsigned h = 0; h < 4; ++h) {
            failed |= !isfinite(weights[h]);
            if (dots[h] > 0) total = add_head(total, weights[h], dots[h]);
        }
        const Score score = Score(total / sqrt(512.0));
        scores[index] = failed || !isfinite(score) ? CUDART_INF_F : score;
    }
}
#endif
} // namespace kv_detail

#if defined(__CUDACC__) || defined(__CUDA__)
// Device buffers are disjoint and pinned until the stream completes. As
// for selected attention, the slot owns a unique logical-to-physical map.
// Only the visible prefix is read. q is already quantized and restored by
// the caller. Reject nonfinite scores before publishing any selection.
// Existing callers supply FP32 heads. Replay can preserve the original
// projected weights without changing query, page or score precision.
// Only the FP64 selection pass operates on a tile [first, position].
template<class Head = float, class Score = float>
inline void score_dsa(std::span<const std::uint8_t> pages, std::size_t layer,
                      std::size_t position, std::span<const std::uint32_t> table,
                      std::span<const float> q, std::span<const std::type_identity_t<Head>> weights,
                      std::span<std::type_identity_t<Score>> scores, cudaStream_t stream = nullptr,
                      std::size_t first = 0) {
    static_assert(std::is_same_v<Head, float> || std::is_same_v<Head, double>);
    static_assert(std::is_same_v<Score, float> || std::is_same_v<Score, double>);
    static_assert(kestrel::kVecBytes[2] == 128 && kestrel::kVecBytes[5] == sizeof(float));
    if (layer >= kestrel::kLayers || position >= kestrel::kMaxTokens || first > position ||
        (first && std::is_same_v<Score, float>))
        throw std::out_of_range("invalid DSA score range");
    const auto count = position + 1;
    if (!pages.data() || reinterpret_cast<std::uintptr_t>(pages.data()) % kestrel::kAlign ||
        pages.size() % kestrel::kPageBytes || pages.size() < kestrel::totalPageBytes(count) ||
        pages.size() > kestrel::totalPageBytes(kestrel::kMaxTokens) ||
        !table.data() || table.size() < kestrel::pageCount(count) ||
        !q.data() || q.size() != 4 * 128 || !weights.data() || weights.size() != 4 ||
        !scores.data() || scores.size() != count - first)
        throw std::invalid_argument("invalid DSA score storage");
    const auto loc = kestrel::locate(layer, 0, count);
    constexpr unsigned warps = 4;
    kv_detail::dsa_scores<Head, Score><<<(scores.size() + warps - 1) / warps, warps * 32, 0, stream>>>(
        pages.data() + loc.offsets[2], pages.data() + loc.offsets[5], table.data(),
        unsigned(pages.size() / kestrel::kPageBytes), q.data(), weights.data(),
        scores.data(), unsigned(first), unsigned(scores.size()));
    check(cudaGetLastError());
}
#endif
} // namespace device
