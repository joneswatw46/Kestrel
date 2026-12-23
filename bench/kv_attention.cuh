#pragma once

#include "kv_page.hpp"
#if defined(__CUDACC__) || defined(__CUDA__)
#include "device.hpp"
#include "kv_scratch.hpp"
#include "native_warp.cuh"
#include "text.cuh"
#include <cuda_fp8.h>
#include <cmath>
#include <span>
#endif

namespace device::kv_detail {
// The first logical page can map to the last physical page. Clear every
// addressable bit, even for a short prefix or an odd number of pages.
#if defined(__CUDACC__) || defined(__CUDA__)
__host__ __device__
#endif
constexpr unsigned mapped_row_words(unsigned physical_pages) {
    return (physical_pages * kestrel::kPageTokens + 31) / 32;
}
} // namespace device::kv_detail

#if defined(__CUDACC__) || defined(__CUDA__)
namespace device {

static_assert(std::extent_v<decltype(ShortKvScratch::context)> == text::query_width);
static_assert(std::extent_v<decltype(ShortKvScratch::valid)> == text::query_heads);
static_assert(std::extent_v<decltype(SelectedKvScratch::rows)> == text::top_k);

namespace kv_detail {
// Map the supplied ranking once for all query heads. Preserve its order.
// A duplicate entry (including a physical alias) would change softmax mass.
static __global__ void map_selected(const std::uint32_t* selected, unsigned count,
                                    const std::uint32_t* table, unsigned physical_pages,
                                    unsigned position, SelectedKvScratch* tmp) {
    static_assert(kestrel::kMaxTokens % kestrel::kPageTokens == 0);
    __shared__ unsigned seen[(kestrel::kMaxTokens + 31) / 32];
    const unsigned words = mapped_row_words(physical_pages);
    for (unsigned j = threadIdx.x; j < words; j += blockDim.x) seen[j] = 0;
    __syncthreads();
    bool failed = false;
    for (unsigned j = threadIdx.x; j < count; j += blockDim.x) {
        const auto token = selected[j];
        if (token > position) {
            failed = true;
            continue;
        }
        const auto page = table[token / kestrel::kPageTokens];
        if (page >= physical_pages) {
            failed = true;
            continue;
        }
        const unsigned row = page * kestrel::kPageTokens + token % kestrel::kPageTokens;
        const unsigned mask = 1u << (row % 32);
        failed |= (atomicOr(seen + row / 32, mask) & mask) != 0;
        tmp->rows[j] = row;
    }
    const int bad = __syncthreads_or(failed);
    if (threadIdx.x == 0) tmp->valid = !bad;
}

struct PagedVector {
    const std::uint8_t* first;
    const std::uint8_t* scales;

    __device__ void pair(int t, int i, double& lo, double& hi, bool& failed) const {
        const auto page = (t / kestrel::kPageTokens) * kestrel::kPageBytes;
        const auto row = t % kestrel::kPageTokens;
        const auto* codes = first + page + row * text::head_dim;
        const float scale = reinterpret_cast<const float*>(scales + page)[row];
        const __half a = __nv_cvt_fp8_to_halfraw(codes[i], __NV_E4M3);
        const __half b = __nv_cvt_fp8_to_halfraw(codes[i + 128], __NV_E4M3);
        lo = __half2float(a) * scale;
        hi = __half2float(b) * scale;
        failed |= !(scale > 0.f) || !isfinite(scale) || !isfinite(lo) || !isfinite(hi)
                  || (codes[i] & 127) == 127 || (codes[i + 128] & 127) == 127;
    }
};

// Same accumulation order and output rounding as text::attend<double>.
// The dense specialization needs no indexer or position table.
template<bool Indexed, bool WarpQK = false>
static __global__ void short_context(PagedVector keys, PagedVector values,
                                     const double* query, int count, ShortKvScratch* tmp,
                                     const SelectedKvScratch* selected) {
    __shared__ double scores[text::top_k];
    const int h = blockIdx.x, i = threadIdx.x;
    if constexpr (Indexed) {
        if (!selected->valid) {
            if (i == 0) tmp->valid[h] = 0;
            return;
        }
    }
    const int o = h * text::head_dim + i;
    bool failed = false;
    double maximum = -CUDART_INF_F;
    if constexpr (WarpQK) {
        static_assert(!Indexed);
        // Four independent key rows per CTA. No block barrier inside a
        // variable-length loop. Empty warps contribute minus infinity.
        __shared__ double maxima[4];
        const int warp = i / 32, lane = i % 32;
        for (int t = warp; t < count; t += 4) {
            double terms[4];
            #pragma unroll
            for (int bank = 0; bank < 4; ++bank) {
                const int j = lane + 32 * bank, q = h * text::head_dim + j;
                double a, b;
                keys.pair(t, j, a, b, failed);
                terms[bank] = query[q] * a + query[q + 128] * b;
            }
            const double score = sm120_native::warp_dot(terms) * rsqrtf(float(text::head_dim));
            if (!lane) {
                failed |= !isfinite(score);
                scores[t] = score;
                maximum = maximum > score ? maximum : score;
            }
        }
        if (!lane) maxima[warp] = maximum;
        __syncthreads();
        maximum = maxima[0];
        #pragma unroll
        for (int j = 1; j < 4; ++j)
            maximum = maximum > maxima[j] ? maximum : maxima[j];
        // Evaluate exp once per score. Keep the serial value and denominator
        // additions below in their original causal order.
        for (int t = i; t < count; t += 128)
            scores[t] = exp(scores[t] - maximum);
    } else {
        for (int t = 0; t < count; ++t) {
            double a, b;
            keys.pair(Indexed ? selected->rows[t] : t, i, a, b, failed);
            double score = text::sum(query[o] * a + query[o + 128] * b)
                           * rsqrtf(float(text::head_dim));
            failed |= !isfinite(score);
            if (i == 0) scores[t] = score;
            maximum = maximum > score ? maximum : score;
        }
    }
    __syncthreads();
    double lo = 0, hi = 0, total = 0;
    for (int t = 0; t < count; ++t) {
        const double weight = WarpQK ? scores[t] : exp(scores[t] - maximum);
        double a, b;
        values.pair(Indexed ? selected->rows[t] : t, i, a, b, failed);
        lo += weight * a;
        hi += weight * b;
        total += weight;
    }
    const float x = float(lo / total), y = float(hi / total);
    tmp->context[o] = x;
    tmp->context[o + 128] = y;
    const int bad = __syncthreads_or(failed || !isfinite(x) || !isfinite(y));
    if (i == 0) tmp->valid[h] = !bad;
}

static __global__ void publish_context(const ShortKvScratch* tmp, double* out, int* accepted) {
    const unsigned i = threadIdx.x;
    const int bad = __syncthreads_or(i < text::query_heads && !tmp->valid[i]);
    if (!bad)
        for (unsigned j = i; j < text::query_width; j += blockDim.x)
            out[j] = tmp->context[j];
    if (i == 0) *accepted = !bad;
}
} // namespace kv_detail

// Pinned, contiguous logical pages in KvSlot order. count includes the
// current row and may not exceed the populated prefix. All device buffers
// are disjoint. Consume out only after stream completion and accepted=1.
inline void attend_short_kv(std::span<const std::uint8_t> pages, std::size_t layer,
                            std::size_t count, std::span<const double> query,
                            std::span<double> out, ShortKvScratch* tmp, int* accepted,
                            cudaStream_t stream = nullptr, bool warp_qk = false) {
    static_assert(text::head_dim == 256 && kestrel::kVecBytes[0] == text::head_dim &&
                  kestrel::kVecBytes[1] == text::head_dim);
    if (!count || count > text::top_k || layer >= kestrel::kLayers)
        throw std::out_of_range("short attention outside dense prefix");
    if (!pages.data() || reinterpret_cast<std::uintptr_t>(pages.data()) % kestrel::kAlign ||
        pages.size() % kestrel::kPageBytes || pages.size() < kestrel::totalPageBytes(count) ||
        !query.data() || query.size() != text::query_width ||
        !out.data() || out.size() != text::query_width || !tmp || !accepted)
        throw std::invalid_argument("invalid short KV storage");
    const auto loc = kestrel::locate(layer, 0, count);
    auto plane = [&](int p) {
        return kv_detail::PagedVector{pages.data() + loc.offsets[p],
                                      pages.data() + loc.offsets[p + 3]};
    };
    if (warp_qk)
        kv_detail::short_context<false,true><<<text::query_heads, 128, 0, stream>>>(
            plane(0), plane(1), query.data(), int(count), tmp, nullptr);
    else
        kv_detail::short_context<false><<<text::query_heads, 128, 0, stream>>>(
            plane(0), plane(1), query.data(), int(count), tmp, nullptr);
    check(cudaGetLastError());
    kv_detail::publish_context<<<1, 256, 0, stream>>>(tmp, out.data(), accepted);
    check(cudaGetLastError());
}

// selected and table are device arrays of absolute token positions and
// physical page numbers respectively. length is the populated history, which
// may include future rows in the current chunk. Hold all buffers until stream
// completion. The caller supplies the ranking, this routine does not score it.
inline void attend_selected_kv(std::span<const std::uint8_t> pages, std::size_t layer,
                               std::size_t length, std::size_t position,
                               std::span<const std::uint32_t> selected,
                               std::span<const std::uint32_t> table,
                               std::span<const double> query, std::span<double> out,
                               SelectedKvScratch* tmp, int* accepted,
                               cudaStream_t stream = nullptr) {
    if (length > kestrel::kMaxTokens || position >= length || layer >= kestrel::kLayers ||
        selected.empty() || selected.size() > text::top_k || selected.size() > position + 1)
        throw std::out_of_range("invalid selected KV range");
    if (!pages.data() || reinterpret_cast<std::uintptr_t>(pages.data()) % kestrel::kAlign ||
        pages.size() % kestrel::kPageBytes || pages.size() < kestrel::totalPageBytes(length) ||
        pages.size() > kestrel::totalPageBytes(kestrel::kMaxTokens) ||
        !table.data() || table.size() < kestrel::pageCount(length) || !selected.data() ||
        !query.data() || query.size() != text::query_width ||
        !out.data() || out.size() != text::query_width || !tmp || !accepted)
        throw std::invalid_argument("invalid selected KV storage");
    const auto loc = kestrel::locate(layer, 0, length);
    auto plane = [&](int p) {
        return kv_detail::PagedVector{pages.data() + loc.offsets[p],
                                      pages.data() + loc.offsets[p + 3]};
    };
    kv_detail::map_selected<<<1, 256, 0, stream>>>(
        selected.data(), unsigned(selected.size()), table.data(),
        unsigned(pages.size() / kestrel::kPageBytes), unsigned(position), tmp);
    check(cudaGetLastError());
    kv_detail::short_context<true><<<text::query_heads, 128, 0, stream>>>(
        plane(0), plane(1), query.data(), int(selected.size()), &tmp->attention, tmp);
    check(cudaGetLastError());
    kv_detail::publish_context<<<1, 256, 0, stream>>>(&tmp->attention, out.data(), accepted);
    check(cudaGetLastError());
}
} // namespace device
#endif
