#pragma once

#include "device.hpp"
#include "kv_page.hpp"
#include "text.cuh"
#include <cuda_fp8.h>
#include <cmath>
#include <span>

namespace device {

// Reference path only. A separate staging area prevents a bad head from
// publishing part of the context. Reuse after completion on the same stream.
struct ShortKvScratch {
    float context[text::query_width];
    int valid[text::query_heads];
};

namespace kv_detail {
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
// Up to top_k every causal key participates. There is no indexer selection.
static __global__ void short_context(PagedVector keys, PagedVector values,
                                     const double* query, int count, ShortKvScratch* tmp) {
    __shared__ double scores[text::top_k];
    const int h = blockIdx.x, i = threadIdx.x;
    const int o = h * text::head_dim + i;
    bool failed = false;
    double maximum = -CUDART_INF_F;
    for (int t = 0; t < count; ++t) {
        double a, b;
        keys.pair(t, i, a, b, failed);
        double score = text::sum(query[o] * a + query[o + 128] * b)
                       * rsqrtf(float(text::head_dim));
        failed |= !isfinite(score);
        if (i == 0) scores[t] = score;
        maximum = maximum > score ? maximum : score;
    }
    __syncthreads();
    double lo = 0, hi = 0, total = 0;
    for (int t = 0; t < count; ++t) {
        const double weight = exp(scores[t] - maximum);
        double a, b;
        values.pair(t, i, a, b, failed);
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
                            cudaStream_t stream = nullptr) {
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
    kv_detail::short_context<<<text::query_heads, 128, 0, stream>>>(
        plane(0), plane(1), query.data(), int(count), tmp);
    check(cudaGetLastError());
    kv_detail::publish_context<<<1, 256, 0, stream>>>(tmp, out.data(), accepted);
    check(cudaGetLastError());
}
} // namespace device
