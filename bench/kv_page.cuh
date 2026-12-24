#pragma once

#include "device.hpp"
#include "kv_page.hpp"
#include <cuda_fp8.h>
#include <cmath>
#include <span>

namespace device {
enum class KvReduction { shared_tree, warp };

namespace kv_detail {
template<class T>
struct Plane {
    const T* input;
    std::uint8_t* codes;
    float* scale;
};

// All 32 lanes participate. Only lane zero consumes the resulting maximum.
static __device__ float warp_peak(float value) {
    for (unsigned step = 16; step; step >>= 1)
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, step));
    return value;
}

// One block owns a complete row. Inactive DSA lanes still vote at each barrier.
template<int N, class T, KvReduction Reduction>
static __global__ void encode_row(Plane<T> k, Plane<T> v, Plane<T> dsa, int* accepted) {
    static_assert(N == 2 || N == 3);
    const unsigned i = threadIdx.x;
    const Plane<T> planes[3] = {k, v, dsa};
    float values[N];
    constexpr bool grouped = Reduction == KvReduction::warp;
    __shared__ float peaks[N][grouped ? 8 : 256];
    bool failed = false;
    for (int p = 0; p < N; ++p) {
        values[p] = p == 2 && i >= 128 ? 0.f : float(planes[p].input[i]);
        failed |= !isfinite(values[p]);
        if constexpr (!grouped) peaks[p][i] = fabsf(values[p]);
    }
    if (__syncthreads_or(failed)) {
        if (i == 0) *accepted = 0;
        return;
    }
    if constexpr (grouped) {
        for (int p = 0; p < N; ++p) {
            const float peak = warp_peak(fabsf(values[p]));
            if (i % 32 == 0) peaks[p][i / 32] = peak;
        }
        __syncthreads();
        if (i < 32) {
            for (int p = 0; p < N; ++p) {
                const float peak = warp_peak(i < 8 ? peaks[p][i] : 0.f);
                if (i == 0) peaks[p][0] = peak;
            }
        }
        __syncthreads();
    } else {
        for (unsigned stride = 128; stride; stride /= 2) {
            if (i < stride) {
                for (int p = 0; p < N; ++p)
                    peaks[p][i] = fmaxf(peaks[p][i], peaks[p][i + stride]);
            }
            __syncthreads();
        }
    }

    float scales[N], normalized[N];
    for (int p = 0; p < N; ++p) {
        const float peak = peaks[p][0];
        const float scale = peak == 0 ? 1.f : __fdiv_rn(peak, 448.f);
        scales[p] = scale;
        normalized[p] = scale == 0 ? 0.f : __fdiv_rn(values[p], scale);
        // Subnormal scales may underflow or round down enough to saturate.
        // The last tie at 464 still rounds to the finite value 448.
        failed |= scale == 0 || !(fabsf(normalized[p]) <= 464.f);
    }
    if (__syncthreads_or(failed)) {
        if (i == 0) *accepted = 0;
        return;
    }
    for (int p = 0; p < N; ++p) {
        if (p < 2 || i < 128)
            planes[p].codes[i] = __nv_cvt_float_to_fp8(normalized[p], __NV_SATFINITE, __NV_E4M3);
        if (i == 0) *planes[p].scale = scales[p];
    }
    if (i == 0) *accepted = 1;
}

template<int N, KvReduction Reduction, class T>
inline void store(std::span<std::uint8_t> page, std::size_t page_no,
                  std::size_t layer, std::size_t token, std::size_t length,
                  const T* k, const T* v, const T* dsa, int* accepted, cudaStream_t stream) {
    static_assert(kestrel::kVecBytes == std::array<std::size_t, 6>{256, 256, 128, 4, 4, 4});
    if (page.size() != kestrel::kPageBytes || !page.data() ||
        reinterpret_cast<std::uintptr_t>(page.data()) % kestrel::kAlign ||
        !k || !v || (N == 3 && !dsa) || !accepted)
        throw std::invalid_argument("invalid GPU KV storage");
    const auto loc = kestrel::locate(layer, token, length);
    if (loc.page != page_no) throw std::invalid_argument("wrong GPU KV page");
    auto plane = [&](int p, const T* input) {
        return Plane<T>{input, page.data() + loc.offsets[p],
                        reinterpret_cast<float*>(page.data() + loc.offsets[p + 3])};
    };
    encode_row<N, T, Reduction><<<1, 256, 0, stream>>>(
        plane(0, k), plane(1, v), plane(2, dsa), accepted);
    check(cudaGetLastError());
}
} // namespace kv_detail

// Device storage is disjoint. The caller owns the row exclusively until stream
// completion, then checks the device flag before publishing any slot state.
template<KvReduction Reduction = KvReduction::shared_tree>
inline void store_kv_row(std::span<std::uint8_t> page, std::size_t page_no,
                         std::size_t layer, std::size_t token, std::size_t length,
                         const float* k, const float* v, const float* dsa,
                         int* accepted, cudaStream_t stream = nullptr) {
    kv_detail::store<3, Reduction>(page, page_no, layer, token, length, k, v, dsa, accepted, stream);
}

// The resident projections produce doubles. Narrow all three planes to
// FP32 in the encoder, with a single verdict and no staging allocation.
template<KvReduction Reduction = KvReduction::shared_tree>
inline void store_projected_kv(std::span<std::uint8_t> page, std::size_t page_no,
                               std::size_t layer, std::size_t token, std::size_t length,
                               const double* k, const double* v, const double* dsa,
                               int* accepted, cudaStream_t stream = nullptr) {
    kv_detail::store<3, Reduction>(page, page_no, layer, token, length, k, v, dsa, accepted, stream);
}

// The dense reference never selects with DSA. Leave index bytes and scales
// untouched. Such a prefix must be rebuilt before switching to sparse attention.
template<KvReduction Reduction = KvReduction::shared_tree>
inline void store_short_kv(std::span<std::uint8_t> page, std::size_t page_no,
                           std::size_t layer, std::size_t token, std::size_t length,
                           const double* k, const double* v,
                           int* accepted, cudaStream_t stream = nullptr) {
    if (length > 2048) throw std::out_of_range("short KV exceeds dense prefix");
    kv_detail::store<2, Reduction, double>(
        page, page_no, layer, token, length, k, v, nullptr, accepted, stream);
}
} // namespace device
