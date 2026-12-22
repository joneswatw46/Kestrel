#pragma once

#include "device.hpp"
#include "kv_page.hpp"
#include <cuda_fp8.h>
#include <cmath>
#include <span>

namespace device {
namespace kv_detail {
struct Plane {
    const float* input;
    std::uint8_t* codes;
    float* scale;
};

// One block owns a complete row. Inactive DSA lanes still vote at each barrier.
static __global__ void encode_row(Plane k, Plane v, Plane dsa, int* accepted) {
    const unsigned i = threadIdx.x;
    const Plane planes[3] = {k, v, dsa};
    const float values[3] = {k.input[i], v.input[i], i < 128 ? dsa.input[i] : 0.f};
    __shared__ float peaks[3][256];
    bool failed = false;
    for (int p = 0; p < 3; ++p) {
        failed |= !isfinite(values[p]);
        peaks[p][i] = fabsf(values[p]);
    }
    if (__syncthreads_or(failed)) {
        if (i == 0) *accepted = 0;
        return;
    }
    for (unsigned stride = 128; stride; stride /= 2) {
        if (i < stride) {
            for (int p = 0; p < 3; ++p)
                peaks[p][i] = fmaxf(peaks[p][i], peaks[p][i + stride]);
        }
        __syncthreads();
    }

    float scales[3], normalized[3];
    for (int p = 0; p < 3; ++p) {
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
    for (int p = 0; p < 3; ++p) {
        if (p < 2 || i < 128)
            planes[p].codes[i] = __nv_cvt_float_to_fp8(normalized[p], __NV_SATFINITE, __NV_E4M3);
        if (i == 0) *planes[p].scale = scales[p];
    }
    if (i == 0) *accepted = 1;
}
} // namespace kv_detail

// Device storage is disjoint. The caller owns the row exclusively until stream
// completion, then checks the device flag before publishing any slot state.
inline void store_kv_row(std::span<std::uint8_t> page, std::size_t page_no,
                         std::size_t layer, std::size_t token, std::size_t length,
                         const float* k, const float* v, const float* dsa,
                         int* accepted, cudaStream_t stream = nullptr) {
    static_assert(kestrel::kVecBytes == std::array<std::size_t, 6>{256, 256, 128, 4, 4, 4});
    if (page.size() != kestrel::kPageBytes || !page.data() ||
        reinterpret_cast<std::uintptr_t>(page.data()) % kestrel::kAlign ||
        !k || !v || !dsa || !accepted)
        throw std::invalid_argument("invalid GPU KV storage");
    const auto loc = kestrel::locate(layer, token, length);
    if (loc.page != page_no) throw std::invalid_argument("wrong GPU KV page");
    auto plane = [&](int p, const float* input) {
        return kv_detail::Plane{input, page.data() + loc.offsets[p],
                                reinterpret_cast<float*>(page.data() + loc.offsets[p + 3])};
    };
    kv_detail::encode_row<<<1, 256, 0, stream>>>(plane(0, k), plane(1, v), plane(2, dsa), accepted);
    check(cudaGetLastError());
}
} // namespace device
