#pragma once

#include "device.hpp"
#include "kv_page.hpp"
#include <cuda_fp8.h>
#include <cmath>
#include <span>

namespace device {
namespace kv_detail {
struct ReadPlane {
    const std::uint8_t* codes;
    const float* scale;
    float* output;
};

static __global__ void decode_row(ReadPlane k, ReadPlane v, ReadPlane dsa, int* accepted) {
    const unsigned i = threadIdx.x;
    const ReadPlane planes[3] = {k, v, dsa};
    const unsigned count = i < 128 ? 3 : 2;
    float values[3];
    bool failed = false;
    for (unsigned p = 0; p < count; ++p) {
        const float scale = *planes[p].scale;
        const std::uint8_t code = planes[p].codes[i];
        const __half value = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
        values[p] = __half2float(value) * scale;
        failed |= !(scale > 0.f) || !isfinite(scale) || (code & 127) == 127 ||
                  !isfinite(values[p]);
    }
    // All 256 lanes vote, including the lanes with no DSA element. Keep
    // results in registers so a bad final plane leaves all outputs intact.
    if (__syncthreads_or(failed)) {
        if (i == 0) *accepted = 0;
        return;
    }
    for (unsigned p = 0; p < count; ++p)
        planes[p].output[i] = values[p];
    if (i == 0) *accepted = 1;
}
} // namespace kv_detail

// Keep the page pinned and K[256], V[256], DSA[128] and accepted disjoint
// until stream completion. Consume the outputs only on success and accepted=1.
inline void load_kv_row(std::span<const std::uint8_t> page, std::size_t page_no,
                        std::size_t layer, std::size_t token, std::size_t length,
                        float* k, float* v, float* dsa,
                        int* accepted, cudaStream_t stream = nullptr) {
    static_assert(kestrel::kVecBytes == std::array<std::size_t, 6>{256, 256, 128, 4, 4, 4});
    if (page.size() != kestrel::kPageBytes || !page.data() ||
        reinterpret_cast<std::uintptr_t>(page.data()) % kestrel::kAlign ||
        !k || !v || !dsa || !accepted)
        throw std::invalid_argument("invalid GPU KV storage");
    const auto loc = kestrel::locate(layer, token, length);
    if (loc.page != page_no) throw std::invalid_argument("wrong GPU KV page");
    auto plane = [&](int p, float* output) {
        return kv_detail::ReadPlane{page.data() + loc.offsets[p],
                                    reinterpret_cast<const float*>(page.data() + loc.offsets[p + 3]),
                                    output};
    };
    kv_detail::decode_row<<<1, 256, 0, stream>>>(plane(0, k), plane(1, v), plane(2, dsa), accepted);
    check(cudaGetLastError());
}
} // namespace device
