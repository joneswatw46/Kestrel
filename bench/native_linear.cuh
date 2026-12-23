#pragma once
#include "native.hpp"
#include "device.hpp"
#include <climits>
#include "text.cuh"
#include "round.cuh"

namespace sm120_native {
// One CTA owns one output channel across a short tile. Reuse each BF16
// or scaled E4M3 weight across rows without changing the 128-lane sum tree.
template<bool scaled, bool narrow>
__global__ void tile(text::Weight w, const float* scales, const double* x,
                     int cols, double* y, int rows) {
    double accum[kestrel::native::max_chunk]{};
    const int channel = blockIdx.x;
    for (int c = threadIdx.x; c < cols; c += 128) {
        int i = channel * cols + c;
        float weight = text::bf(w,i);
        if constexpr (scaled) {
            float scale = scales[i / 32];
            weight = e4m3(weight / scale) * scale;
        }
        #pragma unroll
        for (int r = 0; r < kestrel::native::max_chunk; ++r)
            if (r < rows) accum[r] += double(weight) * x[r * cols + c];
    }
    for (int r = 0; r < rows; ++r) {
        const auto dot = text::sum(accum[r]);
        if (!threadIdx.x) y[r * gridDim.x + channel] = narrow ? double(float(dot)) : dot;
    }
}

inline void linear(text::Weight w, const float* scales, const double* x,
                   int cols, double* y, int channels, int rows, bool narrow = false) {
    if (!w || !x || !y || rows < 1 || rows > kestrel::native::max_chunk ||
        cols < 1 || cols % 32 || channels < 1 || channels > INT_MAX / cols ||
        rows > INT_MAX / cols || rows > INT_MAX / channels || (!scales && narrow))
        throw std::invalid_argument("invalid native tile");
    if (!scales)
        tile<false,false><<<channels,128>>>(w, nullptr, x, cols, y, rows);
    else if (narrow)
        tile<true,true><<<channels,128>>>(w, scales, x, cols, y, rows);
    else
        tile<true,false><<<channels,128>>>(w, scales, x, cols, y, rows);
    device::check(cudaGetLastError());
}
} // namespace sm120_native
