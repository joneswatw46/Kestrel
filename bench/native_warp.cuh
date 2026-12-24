#pragma once
#include <cuda_runtime.h>

namespace sm120_native {
// A warp owns 128 logical lanes in four register banks. First join
// (0,64) and (32,96), then stride 32, exactly as in text::sum.
// Only lane zero owns the final sum. All 32 lanes must participate.
__device__ inline double warp_dot(const double (&v)[4]) {
    double x = (v[0] + v[2]) + (v[1] + v[3]);
    #pragma unroll
    for (int offset=16; offset; offset/=2)
        x += __shfl_down_sync(0xffffffffu, x, offset);
    return x;
}
} // namespace sm120_native
