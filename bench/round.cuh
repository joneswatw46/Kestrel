#pragma once
#include <cuda_fp8.h>
#include <cmath>

__device__ float e4m3(float value) {
    auto code = __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
    __half v = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
    return __half2float(v);
}

// One independent group per thread; verification implementation, not a GEMM.
// The FP8 conversion and scale selection always consume FP32 values.
template<class T>
__global__ void dynamic_round(const T* x, float* scale, T* y, unsigned groups) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    float amax = 0;
    for (unsigned j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(float(x[g * 32 + j])));
    float ratio = __fdiv_rn(amax, 448.f), s = 0;
    if (ratio != 0) {
        int e;
        float m = frexpf(ratio, &e);
        s = fmaxf(ldexpf(1.f, e - (m == .5f)), 0x1p-126f);
    }
    if (scale) scale[g] = s;
    for (unsigned j = 0; j < 32; ++j) {
        unsigned i = g * 32 + j;
        float value = float(x[i]);
        float normalized = s == 0 ? value * 0.f : __fdiv_rn(value, s);
        y[i] = e4m3(normalized) * s;
    }
}
