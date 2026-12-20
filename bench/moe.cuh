#pragma once
#include "text.cuh"
#include <cuda_fp4.h>

namespace text {
constexpr int latent = 768, expert_hidden = 4096;

template<class T>
__global__ void add_routed(T* shared, const T* routed) {
    int i = blockIdx.x * 128 + threadIdx.x;
    shared[i] += routed[i];
}

// Original row-major packed payload, low nibble first, one exponent per 32.
template<class Acc, class T>
__global__ void expert_project(const uint8_t* packed, const uint8_t* scales,
                               const T* x, int cols, T* y) {
    int row = blockIdx.x;
    Acc a = 0;
    for (int c = threadIdx.x; c < cols; c += 128) {
        int i = row * cols + c;
        unsigned bits = (packed[i / 2] >> (4 * (i % 2))) & 15;
        __half v = __nv_cvt_fp4_to_halfraw(bits, __NV_E2M1);
        auto e = scales[i / 32];
        float w = e == 255 ? nanf("") : ldexpf(__half2float(v), int(e) - 127);
        a += Acc(w) * x[c];
    }
    Acc dot = sum(a);
    if (!threadIdx.x) y[row] = dot;
}

template<class T>
__global__ void expert_activation(T* x) {
    int i = blockIdx.x * 128 + threadIdx.x;
    T z = fmax(16 * tanh(x[i] / 16), T(0));
    x[i] = z * z;
}

template<class Acc, class T>
__global__ void expert_combine(const T* rows, const Routing<T>* pick,
                               Weight norm, T* merged, T* normalized, double eps) {
    Acc ss = 0;
    for (int i = threadIdx.x; i < latent; i += 128) {
        Acc v = 0;
        for (int j = 0; j < selected; ++j) v += Acc(pick->weights[j]) * rows[j * latent + i];
        merged[i] = v;
        Acc stored = merged[i];
        ss += stored * stored;
    }
    Acc scale;
    if constexpr (std::is_same_v<Acc, double>) scale = 1. / sqrt(sum(ss) / latent + eps);
    else scale = rsqrtf(sum(ss) / latent + float(eps));
    for (int i = threadIdx.x; i < latent; i += 128)
        normalized[i] = merged[i] * scale * bf(norm, i);
}
} // namespace text
