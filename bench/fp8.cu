#include "device.hpp"
#include <cuda_fp8.h>
#include <cmath>
#include <iostream>
#include <vector>
#include <string_view>

// Verification transport only: count, FP32 values, one source scale per 32 values.
// No checkpoint or converted weight file is produced.
__global__ void rounded(const float* x, const float* scale, float* y, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = scale[i / 32];
    auto code = __nv_cvt_float_to_fp8(x[i] / s, __NV_SATFINITE, __NV_E4M3);
    __half v = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
    y[i] = __half2float(v) * s;
}

// One independent group per thread; verification implementation, not a GEMM.
__global__ void dynamic_round(const float* x, float* scale, float* y, unsigned groups) {
    unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    float amax = 0;
    for (unsigned j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(x[g * 32 + j]));
    float ratio = __fdiv_rn(amax, 448.f), s = 0;
    if (ratio != 0) {
        int e;
        float m = frexpf(ratio, &e);
        s = fmaxf(ldexpf(1.f, e - (m == .5f)), 0x1p-126f);
    }
    scale[g] = s;
    for (unsigned j = 0; j < 32; ++j) {
        unsigned i = g * 32 + j;
        float normalized = s == 0 ? x[i] * 0.f : __fdiv_rn(x[i], s);
        auto code = __nv_cvt_float_to_fp8(normalized, __NV_SATFINITE, __NV_E4M3);
        __half v = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
        y[i] = __half2float(v) * s;
    }
}

int main(int argc, char** argv) try {
    bool dynamic = argc == 2 && std::string_view(argv[1]) == "--dynamic";
    if (argc != 1 && !dynamic) throw std::invalid_argument("usage: kestrel-fp8 [--dynamic]");
    unsigned n = 0;
    std::cin.read(reinterpret_cast<char*>(&n), sizeof(n));
    if (!std::cin || !n || n % 32 || n > 16 * 1024 * 1024)
        throw std::invalid_argument("invalid FP8 verification count");
    std::vector<float> x(n), scale(n / 32), y(n);
    std::cin.read(reinterpret_cast<char*>(x.data()), n * sizeof(float));
    if (!dynamic) std::cin.read(reinterpret_cast<char*>(scale.data()), scale.size() * sizeof(float));
    if (!std::cin || std::cin.peek() != std::char_traits<char>::eof())
        throw std::invalid_argument("invalid FP8 verification payload");
    for (float v : x) if (!std::isfinite(v)) throw std::invalid_argument("nonfinite input");
    if (!dynamic) for (float s : scale) {
        int e;
        if (!std::isfinite(s) || s <= 0 || std::frexp(s, &e) != .5f)
            throw std::invalid_argument("invalid source scale");
    }
    cudaDeviceProp prop{};
    device::check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 0) throw std::runtime_error("requires SM120");
    device::Buffer dx(n * 4), ds(scale.size() * 4), dy(n * 4);
    device::check(cudaMemcpy(dx.ptr, x.data(), n * 4, cudaMemcpyHostToDevice));
    if (dynamic) {
        dynamic_round<<<(n / 32 + 127) / 128, 128>>>(reinterpret_cast<float*>(dx.ptr),
            reinterpret_cast<float*>(ds.ptr), reinterpret_cast<float*>(dy.ptr), n / 32);
    } else {
        device::check(cudaMemcpy(ds.ptr, scale.data(), scale.size() * 4, cudaMemcpyHostToDevice));
        rounded<<<(n + 255) / 256, 256>>>(reinterpret_cast<float*>(dx.ptr),
            reinterpret_cast<float*>(ds.ptr), reinterpret_cast<float*>(dy.ptr), n);
    }
    device::check(cudaGetLastError());
    device::check(cudaMemcpy(y.data(), dy.ptr, n * 4, cudaMemcpyDeviceToHost));
    if (dynamic) {
        device::check(cudaMemcpy(scale.data(), ds.ptr, scale.size() * 4, cudaMemcpyDeviceToHost));
        std::cout.write(reinterpret_cast<char*>(scale.data()), scale.size() * 4);
    }
    std::cout.write(reinterpret_cast<char*>(y.data()), n * 4);
    if (!std::cout) throw std::runtime_error("output failed");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
