#include "device.hpp"
#include "round.cuh"
#include "text.cuh"
#include <charconv>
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
    y[i] = e4m3(x[i] / s) * s;
}

// Numerical verification only. FP64 accumulation separates rounding from GEMM error.
__global__ void projection(const float* w, const float* x, unsigned cols, float* y) {
    unsigned row = blockIdx.x;
    double dot = 0;
    for (unsigned c = threadIdx.x; c < cols; c += 128)
        dot += double(w[row * cols + c]) * double(x[c]);
    dot = text::sum(dot);
    if (!threadIdx.x) y[row] = float(dot);
}

int main(int argc, char** argv) try {
    bool dynamic = argc == 2 && std::string_view(argv[1]) == "--dynamic";
    bool project = argc == 3 && std::string_view(argv[1]) == "--project";
    unsigned cols = 0;
    if (project) {
        std::string_view value(argv[2]);
        auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), cols);
        if (error != std::errc{} || end != value.data() + value.size() ||
            !cols || cols % 32 || cols > 16 * 1024 * 1024)
            throw std::invalid_argument("invalid FP8 projection columns");
    }
    if (argc != 1 && !dynamic && !project)
        throw std::invalid_argument("usage: kestrel-fp8 [--dynamic | --project COLS]");
    unsigned n = 0;
    std::cin.read(reinterpret_cast<char*>(&n), sizeof(n));
    if (!std::cin || !n || n % 32 || n > 16 * 1024 * 1024)
        throw std::invalid_argument("invalid FP8 verification count");
    if (project && n % cols) throw std::invalid_argument("invalid FP8 projection geometry");
    std::vector<float> x(n), scale(n / 32), y(n);
    std::cin.read(reinterpret_cast<char*>(x.data()), n * sizeof(float));
    if (!dynamic) std::cin.read(reinterpret_cast<char*>(scale.data()), scale.size() * sizeof(float));
    std::vector<float> input(project ? cols : 0);
    if (project) std::cin.read(reinterpret_cast<char*>(input.data()), cols * sizeof(float));
    if (!std::cin || std::cin.peek() != std::char_traits<char>::eof())
        throw std::invalid_argument("invalid FP8 verification payload");
    for (float v : x) if (!std::isfinite(v)) throw std::invalid_argument("nonfinite input");
    for (float v : input) if (!std::isfinite(v)) throw std::invalid_argument("nonfinite projection input");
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
    if (project) {
        device::Buffer di(cols * sizeof(float)), qi(cols * sizeof(float)), result(n / cols * sizeof(float));
        device::check(cudaMemcpy(di.ptr, input.data(), cols * sizeof(float), cudaMemcpyHostToDevice));
        dynamic_round<<<(cols / 32 + 127) / 128, 128>>>(reinterpret_cast<float*>(di.ptr), nullptr,
            reinterpret_cast<float*>(qi.ptr), cols / 32);
        projection<<<n / cols, 128>>>(reinterpret_cast<float*>(dy.ptr),
            reinterpret_cast<float*>(qi.ptr), cols, reinterpret_cast<float*>(result.ptr));
        device::check(cudaGetLastError());
        std::vector<float> output(n / cols);
        device::check(cudaMemcpy(output.data(), result.ptr, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : output) if (!std::isfinite(v)) throw std::runtime_error("nonfinite projection output");
        std::cout.write(reinterpret_cast<char*>(output.data()), output.size() * sizeof(float));
        if (!std::cout) throw std::runtime_error("output failed");
        return 0;
    }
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
