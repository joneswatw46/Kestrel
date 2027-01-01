// GPU correctness for the fused EXL3 prefill kernel. Compares the CUDA product
// with the reconstruct-then-GEMM reference for the long-chunk row counts that
// the CPU plan test never executed on the device.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/exl3_prefill_ref.hpp"
#include "basalt/kernels/exl3_prefill.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace bk = basalt::kernels;

static int g_fails = 0;

static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_fails;
    }
}

static void fill_bytes(std::vector<uint8_t>& w, uint32_t seed) {
    for (size_t i = 0; i < w.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        w[i] = (uint8_t) (seed >> 24);
    }
}

static bool close_enough(const std::vector<float>& got, const std::vector<float>& ref, const char* what) {
    double max_abs = 0, max_rel = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            std::fprintf(stderr, "FAIL %s: non-finite at %zu got %g ref %g\n", what, i, got[i], ref[i]);
            return false;
        }
        const double d = std::fabs((double) got[i] - (double) ref[i]);
        const double den = std::max(1e-3, std::fabs((double) ref[i]));
        if (d > max_abs) max_abs = d;
        if (d / den > max_rel) max_rel = d / den;
    }
    if (max_abs > 2e-2 && max_rel > 2e-2) {
        std::fprintf(stderr, "FAIL %s: max_abs %.6g max_rel %.6g\n", what, max_abs, max_rel);
        return false;
    }
    std::printf("%s: max_abs %.6g max_rel %.6g\n", what, max_abs, max_rel);
    return true;
}

static void check_rows(int rows) {
    constexpr int kType = 166;
    constexpr int n_in = 256, n_out = 256;
    std::vector<uint8_t> trellis(cpu::exl3_matrix_bytes(kType, n_in, n_out));
    fill_bytes(trellis, 11u + (uint32_t) rows);
    std::vector<uint16_t> suh(n_in), svh(n_out), x((size_t) rows * n_in);
    for (int i = 0; i < n_in; ++i) suh[(size_t) i] = bk::f16_from_f32(0.4f + 0.01f * (float) (i % 19));
    for (int i = 0; i < n_out; ++i) svh[(size_t) i] = bk::f16_from_f32(0.6f + 0.01f * (float) (i % 11));
    for (size_t i = 0; i < x.size(); ++i) x[i] = bk::f16_from_f32(0.03f * (float) ((int) i % 31) - 0.4f);

    std::vector<float> y_ref((size_t) rows * n_out), y_gpu((size_t) rows * n_out, 0.f);
    cpu::exl3_prefill_gemm_ref(kType, n_in, n_out, trellis.data(), suh.data(), svh.data(), x.data(), rows, y_ref.data());

    uint8_t* d_tr = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr;
    float* d_y = nullptr;
    const auto ok = [](cudaError_t e, const char* what) {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(e));
            ++g_fails;
            return false;
        }
        return true;
    };
    if (!ok(cudaMalloc(&d_tr, trellis.size()), "alloc trellis") ||
        !ok(cudaMalloc(&d_suh, suh.size() * 2), "alloc suh") ||
        !ok(cudaMalloc(&d_svh, svh.size() * 2), "alloc svh") ||
        !ok(cudaMalloc(&d_x, x.size() * 2), "alloc x") ||
        !ok(cudaMalloc(&d_y, y_gpu.size() * 4), "alloc y"))
        return;
    cudaMemcpy(d_tr, trellis.data(), trellis.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_suh, suh.data(), suh.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_svh, svh.data(), svh.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(d_y, 0, y_gpu.size() * 4);
    bk::exl3_prefill_dense(kType, n_in, n_out, d_tr, d_suh, d_svh, d_x, rows, d_y, n_out, nullptr);
    if (!ok(cudaDeviceSynchronize(), "fused prefill sync")) {
        cudaFree(d_tr);
        cudaFree(d_suh);
        cudaFree(d_svh);
        cudaFree(d_x);
        cudaFree(d_y);
        return;
    }
    cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost);
    char label[64];
    std::snprintf(label, sizeof label, "fused vs GEMM %d rows", rows);
    require(close_enough(y_gpu, y_ref, label), label);
    cudaFree(d_tr);
    cudaFree(d_suh);
    cudaFree(d_svh);
    cudaFree(d_x);
    cudaFree(d_y);
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices <= 0) {
        std::fprintf(stderr, "SKIP exl3 prefill GPU test: no CUDA device\n");
        return 77;
    }
    check_rows(258);
    check_rows(512);
    check_rows(4096);
    if (g_fails) {
        std::fprintf(stderr, "%d checks failed\n", g_fails);
        return 1;
    }
    std::printf("exl3 prefill GPU: fused matches reconstruct-then-GEMM\n");
    return 0;
}
