// GPU correctness for the fused2 EXL3 prefill kernel. Compares the register-decode
// product with the reconstruct-then-GEMM reference, checks that a row is the same
// alone and inside a tile, and prints a microbench of one MoE layer.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/exl3_prefill_ref.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/exl3_prefill.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/cublas_library.hpp"

#include <cublas_v2.h>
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

static bool cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(e));
        ++g_fails;
        return false;
    }
    return true;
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

struct DenseCase {
    int rows = 0;
    int n_in = 256;
    int n_out = 256;
    std::vector<uint8_t> trellis;
    std::vector<uint16_t> suh, svh, x;
};

static DenseCase make_case(int rows, int n_in, int n_out, uint32_t seed) {
    DenseCase c;
    c.rows = rows;
    c.n_in = n_in;
    c.n_out = n_out;
    c.trellis.resize(cpu::exl3_matrix_bytes(166, n_in, n_out));
    fill_bytes(c.trellis, seed);
    c.suh.resize((size_t) n_in);
    c.svh.resize((size_t) n_out);
    c.x.resize((size_t) rows * (size_t) n_in);
    for (int i = 0; i < n_in; ++i) c.suh[(size_t) i] = bk::f16_from_f32(0.4f + 0.01f * (float) (i % 19));
    for (int i = 0; i < n_out; ++i) c.svh[(size_t) i] = bk::f16_from_f32(0.6f + 0.01f * (float) (i % 11));
    for (size_t i = 0; i < c.x.size(); ++i) c.x[i] = bk::f16_from_f32(0.03f * (float) ((int) i % 31) - 0.4f);
    return c;
}

static bool run_fused2(const DenseCase& c, std::vector<float>& y) {
    uint8_t* d_tr = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr;
    float* d_y = nullptr;
    y.assign((size_t) c.rows * (size_t) c.n_out, 0.f);
    if (!cuda_ok(cudaMalloc(&d_tr, c.trellis.size()), "alloc trellis") ||
        !cuda_ok(cudaMalloc(&d_suh, c.suh.size() * 2), "alloc suh") ||
        !cuda_ok(cudaMalloc(&d_svh, c.svh.size() * 2), "alloc svh") ||
        !cuda_ok(cudaMalloc(&d_x, c.x.size() * 2), "alloc x") ||
        !cuda_ok(cudaMalloc(&d_y, y.size() * 4), "alloc y"))
        return false;
    cudaMemcpy(d_tr, c.trellis.data(), c.trellis.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_suh, c.suh.data(), c.suh.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_svh, c.svh.data(), c.svh.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, c.x.data(), c.x.size() * 2, cudaMemcpyHostToDevice);
    bk::exl3_prefill_dense_fused2(166, c.n_in, c.n_out, d_tr, d_suh, d_svh, d_x, c.rows, d_y, c.n_out, nullptr);
    const bool ok = cuda_ok(cudaDeviceSynchronize(), "fused2 sync");
    if (ok) cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(d_tr);
    cudaFree(d_suh);
    cudaFree(d_svh);
    cudaFree(d_x);
    cudaFree(d_y);
    return ok;
}

static void check_rows(int rows) {
    const DenseCase c = make_case(rows, 256, 256, 11u + (uint32_t) rows);
    std::vector<float> y_ref((size_t) rows * 256), y_gpu;
    cpu::exl3_prefill_gemm_ref(166, 256, 256, c.trellis.data(), c.suh.data(), c.svh.data(), c.x.data(), rows,
                               y_ref.data());
    if (!run_fused2(c, y_gpu)) return;
    char label[64];
    std::snprintf(label, sizeof label, "fused2 vs GEMM %d rows", rows);
    require(close_enough(y_gpu, y_ref, label), label);
}

static void check_row_invariance() {
    const int rows = 80;
    const DenseCase c = make_case(rows, 256, 256, 99u);
    std::vector<float> y_all;
    if (!run_fused2(c, y_all)) return;
    const int probe[] = {0, 1, 7, 8, 31, 63, 64, 79};
    for (int row : probe) {
        DenseCase one = c;
        one.rows = 1;
        one.x.assign(c.x.begin() + (size_t) row * 256, c.x.begin() + (size_t) (row + 1) * 256);
        std::vector<float> y_one;
        if (!run_fused2(one, y_one)) return;
        std::vector<float> y_slice(y_all.begin() + (size_t) row * 256, y_all.begin() + (size_t) (row + 1) * 256);
        char label[64];
        std::snprintf(label, sizeof label, "row %d alone matches the same row in the tile", row);
        require(close_enough(y_one, y_slice, label), label);
    }
}

static float time_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    return ms;
}

static void microbench_layer(int rows, cublasHandle_t blas) {
    // One Nano expert up projection, the dominant expert product: 768 -> 4096.
    constexpr int n_in = 768, n_out = 4096, type = 166;
    const DenseCase c = make_case(rows, n_in, n_out, 7u + (uint32_t) rows);
    uint8_t* d_tr = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_w = nullptr;
    float* d_y = nullptr;
    if (!cuda_ok(cudaMalloc(&d_tr, c.trellis.size()), "bench trellis") ||
        !cuda_ok(cudaMalloc(&d_suh, c.suh.size() * 2), "bench suh") ||
        !cuda_ok(cudaMalloc(&d_svh, c.svh.size() * 2), "bench svh") ||
        !cuda_ok(cudaMalloc(&d_x, c.x.size() * 2), "bench x") ||
        (blas && !cuda_ok(cudaMalloc(&d_w, (size_t) n_in * n_out * 2), "bench w")) ||
        !cuda_ok(cudaMalloc(&d_y, (size_t) rows * n_out * 4), "bench y"))
        return;
    cudaMemcpy(d_tr, c.trellis.data(), c.trellis.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_suh, c.suh.data(), c.suh.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_svh, c.svh.data(), c.svh.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, c.x.data(), c.x.size() * 2, cudaMemcpyHostToDevice);

    auto gemm = [&]() {
        bk::exl3_dequant_slice_f16(type, n_in, n_out, d_tr, d_suh, d_svh, d_w, nullptr);
        const float one = 1.f, zero = 0.f;
        return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, rows, n_in, &one, d_w, CUDA_R_16F, n_in, d_x,
                            CUDA_R_16F, n_in, &zero, d_y, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    };
    auto fused = [&]() {
        bk::exl3_prefill_dense_fused2(type, n_in, n_out, d_tr, d_suh, d_svh, d_x, rows, d_y, n_out, nullptr);
    };

    fused();
    bool gemm_ok = blas && gemm() == CUBLAS_STATUS_SUCCESS;
    cuda_ok(cudaDeviceSynchronize(), "bench warmup");

    cudaEvent_t a{}, b{};
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const int iters = rows >= 4096 ? 3 : 8;
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) fused();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    const float fused_us = time_ms(a, b) * 1000.f / (float) iters;
    // A Nano MoE layer is the up product and the down product. Print both the
    // measured up product and a 2x estimate for the layer.
    if (gemm_ok) {
        cudaEventRecord(a);
        for (int i = 0; i < iters && gemm_ok; ++i) gemm_ok = gemm() == CUBLAS_STATUS_SUCCESS;
        cudaEventRecord(b);
        gemm_ok = cuda_ok(cudaEventSynchronize(b), "bench GEMM sync") && gemm_ok;
    }
    if (gemm_ok) {
        const float gemm_us = time_ms(a, b) * 1000.f / (float) iters;
        std::printf("exl3 prefill microbench rows=%d up_fused2_us=%.1f up_gemm_us=%.1f layer_fused2_us=%.1f layer_gemm_us=%.1f\n",
                    rows, fused_us, gemm_us, fused_us * 2.f, gemm_us * 2.f);
    } else {
        if (blas) require(false, "cuBLAS GEMM baseline");
        std::printf("exl3 prefill microbench rows=%d up_fused2_us=%.1f layer_fused2_us=%.1f cuBLAS baseline unavailable\n",
                    rows, fused_us, fused_us * 2.f);
    }

    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaFree(d_tr);
    cudaFree(d_suh);
    cudaFree(d_svh);
    cudaFree(d_x);
    cudaFree(d_w);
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
    check_row_invariance();

    // Only the timing baseline needs cuBLAS. The correctness oracle runs on the CPU.
    const auto& lib = basalt::platform::cublas_library();
    cublasHandle_t blas = nullptr;
    if (!lib.loaded) {
        std::fprintf(stderr, "EXL3 microbench: %s\n", basalt::platform::cublas_missing_line(lib).c_str());
    } else if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
        require(false, "cublas create");
        blas = nullptr;
    }
    microbench_layer(258, blas);
    microbench_layer(4096, blas);
    microbench_layer(16384, blas);
    if (blas) cublasDestroy(blas);
    if (g_fails) {
        std::fprintf(stderr, "%d checks failed\n", g_fails);
        return 1;
    }
    std::printf("exl3 prefill GPU: fused2 matches reconstruct-then-GEMM\n");
    return 0;
}
