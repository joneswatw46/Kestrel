// Exercise the lifetime across GEMM waves without a model. Synthetic FP16
// projections [I;0] and [-I,0] give an exact CPU oracle for every output.
#include "exl3_prompt_case.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>

namespace nano = basalt::models::mistral5;
namespace bk = basalt::kernels;

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&p, count * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

static void run(cublasHandle_t blas, int rows, bool mixed) {
    const auto g = exl3_case::geometry(mixed);
    const nano::WorkScratchPlan plan(g, rows, true, true, exl3_case::planes(g, rows));
    if (!plan.overlay || !plan.fit) throw std::runtime_error("expected packed Nano scratch");
    const int d = g.n_latent, f = g.n_ff_exp, pairs = rows * g.n_used, ne = g.n_expert;
    const auto ids = exl3_case::choices(g, rows);
    Buffer<int32_t> choices(pairs), bounds(ne + 1), tok(pairs), dst(pairs);
    Buffer<uint8_t> sort(bk::moe_sort_scratch(pairs, ne));
    check(cudaMemcpy(choices.p, ids.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
    bk::moe_sort(choices.p, rows, g.n_used, ne, sort.p, bounds.p, tok.p, dst.p, nullptr, nullptr);
    std::vector<int32_t> starts(ne + 1);
    check(cudaMemcpy(starts.data(), bounds.p, starts.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<int> small, experts;
    nano::prompt_exl3_split(starts.data(), ne, small, experts);
    if (!small.empty() || (int) experts.size() != ne || starts.back() != pairs || ne % nano::kExl3PromptDq != 0)
        throw std::runtime_error("expected full GEMM batches");

    std::vector<float> input(plan.latent);
    for (int t = 0; t < rows; ++t)
        for (int c = 0; c < d; ++c) input[t * d + c] = (t + c) % 3 ? 1.f : 0.5f;
    std::vector<uint16_t> projection(d * f, 0);
    Buffer<uint16_t> up(d * f), down(d * f);
    for (int i = 0; i < d; ++i) projection[i * d + i] = bk::f16_from_f32(1.f);
    check(cudaMemcpy(up.p, projection.data(), projection.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    std::fill(projection.begin(), projection.end(), 0);
    for (int i = 0; i < d; ++i) projection[i * f + i] = bk::f16_from_f32(-1.f);
    check(cudaMemcpy(down.p, projection.data(), projection.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

    const int hits = pairs / ne;
    for (int e = 0; e < ne; ++e)
        if (starts[e] != e * hits) throw std::runtime_error("unexpected expert bounds");
    const int capacity = nano::kExl3PromptDq * hits;
    Buffer<float> out(plan.pairs), ffh(plan.latent), product(capacity * f);
    Buffer<uint16_t> act(capacity * f);
    auto gemm = [&](uint16_t* w, int m, int k, int count) {
        const float one = 1.f, zero = 0.f;
        if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, count, k, &one, w, CUDA_R_16F, k,
                         act.p, CUDA_R_16F, k, &zero, product.p, CUDA_R_32F, m,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("expert GEMM failed");
    };
    for (bool legacy : {true, false}) {
        check(cudaMemset(out.p, 0, plan.pairs * sizeof(float)));
        float* upd = out.p + plan.offset;
        float* lat = legacy ? upd + plan.logits : plan.packed_latent(upd, ffh.p);
        check(cudaMemcpy(lat, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        auto wave = [&](int start, int n) {
            nano::expert_half(lat, tok.p + start, act.p, n, d, 0.f, nullptr);
            gemm(up.p, f, d, n);
            nano::expert_half(product.p, nullptr, act.p, n, f, g.clamp, nullptr);
            gemm(down.p, d, f, n);
            nano::expert_scatter(product.p, dst.p + start, out.p, n, d, nullptr);
        };
        if (mixed) {
            // Two rate groups (even/odd), one expert tile at a time as in v8.
            for (int group : {0, 1})
                for (int e = group; e < ne; e += 2)
                    for (int i = starts[e]; i < starts[e + 1]; i += 256)
                        wave(i, std::min(256, starts[e + 1] - i));
        } else {
            // All experts have identical matrices, so a packed wave can use one GEMM per projection.
            for (int e = 0; e < ne; e += nano::kExl3PromptDq)
                wave(starts[e], starts[e + nano::kExl3PromptDq] - starts[e]);
        }
        if (legacy) {
            float witness;
            check(cudaMemcpy(&witness, out.p + 8 * d, sizeof(float), cudaMemcpyDeviceToHost));
            if (witness != 0.f) throw std::runtime_error("legacy scatter did not corrupt expert 8 token 0");
            continue;
        }
        // With cap 16 the BF16-rounded tanh clamp maps both 0.5 and 1 to themselves.
        // The old layout instead feeds a negative value to the next ReLU, producing zero.
        std::vector<float> block(1024 * d);
        for (int p = 0; p < pairs; p += 1024) {
            const int n = std::min(1024, pairs - p);
            check(cudaMemcpy(block.data(), out.p + p * d, n * d * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < n * d; ++i) {
                const float x = input[((p + i / d) / g.n_used) * d + i % d];
                if (block[i] != -x * x) throw std::runtime_error("packed latent disagrees with CPU oracle");
            }
        }
    }
    std::printf("EXL3 rows=%d mixed=%d legacy mismatch confirmed, planned layout matches CPU\n", rows, mixed);
}

int main() {
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && devices == 0)) return 77;
    cublasHandle_t blas = nullptr;
    try {
        check(status);
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate");
        for (int rows : {4096, 16384})
            for (bool mixed : {false, true}) run(blas, rows, mixed);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        if (blas) cublasDestroy(blas);
        return 1;
    }
    return cublasDestroy(blas) == CUBLAS_STATUS_SUCCESS ? 0 : 1;
}
