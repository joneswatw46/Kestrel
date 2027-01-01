// A diagonal GEMM oracle for the original overlap, then a complete synthetic
// session block with independent buffers as the reference.
#include "exl3_prompt_case.hpp"
#include "models/mistral5/prompt_exl3_batch.hpp"
#include "exl3_session.hpp"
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

// Compare on the actual prompt stream. One status word per run comes back
// after the residual commit, with no host wait at the observation points.
enum Check : unsigned {
    NonFinite = 1, EarlyWrite = 2, WrongHidden = 4, WrongRouted = 8, WrongOutput = 16,
    LatentLive = 32, HiddenWritten = 64, HiddenLive = 128, RoutedLive = 256, OutputLive = 512
};

__global__ void inspect(const float* actual, const float* expected, int count, unsigned* flags,
                        unsigned different, unsigned nonzero) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < count ? actual[i] : 0.f;
    const float ref = i < count && expected ? expected[i] : 0.f;
    if (__syncthreads_or(!isfinite(v)) && threadIdx.x == 0) atomicOr(flags, unsigned(NonFinite));
    if (__syncthreads_or(__float_as_uint(v) != __float_as_uint(ref)) && threadIdx.x == 0 && different)
        atomicOr(flags, different);
    if (__syncthreads_or(v != 0.f) && threadIdx.x == 0 && nonzero) atomicOr(flags, nonzero);
}

static void layer(int n, int capacity, bool mixed) {
    using Stage = nano::PrefillStage;
    const auto g = exl3_case::geometry(mixed);
    if (nano::prompt_exl3_use_fused_prefill())
        throw std::runtime_error("session lifetime test requires the default EXL3 GEMM path");
    const int latent = n * g.n_latent, hidden = n * g.n_ff_exp, width = n * g.n_embd;
    const int streams = width * nano::kStreams;
    Buffer<float> lat(latent), ffh(hidden), routed(width), output(streams);
    Buffer<unsigned> status(1);
    for (bool independent : {true, false}) {
        check(cudaMemset(status.p, 0, sizeof(unsigned)));
        int gathers = 0, scatters = 0;
        bool started = false, combined = false, mixer = false, finished = false, committed = false;
        auto require = [](bool ok) {
            if (!ok) throw std::runtime_error("unexpected EXL3 session stage order or wave count");
        };
        exl3_case::run_layer(n, capacity, mixed, independent, [&](Stage stage, const exl3_case::LayerView& w) {
            auto test = [&](const float* p, const float* ref, int count, unsigned diff, unsigned live) {
                inspect<<<(count + 255) / 256, 256, 0, w.stream>>>(p, ref, count, status.p, diff, live);
                check(cudaGetLastError());
            };
            auto oracle = [&](float* ref, const float* p, int count, unsigned diff, unsigned live) {
                if (independent)
                    check(cudaMemcpyAsync(ref, p, count * sizeof(float), cudaMemcpyDeviceToDevice, w.stream));
                test(p, ref, count, diff, live);
            };
            auto intact = [&] {
                // The borrowed prefix holds exactly the routed FP32 values.
                // In the independent run ffh must still be untouched (zero).
                test(w.lat, lat.p, latent, EarlyWrite, 0);
                const int borrowed = independent ? 0 : latent;
                test(w.ffh + borrowed, nullptr, hidden - borrowed, EarlyWrite, 0);
            };
            if (stage == Stage::Route) {
                require(!started && (w.lat != w.ffh) == independent);
                started = true;
                oracle(lat.p, w.lat, latent, EarlyWrite, LatentLive);
                intact();
            } else if (stage == Stage::Gather) {
                require(started && !combined && gathers == scatters);
                ++gathers;
                intact();
            } else if (stage == Stage::TileUp) {
                require(!combined && gathers == scatters + 1);
                intact();
            } else if (stage == Stage::Scatter || stage == Stage::TileDown) {
                require(!combined && gathers == scatters + 1);
                ++scatters;
            } else if (stage == Stage::Combine) {
                // Ten equal runs. Whole-run tiles share the cast, while
                // the cuBLAS path bounds the live up products by wave.
                const auto policy = nano::prompt_exl3_batch_policy(std::getenv("KESTREL_EXL3_PREFILL"),
                        nano::prompt_exl3_grouped(std::getenv("KESTREL_EXL3_GROUPED_GEMM")));
                const int tile = mixed ? 256 : nano::kExl3PromptGemmTile;
                const int batch = mixed ? 1 : nano::kExl3PromptDq;
                const bool tiled = policy.pipeline ? (!policy.mixed || n < nano::kExl3HotRows) :
                                   policy.tile && basalt::kernels::exl3_tile::capacity(n);
                const int waves = !mixed && tiled ? 1 :
                        ((g.n_used + batch - 1) / batch) * ((n + tile - 1) / tile);
                require(!combined && gathers == waves && scatters == waves);
                combined = true;
                intact();
            } else if (stage == Stage::Attention) {
                require(combined && !mixer);
                mixer = true;
                intact();  // GDP is done, the shared FFN has not started.
            } else if (stage == Stage::Finish) {
                require(mixer && !finished);
                finished = true;
                test(w.ffh, independent ? nullptr : lat.p, latent, HiddenWritten, 0);
                oracle(ffh.p, w.ffh, hidden, WrongHidden, HiddenLive);
            } else if (stage == Stage::Other) {
                require(finished && !committed);
                committed = true;
                oracle(routed.p, w.routed, width, WrongRouted, RoutedLive);
                oracle(output.p, w.streams, streams, WrongOutput, OutputLive);
            }
        });
        unsigned flags = 0;
        check(cudaMemcpy(&flags, status.p, sizeof(flags), cudaMemcpyDeviceToHost));
        if (!committed || flags != (LatentLive | HiddenWritten | HiddenLive | RoutedLive | OutputLive)) {
            std::fprintf(stderr, "N=%d B=%d mixed=%d independent=%d flags=%x\n", n, capacity, mixed, independent, flags);
            throw std::runtime_error("session lifetime or independent-buffer comparison failed");
        }
    }
    std::printf("EXL3 session N=%d B=%d mixed=%d FFN reuse and residuals match\n", n, capacity, mixed);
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
        for (bool mixed : {false, true}) {
            layer(258, 512, mixed);
            layer(512, 512, mixed);
            layer(4096, 4096, mixed);
            layer(4096, 16384, mixed);
            layer(16384, 16384, mixed);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        if (blas) cublasDestroy(blas);
        return 1;
    }
    return cublasDestroy(blas) == CUBLAS_STATUS_SUCCESS ? 0 : 1;
}
