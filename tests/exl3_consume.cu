// Standalone GDP experiment. No product dispatch or model files.
#include "exl3_core_ab.hpp"
#include "basalt/kernels/exl3_prefill.hpp"
#include "basalt/kernels/exl3_tile.hpp"
#include "basalt/kernels/mma_f16.cuh"
#include "exl3_report.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"
#include "kernels/cuda/exl3_dequant.cuh"
#include <cuda.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::kernels {
namespace {

namespace tile = exl3_tile;
static_assert(kDqT == tile::kThreads && kDqHalfRow == 72 && kHad == 128);

// One warp owns 16 x 32 outputs in each 64-row strip. Reuse both
// ldmatrix weight fragments across the strips before advancing K.
template<int Rows>
struct GdpConsumer {
    const __half* x;
    __half* act;
    int count;
    float sum[Rows / 64][4][4];

    __device__ static int tid() { return threadIdx.x; }

    __device__ void prefetch(int k) {
        const int col = (tid() % 8) * 8;
#pragma unroll
        for (int i = 0; i < Rows / 64; ++i) {
            const int r = 64 * i + tid() / 8;
            const auto dst = (uint32_t) __cvta_generic_to_shared(act + tile::activation(r, col));
            const auto* src = x + (r < count ? r : 0) * 3072 + k + col;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                         "r"(dst), "l"(src), "r"(r < count ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    __device__ void consume(const __half* weights, int) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int warp = tid() / 32, lane = tid() % 32;
#pragma unroll 1
        for (int k = 0; k < 64; k += 16) {
            uint32_t b[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j)
                mma_f16::ldsm4(b[j], weights + tile::b_address(tile::col_base(warp) + j * 16, k, lane));
#pragma unroll
            for (int i = 0; i < Rows / 64; ++i) {
                const int r = tile::row_base(warp, i);
                if (r >= count) break;  // warp uniform
                uint32_t a[4];
                mma_f16::ldsm4(a, act + tile::a_address(r, k, lane));
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_f16::mma16816h(sum[i][j], a, b[j / 2][2 * (j % 2)], b[j / 2][2 * (j % 2) + 1]);
            }
        }
    }
};

template<int Rows>
constexpr size_t bytes = kDqSmem + Rows * 64 * sizeof(__half);

template<int Rows>
__global__ void __launch_bounds__(512) consume_k14(DqMat mat, const __half* x, int rows, float* y, int ld) {
    extern __shared__ __align__(16) float sm[];
    const int start = blockIdx.y * Rows, count = min(Rows, rows - start);
    GdpConsumer<Rows> product{x + start * 3072, reinterpret_cast<__half*>(sm + kDqSmemF), count, {}};
    mat.n_in = 3072;
#pragma unroll 1
    for (int kb = 0; kb < 24; ++kb) {
        exl3_dequant_stage(DqMul1<14>{}, mat, kb, blockIdx.x, sm, &product);
        // Stage barriers cover the first half. Protect the last readers here.
        __syncthreads();
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < Rows / 64; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = tile::row_base(warp, i) + lane / 4 + 8 * h;
            if (r >= count) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = blockIdx.x * 128 + tile::col_base(warp) + j * 8 + 2 * (lane % 4);
                const auto& s = product.sum[i][j];
                *reinterpret_cast<float2*>(y + (start + r) * ld + c) = make_float2(s[2 * h], s[2 * h + 1]);
            }
        }
    }
}

}  // namespace
}  // namespace basalt::kernels

namespace basalt::models::mistral5 {
using exl3_ab::require;
using exl3_ab::check;
using exl3_test::report;

namespace {
constexpr int k = 3072, guard = 128, rounds = 8;
enum Variant { immediate, fused, cta128, cta256, variants };
constexpr const char* names[] = {"immediate", "fused", "cta128", "cta256"};
constexpr int strip[] = {0, 64, 128, 256};
constexpr int lengths[] = {32, 64, 128, 256, 257, 512, 4096, 16384};

void driver(CUresult rc) {
    require(rc == CUDA_SUCCESS, "driver graph inspection");
}

// Aggregate repeated legacy launches without losing their multiplicity.
void inspect(cudaGraph_t graph, int rows, int v) {
    size_t n = 0;
    check(cudaGraphGetNodes(graph, nullptr, &n));
    std::vector<cudaGraphNode_t> nodes(n);
    check(cudaGraphGetNodes(graph, nodes.data(), &n));
    std::map<std::tuple<CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned>, int> hits;
    for (auto node : nodes) {
        cudaGraphNodeType type{};
        check(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) continue;
        CUDA_KERNEL_NODE_PARAMS p{};
        driver(cuGraphKernelNodeGetParams(node, &p));
        if (!p.func) driver(cuKernelGetFunction(&p.func, p.kern));
        ++hits[{p.func, p.gridDimX, p.gridDimY, p.gridDimZ, p.blockDimX, p.blockDimY, p.blockDimZ, p.sharedMemBytes}];
    }
    const char* symbols[] = {"exl3_dequant_kernelILi14E", "prefill_mma_accum_kernelILi14E",
                             "consume_k14ILi128E", "consume_k14ILi256E"};
    int conversions = 0, other = 0;
    std::vector<int> seen, expected;
    const int repeats = v == immediate ? 1 : (rows + strip[v] - 1) / strip[v];
    for (int width : {3072, 9216, 4608, 1536})
        expected.insert(expected.end(), v == fused ? repeats : 1, width / 128 * (v == immediate ? 24 : 1));
    for (const auto& [key, count] : hits) {
        auto [fn, gx, gy, gz, bx, by, bz, dyn] = key;
        const char* symbol = nullptr;
        driver(cuFuncGetName(&symbol, fn));
        int regs, local, shared, active;
        driver(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn));
        driver(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn));
        driver(cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn));
        driver(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, bx * by * bz, dyn));
        report("EXL3 consume kernel rows=%d variant=%s symbol=%s launches=%d grid=%ux%ux%u block=%ux%ux%u "
               "regs=%d local_B=%d static_B=%d dynamic_B=%u blocks_sm=%d\n",
               rows, names[v], symbol, count, gx, gy, gz, bx, by, bz, regs, local, shared, dyn, active);
        if (std::strstr(symbol, symbols[v])) {
            require(bx == (v == fused ? 256 : 512) && by == 1 && bz == 1 && gz == 1 &&
                    gy == (v == fused ? 1 : repeats), "unexpected geometry");
            seen.insert(seen.end(), count, gx);
        } else if (std::strstr(symbol, "exl3_f32_to_f16_kernel")) conversions += count;
        else other += count;
    }
    std::sort(seen.begin(), seen.end());
    std::sort(expected.begin(), expected.end());
    require(seen == expected && conversions == 1 && (v == immediate ? other >= 4 : other == 0),
            "kernel coverage");
}

double median(std::array<float, rounds> t) {
    std::sort(t.begin(), t.end());
    return 0.5 * (t[rounds / 2 - 1] + t[rounds / 2]);
}
}  // namespace

// Use the same cuBLAS entry, stream, compute type, workspace and packed
// output stride as PromptPath. Allocate only the fixture's live arrays.
struct Exl3SessionFixture {
    Mistral5Model m;
    Mx8 w{};
    cudaStream_t st{};
    uint16_t *bank = nullptr, *act = nullptr;
    float *input = nullptr, *out = nullptr;
    float* reference = nullptr;
    std::array<bool, variants> mismatch{};
    struct Edge {
        int col;
        std::vector<float> inner;
        std::vector<uint16_t> scales;
    };
    std::vector<Edge> edges;
    std::vector<float> x;
    size_t trellis = 0, scales = 0;
    static constexpr int max_rows = 16384;

    template<class T>
    T* alloc(size_t n) {
        auto* ptr = static_cast<T*>(m.device_buf(n * sizeof(T)));
        require(ptr, "consume allocation");
        return ptr;
    }

    Exl3SessionFixture() {
        auto& g = m.pack_.geo;
        g.n_embd = k;
        g.n_latent = 768;
        g.n_expert = 512;
        g.n_used = 10;
        g.n_ff_exp = 4096;
        g.exl3_dense = true;
        g.ex_gu_type = g.ex_d_type = 166;
        m.local_geo_ = g;
        m.tier_ = std::make_unique<core::ExpertTier>(core::ExpertTierSpec{});
        check(cudaStreamCreate(&m.stream_[0]));
        st = m.stream_[0];
        m.prompt_ = std::make_unique<PromptPath>(m);
        auto& path = m.prompt();
        std::string err;
        if (!path.init(err)) throw std::runtime_error(err);
        path.blas_ws_ = alloc<uint8_t>(PromptPath::kBlasWorkspace);
        w.K = k;
        std::mt19937 rng(178);
        for (int width : {3072, 9216, 4608, 1536}) {
            const size_t bytes = kernels::cpu::exl3_matrix_bytes(174, k, width);
            const size_t vectors = 2 * (k + width);
            auto* raw = alloc<uint8_t>(bytes + vectors);
            std::vector<uint32_t> codes(bytes / 4);
            for (auto& word : codes) word = rng();
            std::vector<uint16_t> scale(k + width);
            for (auto& s : scale)
                s = kernels::f16_from_f32((rng() & 1 ? -1.f : 1.f) * (64 + rng() % 32) / 1024.f);
            check(cudaMemcpy(raw, codes.data(), bytes, cudaMemcpyHostToDevice));
            check(cudaMemcpy(raw + bytes, scale.data(), vectors, cudaMemcpyHostToDevice));
            w.exl3[w.exl3_n++] = {raw, raw + bytes, raw + bytes + k * 2, 174, width};
            for (int b : {0, width - 128}) {
                Edge e{int(w.rows) + b, std::vector<float>(128 * k), scale};
                const auto* src = reinterpret_cast<const uint8_t*>(codes.data());
                kernels::cpu::exl3_dequant_inner(174, src + kernels::cpu::exl3_matrix_bytes(174, k, b),
                                                 k, 128, e.inner.data());
                e.scales.erase(e.scales.begin() + k, e.scales.begin() + k + b);
                edges.push_back(std::move(e));
            }
            w.rows += width;
            trellis += bytes;
            scales += vectors;
        }
        bank = alloc<uint16_t>(k * 9216 + 2 * guard) + guard;
        act = alloc<uint16_t>(max_rows * k + 2 * guard) + guard;
        input = alloc<float>(max_rows * k);
        out = alloc<float>(max_rows * w.rows + 2 * guard) + guard;
        reference = alloc<float>(max_rows * w.rows);
        x.resize(max_rows * k);
        for (auto& a : x) a = (int(rng() % 2048) - 1024) / 1024.f;
        check(cudaMemcpy(input, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaFuncSetAttribute(kernels::consume_k14<128>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   kernels::bytes<128>));
        check(cudaFuncSetAttribute(kernels::consume_k14<256>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   kernels::bytes<256>));
    }

    template<int Rows>
    void launch(const auto& s, int rows, float* y) {
        kernels::DqMat mat{};
        mat.w = static_cast<const uint32_t*>(s.trellis);
        mat.suh = static_cast<const __half*>(s.suh);
        mat.svh = static_cast<const __half*>(s.svh);
        const dim3 grid(s.n_out / 128, (rows + Rows - 1) / Rows);
        kernels::consume_k14<Rows><<<grid, 512, kernels::bytes<Rows>, st>>>(
            mat, reinterpret_cast<const __half*>(act), rows, y, w.rows);
        check(cudaGetLastError());
    }

    void submit(int v, int rows) {
        kernels::exl3_f32_to_f16(input, act, int64_t(rows) * k, st);
        int col = 0;
        for (int i = 0; i < w.exl3_n; ++i) {
            const auto& s = w.exl3[i];
            if (v == immediate) {
                kernels::exl3_dequant_slice_f16(s.type, k, s.n_out, s.trellis, s.suh, s.svh, bank, st);
                m.prompt().gemm_xf16(bank, s.n_out, k, act, rows, out + col, w.rows, false, st);
            } else if (v == fused) {
                kernels::exl3_prefill_dense(s.type, k, s.n_out, s.trellis, s.suh, s.svh, act, rows,
                                            out + col, w.rows, st);
            } else if (v == cta128) launch<128>(s, rows, out + col);
            else launch<256>(s, rows, out + col);
            col += s.n_out;
        }
    }

    template<class T>
    void guards(T* p, size_t n) {
        for (auto* end : {p - guard, p + n}) {
            unsigned char buf[guard * sizeof(T)];
            check(cudaMemcpy(buf, end, sizeof(buf), cudaMemcpyDeviceToHost));
            for (auto b : buf) require(b == 0xff, "guard overwrite");
        }
    }

    void validate(int rows) {
        std::vector<double> gold;
        std::vector<size_t> offsets;
        for (int r : {0, rows - 1}) {
            // The fixture inputs are exact multiples of 2^-10 in [-1,1).
            std::vector<double> token(x.begin() + r * k, x.begin() + (r + 1) * k);
            for (const auto& e : edges) {
                offsets.push_back(size_t(r) * w.rows + e.col);
                gold.resize(gold.size() + 128);
                const auto* su = reinterpret_cast<const uint8_t*>(e.scales.data());
                exl3_reference::matrix_d(e.inner, su, su + 2 * k, k, 128, token.data(), gold.data() + gold.size() - 128);
            }
        }
        const size_t n = size_t(rows) * w.rows;
        std::vector<float> a(std::min(n, size_t(1) << 20)), b(a.size());
        for (int v = 0; v < variants; ++v) {
            report("EXL3 consume begin rows=%d variant=%s\n", rows, names[v]);
            check(cudaMemsetAsync(out - guard, 0xff, (n + 2 * guard) * sizeof(float), st));
            check(cudaMemsetAsync(act - guard, 0xff, (rows * k + 2 * guard) * 2, st));
            check(cudaMemsetAsync(bank - guard, 0xff, (k * 9216 + 2 * guard) * 2, st));
            submit(v, rows);
            check(cudaStreamSynchronize(st));
            guards(out, n);
            guards(act, rows * k);
            guards(bank, k * 9216);
            if (v == immediate) check(cudaMemcpy(reference, out, n * sizeof(float), cudaMemcpyDeviceToDevice));
            double err = 0, norm = 0;
            size_t diff = 0, first = n;
            for (size_t pos = 0; pos < n; pos += a.size()) {
                const size_t count = std::min(n - pos, a.size());
                check(cudaMemcpy(a.data(), reference + pos, count * sizeof(float), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(b.data(), out + pos, count * sizeof(float), cudaMemcpyDeviceToHost));
                for (size_t j = 0; j < count; ++j) {
                    require(std::isfinite(a[j]) && std::isfinite(b[j]), "missing or nonfinite output");
                    if (std::bit_cast<uint32_t>(a[j]) != std::bit_cast<uint32_t>(b[j])) {
                        if (diff == 0) first = pos + j;
                        ++diff;
                    }
                    const double d = double(a[j]) - b[j];
                    err += d * d;
                    norm += double(a[j]) * a[j];
                }
            }
            std::vector<float> sample(gold.size());
            for (size_t i = 0; i < offsets.size(); ++i)
                check(cudaMemcpy(sample.data() + i * 128, out + offsets[i], 128 * sizeof(float), cudaMemcpyDeviceToHost));
            mismatch[v] |= diff != 0;
            report("EXL3 consume check rows=%d variant=%s values=%zu finite=ok guards=ok diff=%zu first=%lld "
                   "l2=%.9g fp64_values=%zu fp64_l2=%.9g product_bits=%s\n",
                   rows, names[v], n, diff, diff ? (long long) first : -1LL, std::sqrt(err / norm),
                   gold.size(), exl3_ab::l2(gold, sample), diff ? "ineligible" : "exact");
            require(norm > 0 && err <= 4e-6 * norm, "full output relative L2");

            cudaGraph_t graph{};
            check(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            submit(v, rows);
            check(cudaStreamEndCapture(st, &graph));
            inspect(graph, rows, v);
            check(cudaGraphDestroy(graph));
        }
    }

    void measure(int rows) {
        const auto flops = 2ull * k * w.rows * rows;
        std::array<std::array<float, rounds>, variants> times{};
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        for (int v = 0; v < variants; ++v) submit(v, rows);
        check(cudaStreamSynchronize(st));
        // Each variant occupies each position twice, in opposite orders.
        auto order = [](int r, int j) {
            return (r + (r < variants ? j : variants - 1 - j)) % variants;
        };
        for (int r = 0; r < rounds; ++r) {
            for (int j = 0; j < variants; ++j) {
                const int v = order(r, j);
                check(cudaEventRecord(start, st));
                submit(v, rows);
                check(cudaEventRecord(end, st));
                const auto status = cudaEventSynchronize(end);
                if (status != cudaSuccess)
                    throw std::runtime_error("sync rows=" + std::to_string(rows) + " variant=" + names[v] +
                                             " round=" + std::to_string(r + 1) + " " + cudaGetErrorString(status));
                check(cudaEventElapsedTime(&times[v][r], start, end));
                require(times[v][r] > 0 && std::isfinite(times[v][r]), "event timing");
            }
        }
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        for (int r = 0; r < rounds; ++r) {
            for (int j = 0; j < variants; ++j) {
                const int v = order(r, j);
                report("EXL3 consume sample rows=%d round=%d order=%d variant=%s ms=%.9g\n",
                       rows, r + 1, j + 1, names[v], times[v][r]);
            }
        }
        for (int v = 0; v < variants; ++v) {
            const double ms = median(times[v]);
            const int passes = v == immediate ? 1 : (rows + strip[v] - 1) / strip[v];
            report("EXL3 consume timing rows=%d variant=%s rounds=%d median_ms=%.9g speedup=%.6f "
                   "delta_us=%.6f flops=%llu TFLOPs=%.6f rows_cta=%d passes=%d dq_tiles=%d "
                   "logical_codes_B=%zu global_weight_store_B=%zu\n", rows, names[v], rounds, ms,
                   median(times[immediate]) / ms, (median(times[immediate]) - ms) * 1000, flops,
                   flops / (ms * 1.e9), strip[v], passes, passes * 3456, passes * trellis,
                   v == immediate ? size_t(k) * w.rows * 2 : size_t(0));
        }
    }

    void run() {
        report("EXL3 consume layout k=3072 k2=14 ld=%lld trellis_B=%zu scales_B=%zu workspace_B=%zu\n",
               (long long) w.rows, trellis, scales, size_t(PromptPath::kBlasWorkspace));
        for (int rows : lengths) {
            validate(rows);
            measure(rows);
        }
        for (int v = 0; v < variants; ++v)
            report("EXL3 consume summary variant=%s product_bits=%s\n", names[v], mismatch[v] ? "ineligible" : "exact");
    }
};
}  // namespace basalt::models::mistral5

int main() try {
    using namespace basalt::models::mistral5;
    int count = 0;
    const auto rc = cudaGetDeviceCount(&count);
    if (rc == cudaErrorNoDevice || rc == cudaErrorInsufficientDriver) return 77;
    check(rc);
    if (!count) return 77;
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 0 || prop.multiProcessorCount <= 64) return 77;
#ifdef _WIN32
    require(!_putenv_s("KESTREL_EXL3_PREFILL", "fused"), "select legacy fused");
#else
    require(!setenv("KESTREL_EXL3_PREFILL", "fused", 1), "select legacy fused");
#endif
    exl3_test::report("EXL3 consume device sm=120 sms=%d l2_B=%d threads_sm=%d regs_sm=%d shared_sm_B=%zu\n",
                      prop.multiProcessorCount, prop.l2CacheSize, prop.maxThreadsPerMultiProcessor,
                      prop.regsPerMultiprocessor, prop.sharedMemPerMultiprocessor);
    Exl3SessionFixture().run();
    exl3_test::report("EXL3 consume complete lengths=8 variants=4 rounds=8 characterization_only=1\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXL3 consume error: %s\n", e.what());
    return 1;
}
