// Synthetic SM120 experiment. No variant selection or timing in product code.
#include "exl3_report.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"
#include "kernels/cuda/exl3_dequant.cuh"
#include <cuda.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::kernels {
namespace {

// A block owns exactly the same 128 x 128 tile as exl3_dequant_kernel.
// The 2D launch replaces the matrix search and dynamic quotient/remainder.
// Keep the original tile's butterfly, scale and FP16 store instructions.
__global__ void stream_k14_3072(const uint32_t* w, const __half* su, const __half* sv, uint16_t* dst) {
    __shared__ __align__(16) float sm[kDqSmemF];
    DqMat m{};
    m.w = w;
    m.suh = su;
    m.svh = sv;
    m.dst = dst;
    m.n_in = 3072;
    m.n_out = gridDim.y * kHad;
    m.row_mul = 1;
    exl3_dequant_stage(DqMul1<14>{}, m, blockIdx.x, blockIdx.y, sm);
}

}  // namespace
}  // namespace basalt::kernels

namespace basalt::models::mistral5 {
namespace pc = kernels::exl3_core;
using exl3_test::report;

namespace {
constexpr int k = 3072, guard = 128, rounds = 8;
enum Variant { immediate, full, pairs, fixed, variants };
constexpr const char* names[] = {"immediate", "full", "pairs", "fixed"};

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void driver(CUresult status) {
    require(status == CUDA_SUCCESS, "CUDA driver graph inspection");
}

struct Group {
    int first, count, width, col;
};

template<class F>
void groups(const Mx8& w, int v, F visit) {
    const int step = v == full ? w.exl3_n : v == pairs ? 2 : 1;
    int col = 0;
    for (int i = 0; i < w.exl3_n; i += step) {
        const int count = std::min(step, w.exl3_n - i);
        int width = 0;
        for (int j = 0; j < count; ++j) width += w.exl3[i + j].n_out;
        visit(Group{i, count, width, col});
        col += width;
    }
}

void inspect(cudaGraph_t graph, const Mx8& w, int v, const char* shape) {
    std::vector<unsigned> expected, seen;
    groups(w, v, [&](Group g) { expected.push_back((k / 128) * (g.width / 128)); });
    size_t n = 0;
    check(cudaGraphGetNodes(graph, nullptr, &n));
    require(n == expected.size(), "DQ graph size");
    std::vector<cudaGraphNode_t> nodes(n);
    check(cudaGraphGetNodes(graph, nodes.data(), &n));
    for (auto node : nodes) {
        CUDA_KERNEL_NODE_PARAMS p{};
        driver(cuGraphKernelNodeGetParams(node, &p));
        if (!p.func) driver(cuKernelGetFunction(&p.func, p.kern));
        const char* name = nullptr;
        driver(cuFuncGetName(&name, p.func));
        require(std::strstr(name, v == fixed ? "stream_k14_3072" : "exl3_dequant_kernelILi14E") &&
                p.blockDimX == 512 && p.blockDimY == 1 && p.blockDimZ == 1 && p.gridDimZ == 1 &&
                (v == fixed ? p.gridDimX == k / 128 : p.gridDimY == 1), "DQ kernel or geometry");
        seen.push_back(p.gridDimX * p.gridDimY);
        int regs, local, shared;
        driver(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, p.func));
        driver(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, p.func));
        driver(cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, p.func));
        report("EXL3 stream kernel shape=%s variant=%s symbol=%s grid_x=%u grid_y=%u threads=%u "
               "regs=%d local_B=%d static_B=%d dynamic_B=%u\n", shape, names[v], name, p.gridDimX,
               p.gridDimY, p.blockDimX, regs, local, shared, p.sharedMemBytes);
    }
    std::sort(expected.begin(), expected.end());
    std::sort(seen.begin(), seen.end());
    require(expected == seen, "DQ tile coverage");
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
    const char* shape;
    size_t trellis = 0, scales = 0;
    static constexpr int max_rows = 16384;

    template<class T>
    T* alloc(size_t n) {
        auto* ptr = static_cast<T*>(m.device_buf(n * sizeof(T)));
        require(ptr, "stream allocation");
        return ptr;
    }

    explicit Exl3SessionFixture(bool gdp) : shape(gdp ? "gdp" : "sdsa") {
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
        const std::vector<int> widths = gdp ? std::vector<int>{3072, 9216, 4608, 1536}
                                            : std::vector<int>{4096, 256, 256};
        for (int width : widths) {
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
            w.rows += width;
            trellis += bytes;
            scales += vectors;
        }
        bank = alloc<uint16_t>(k * w.rows + 2 * guard) + guard;
        require(pc::prompt_layout(k, w.rows, w.exl3_n, w.exl3, bank, k * w.rows * 2, 54u << 20),
                "unexpected synthetic geometry");
        act = alloc<uint16_t>(max_rows * k);
        input = alloc<float>(max_rows * k);
        out = alloc<float>(max_rows * w.rows + 2 * guard) + guard;
        std::vector<float> x(max_rows * k);
        for (auto& a : x) a = (int(rng() % 2048) - 1024) / 1024.f;
        check(cudaMemcpy(input, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    void restore(int v, Group g) {
        const auto& s = w.exl3[g.first];
        if (v == fixed) {
            kernels::stream_k14_3072<<<dim3(k / 128, s.n_out / 128), 512, 0, st>>>(
                static_cast<const uint32_t*>(s.trellis), static_cast<const __half*>(s.suh),
                static_cast<const __half*>(s.svh), bank);
            check(cudaGetLastError());
        } else if (g.count == 1) {
            kernels::exl3_dequant_slice_f16(s.type, k, s.n_out, s.trellis, s.suh, s.svh, bank, st);
        } else {
            pc::prompt_dequant(&s, g.count, bank, st);
        }
    }

    void submit(int v, int rows) {
        if (rows) kernels::exl3_f32_to_f16(input, act, int64_t(rows) * k, st);
        groups(w, v, [&](Group g) {
            restore(v, g);
            if (!rows) return;
            int offset = 0;
            for (int j = 0; j < g.count; ++j) {
                const int n = w.exl3[g.first + j].n_out;
                m.prompt().gemm_xf16(bank + size_t(offset) * k, n, k, act, rows, out + g.col + offset,
                                     w.rows, false, st);
                offset += n;
            }
        });
    }

    void validate_dq() {
        std::vector<uint16_t> ref(k * w.rows);
        for (int v = 0; v < variants; ++v) {
            size_t peak = 0;
            groups(w, v, [&](Group g) {
                const size_t n = size_t(k) * g.width;
                peak = std::max(peak, n);
                check(cudaMemsetAsync(bank - guard, 0xff, (n + 2 * guard) * 2, st));
                restore(v, g);
                check(cudaStreamSynchronize(st));
                std::vector<uint16_t> got(n + 2 * guard);
                check(cudaMemcpy(got.data(), bank - guard, got.size() * 2, cudaMemcpyDeviceToHost));
                for (int i = 0; i < guard; ++i)
                    require(got[i] == 0xffff && got[guard + n + i] == 0xffff, "DQ guard");
                auto* base = ref.data() + size_t(g.col) * k;
                if (v == immediate) {
                    for (size_t i = guard; i < guard + n; ++i)
                        require((got[i] & 0x7c00) != 0x7c00, "missing or nonfinite FP16");
                    std::copy_n(got.data() + guard, n, base);
                } else {
                    require(!std::memcmp(base, got.data() + guard, 2 * n), "DQ bits");
                }
            });
            // Capture the very same dispatch, outside both timing regions.
            cudaGraph_t graph{};
            check(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            submit(v, 0);
            check(cudaStreamEndCapture(st, &graph));
            inspect(graph, w, v, shape);
            check(cudaGraphDestroy(graph));
            report("EXL3 stream dq_check shape=%s variant=%s scratch_B=%zu bits=ok guards=ok\n",
                   shape, names[v], peak * 2);
        }
    }

    void validate_output(int rows) {
        const size_t n = size_t(rows) * w.rows;
        std::vector<float> ref(n);
        std::vector<float> chunk(std::min(n, size_t(1) << 22));
        for (int v = 0; v < variants; ++v) {
            check(cudaMemsetAsync(out - guard, 0xff, (n + 2 * guard) * sizeof(float), st));
            submit(v, rows);
            check(cudaStreamSynchronize(st));
            for (auto* end : {out - guard, out + n}) {
                uint32_t canary[guard];
                check(cudaMemcpy(canary, end, sizeof(canary), cudaMemcpyDeviceToHost));
                for (auto word : canary) require(word == 0xffffffffu, "output guard");
            }
            if (v == immediate) {
                check(cudaMemcpy(ref.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
                for (float x : ref) require(std::isfinite(x), "missing or nonfinite output");
            } else {
                for (size_t pos = 0; pos < n; pos += chunk.size()) {
                    const size_t bytes = std::min(chunk.size(), n - pos) * sizeof(float);
                    check(cudaMemcpy(chunk.data(), out + pos, bytes, cudaMemcpyDeviceToHost));
                    require(!std::memcmp(chunk.data(), ref.data() + pos, bytes), "GEMM bits");
                }
            }
            report("EXL3 stream check shape=%s rows=%d variant=%s ld=%lld bits=ok guards=ok\n",
                   shape, rows, names[v], (long long) w.rows);
        }
    }

    // rows=0 measures just the DQ submissions. Full timings include input
    // conversion and all GEMMs. No events between restore and consumption.
    void measure(int rows) {
        const char* scope = rows ? "product" : "dq";
        const size_t bytes = trellis + scales + size_t(k) * w.rows * 2;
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
                check(cudaEventSynchronize(end));
                check(cudaEventElapsedTime(&times[v][r], start, end));
                require(times[v][r] > 0 && std::isfinite(times[v][r]), "event timing");
            }
        }
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        for (int r = 0; r < rounds; ++r) {
            for (int j = 0; j < variants; ++j) {
                const int v = order(r, j);
                report("EXL3 stream sample scope=%s shape=%s rows=%d round=%d order=%d variant=%s ms=%.9g\n",
                       scope, shape, rows, r + 1, j + 1, names[v], times[v][r]);
            }
        }
        for (int v = 0; v < variants; ++v) {
            const double ms = median(times[v]);
            report("EXL3 stream timing scope=%s shape=%s rows=%d variant=%s rounds=%d median_ms=%.9g "
                   "speedup=%.6f dq_B=%zu flops=%llu dq_GBps=%.6f product_TFLOPs=%.6f\n",
                   scope, shape, rows, names[v], rounds, ms, median(times[immediate]) / ms,
                   bytes, flops, rows ? 0. : bytes / (ms * 1.e6), flops / (ms * 1.e9));
        }
    }

    void run() {
        report("EXL3 stream layout shape=%s k=%d k2=14 n=%lld trellis_B=%zu scales_B=%zu half_B=%zu "
               "workspace_B=%zu\n", shape, k, (long long) w.rows, trellis, scales,
               size_t(k) * w.rows * 2, size_t(PromptPath::kBlasWorkspace));
        validate_dq();
        measure(0);
        for (int rows : {32, 256, 257, 512, 4096, max_rows}) {
            validate_output(rows);
            measure(rows);
        }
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
    exl3_test::report("EXL3 stream device sm=120 sms=%d l2_B=%d\n", prop.multiProcessorCount, prop.l2CacheSize);
    for (bool gdp : {true, false}) Exl3SessionFixture(gdp).run();
    exl3_test::report("EXL3 stream complete shapes=2 lengths=6 variants=4 rounds=8\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXL3 stream error: %s\n", e.what());
    return 1;
}
