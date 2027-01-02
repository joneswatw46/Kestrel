// Synthetic Nano text Dense A/B, separate from the expert and prefill suites.
#include "exl3_dense_case.hpp"
#include "exl3_core_ab.hpp"

namespace {
namespace bk = basalt::kernels;
namespace core = bk::exl3_core;
using exl3_ab::check;
using exl3_ab::require;
using exl3_ab::identical;

struct Buffers {
    std::vector<void*> all;
    ~Buffers() { for (auto p : all) cudaFree(p); }
    void* alloc(size_t bytes) {
        void* p;
        check(cudaMalloc(&p, bytes));
        all.push_back(p);
        return p;
    }
    template<class T>
    T* upload(const std::vector<T>& src) {
        auto* p = static_cast<T*>(alloc(src.size() * sizeof(T)));
        check(cudaMemcpy(p, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
};

struct Projection {
    int in;
    std::vector<int> widths;
    int k2;
    bool eligible = true;
    bool mixed = false;
};

// Decode aligned output blocks to bound host memory even for the vocabulary.
// CPU scalar trellis and normalized FP64 transforms are independent of the
// GPU windows, split activation, tensor cores and warp reduction.
std::vector<double> reference(const Projection& p, int rows, const std::vector<float>& x,
                              std::vector<bk::Exl3DenseSlice>& slices, Buffers& mem, std::mt19937& rng) {
    int out = 0;
    for (int n : p.widths) out += n;
    std::vector<double> ref(size_t(rows) * out);
    int off = 0;
    for (int n : p.widths) {
        const int type = 160 + (p.mixed && off + n == out ? 10 : p.k2);
        std::vector<uint32_t> codes(bk::cpu::exl3_matrix_bytes(type, p.in, n) / 4);
        for (auto& v : codes) v = rng();
        std::vector<uint16_t> scales(p.in + n);
        for (int i = 0; i < p.in + n; ++i) {
            const float a = (i < p.in ? 0.01f : 1.f) * (1.f + float(rng() % 31) / 64.f);
            scales[i] = bk::f16_from_f32(rng() & 1 ? a : -a);
        }
        auto* d = mem.upload(scales);
        slices.push_back({mem.upload(codes), d, d + p.in, type, n});
        auto* bytes = reinterpret_cast<const uint8_t*>(codes.data());
        auto* su = reinterpret_cast<const uint8_t*>(scales.data());
        std::vector<double> input(x.begin(), x.end());
        for (int b = 0; b < n; b += 2048) {
            const int count = std::min(2048, n - b);
            std::vector<float> inner(size_t(count) * p.in);
            bk::cpu::exl3_dequant_inner(type, bytes, p.in, count, inner.data());
            bytes += bk::cpu::exl3_matrix_bytes(type, p.in, count);
            for (int t = 0; t < rows; ++t)
                exl3_reference::matrix_d(inner, su, su + 2 * (p.in + b), p.in, count, input.data() + t * p.in,
                                          ref.data() + size_t(t) * out + off + b);
        }
        off += n;
    }
    return ref;
}

struct Output {
    static constexpr int guard = 128;
    float* base;
    int rows, width, ld;
    cudaStream_t st;
    float* data() const { return base + guard; }
    int size() const { return 2 * guard + ld * rows; }
    void poison() const { check(cudaMemsetAsync(base, 0xff, size() * sizeof(float), st)); }
    std::vector<float> read() const {
        check(cudaStreamSynchronize(st));
        std::vector<float> raw(size()), y;
        check(cudaMemcpy(raw.data(), base, raw.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < size(); ++i) {
            if (i >= guard && i < guard + ld * rows && (i - guard) % ld < width) {
                require(std::isfinite(raw[i]), "missing or non-finite output");
                y.push_back(raw[i]);
            } else {
                uint32_t bits;
                std::memcpy(&bits, &raw[i], sizeof(bits));
                require(bits == 0xffffffffu, "stride or guard corrupted");
            }
        }
        return y;
    }
};

void verify_graph(cudaGraph_t graph, const core::DenseLaunch& launch, int want, int bands, int chunks, int smem) {
    require(launch.function && launch.chunks == chunks && launch.fixed_k2 == want &&
            launch.dynamic_bytes == smem, "wrong Dense dispatch");
    // Check both the submitted runtime stub and the actual captured nodes.
    // CUDA can return an opaque function handle for a graph node.
    static const void* stubs[15]{};
    static const void* nodes[15]{};
    auto identity = [&](const void** known, const void* fn) {
        require(fn && (!known[want] || known[want] == fn), "unstable function");
        for (int i : {0, 8, 10, 14}) require(i == want || known[i] != fn, "aliased functions");
        known[want] = fn;
    };
    identity(stubs, launch.function);
    size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count));
    std::vector<cudaGraphNode_t> list(count);
    check(cudaGraphGetNodes(graph, list.data(), &count));
    int hits = 0;
    for (auto node : list) {
        cudaGraphNodeType type;
        check(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams params{};
        check(cudaGraphKernelNodeGetParams(node, &params));
        if (!params.sharedMemBytes) continue;
        require(params.gridDim.x == unsigned(bands) && params.blockDim.x == 256 &&
                params.sharedMemBytes == unsigned(smem), "graph geometry");
        identity(nodes, params.func);
        ++hits;
    }
    require(hits == chunks, "graph chunk count");
}

void run(const Projection& p, int rows, int sms, cudaStream_t st) {
    Buffers mem;
    std::mt19937 rng(175 + rows);
    std::vector<float> x(p.in * rows);
    for (auto& v : x) v = (int(rng() % 65536) - 32768) / 32768.f;
    const auto* dx = mem.upload(x);
    std::vector<bk::Exl3DenseSlice> slices;
    const auto ref = reference(p, rows, x, slices, mem, rng);
    const int n = int(slices.size()), width = int(ref.size()) / rows;
    Output out{nullptr, rows, width, width + 17, st};
    out.base = static_cast<float*>(mem.alloc(out.size() * sizeof(float)));
    void* scratch = mem.alloc(bk::exl3_dense_scratch_bytes(p.in, width, rows, n));
    out.poison();
    bk::exl3_dense_gemv(p.in, n, slices.data(), dx, out.data(), out.ld, rows, scratch, st);
    const auto baseline = out.read();
    const double error = exl3_ab::l2(ref, baseline);

    cudaGraphExec_t exec[4]{};
    const int chunks = (rows + 7) / 8;
    const int smem = std::min(p.in / 128, 16) * 128 * p.k2;
    for (int i = 0; i < 5; ++i) {
        const char* mode = exl3_ab::modes[i];
        const bool enabled = core::dense_enabled(core::parse(mode), 120, sms, true, true, DenseNano{});
        const int want = p.eligible && rows <= 4 && (i == 1 || i == 3) ? p.k2 : 0;
        auto invoke = [&] {
            return core::dense_gemv(p.in, n, slices.data(), dx, out.data(), out.ld, rows, scratch, st, enabled);
        };
        out.poison();
        const auto direct = invoke();
        identical(baseline, out.read());
        cudaGraph_t graph{};
        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const auto captured = invoke();
        check(cudaStreamEndCapture(st, &graph));
        require(captured.function == direct.function && direct.fixed_k2 == want &&
                direct.dynamic_bytes == smem && direct.chunks == chunks, "direct/capture mismatch");
        verify_graph(graph, captured, want, width / 16, chunks, smem);
        cudaGraphExec_t instance{};
        check(cudaGraphInstantiate(&instance, graph, 0));
        check(cudaGraphDestroy(graph));
        for (int replay = 0; replay < 2; ++replay) {
            out.poison();
            check(cudaGraphLaunch(instance, st));
            identical(baseline, out.read());
        }
        const char* symbol = nullptr;
        check(cudaFuncGetName(&symbol, direct.function));
        require(symbol && std::strstr(symbol, want ? "exl3_dense_window_kernel" : "exl3_dense_1band_smem_multi_kernel"),
                "unexpected Dense symbol");
        cudaFuncAttributes a{};
        check(cudaFuncGetAttributes(&a, direct.function));
        std::printf("EXL3 dense mode=%s in=%d out=%d slices=%d mixed=%d rows=%d k2=%d fixed=%d chunks=%d "
                    "fn=%p symbol=%s regs=%d local_B=%zu static_B=%zu dynamic_B=%d bitwise=1 guards=1 replay=2 l2=%.9g\n",
                    mode ? mode : "default", p.in, width, n, int(p.mixed), rows, p.k2, want, chunks,
                    direct.function, symbol, a.numRegs, a.localSizeBytes, a.sharedSizeBytes, smem, error);
        if (i < 4) exec[i] = instance;
        else check(cudaGraphExecDestroy(instance));
    }

    // Time the full warmed GEMV graph, excluding poisoning and readback.
    cudaEvent_t begin{}, end{};
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    float samples[4][7];
    for (int round = 0; round < 7; ++round) {
        for (int j = 0; j < 4; ++j) {
            const int i = (round + j) % 4;
            out.poison();
            check(cudaEventRecord(begin, st));
            check(cudaGraphLaunch(exec[i], st));
            check(cudaEventRecord(end, st));
            check(cudaEventSynchronize(end));
            check(cudaEventElapsedTime(&samples[i][round], begin, end));
            require(std::isfinite(samples[i][round]) && samples[i][round] > 0, "elapsed time");
            if (round == 6) identical(baseline, out.read());
        }
    }
    for (auto e : exec) check(cudaGraphExecDestroy(e));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    for (auto& v : samples) std::sort(v, v + 7);
    std::printf("EXL3 dense timing in=%d out=%d slices=%d mixed=%d rows=%d k2=%d rounds=7 median_ms "
                "default=%.6f short=%.6f pipeline=%.6f both=%.6f\n",
                p.in, width, n, int(p.mixed), rows, p.k2, samples[0][3], samples[1][3], samples[2][3], samples[3][3]);
}
}  // namespace

int main() try {
    int count = 0;
    const auto rc = cudaGetDeviceCount(&count);
    if (rc == cudaErrorNoDevice || rc == cudaErrorInsufficientDriver) return 77;
    check(rc);
    if (!count) return 77;
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 0 || prop.multiProcessorCount <= 64) return 77;
    cudaStream_t st{};
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    auto test = [&](Projection p, int rows) { run(p, rows, prop.multiProcessorCount, st); };
    for (int rows : {1, 2, 3, 4}) {
        test({3072, {3072, 9216, 4608, 1536}, 14}, rows);
        test({3072, {4096, 256, 256}, 14}, rows);
        test({3072, {4096}, 10}, rows);
        test({4096, {3072}, 8}, rows);
    }
    for (int rows : {1, 2}) {
        test({1536, {3072}, 14}, rows);
        test({3072, {12288}, 14}, rows);
        test({12288, {3072}, 14}, rows);
        test({3072, {4096}, 14}, rows);
        test({4096, {3072}, 14}, rows);
        test({3072, {3072, 9216, 4608, 1536}, 10}, rows);
        test({3072, {4096, 256, 256}, 8}, rows);
        test({3072, {262144}, 8}, rows);
    }
    test({3072, {262144}, 14}, 1);
    test({3072, {262144}, 10}, 1);
    for (int rows : {5, 8, 9, 12}) test({3072, {4096}, 14}, rows);
    test({3072, {3072, 9216, 4608, 1536}, 14, false, true}, 2);
    test({3072, {4096}, 12, false}, 1);
    test({9216, {3072}, 14, false}, 2);
    test({6144, {3072}, 14, false}, 1);
    check(cudaStreamDestroy(st));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXL3 Dense A/B failed: %s\n", e.what());
    return 1;
}
