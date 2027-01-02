// Synthetic prompt products through PromptPath, without a model or weight files.
#include "exl3_core_ab.hpp"
#include "exl3_report.hpp"
#include "exl3_prompt_case.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"
#include <cuda.h>

namespace basalt::models::mistral5 {
namespace pc = kernels::exl3_core;
using exl3_ab::require;
using exl3_ab::check;
using exl3_test::report;

static void driver(CUresult rc) {
    require(rc == CUDA_SUCCESS, "driver graph inspection");
}

static void inspect(cudaGraph_t graph, const pc::PromptStats& a, int tiles) {
    size_t n = 0;
    check(cudaGraphGetNodes(graph, nullptr, &n));
    std::vector<cudaGraphNode_t> nodes(n);
    check(cudaGraphGetNodes(graph, nodes.data(), &n));
    int dq = 0, act = 0;
    std::vector<unsigned> grids;
    constexpr int gdp_tiles = (3072 / 128) * (18432 / 128);
    for (auto node : nodes) {
        cudaGraphNodeType type;
        check(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) continue;
        CUDA_KERNEL_NODE_PARAMS p{};
        driver(cuGraphKernelNodeGetParams(node, &p));
        if (!p.func) driver(cuKernelGetFunction(&p.func, p.kern));
        const char* name = nullptr;
        driver(cuFuncGetName(&name, p.func));
        if (std::strstr(name, "exl3_dequant_kernel")) {
            ++dq;
            if (tiles == gdp_tiles) {
                require(p.blockDimX == 512 && std::strstr(name, "ILi14E"), "GDP DQ kernel");
                grids.push_back(p.gridDimX);
            }
            if (a.batch) require(p.gridDimX == unsigned(tiles) && p.blockDimX == 512 &&
                                 std::strstr(name, "ILi14E"), "batch launch geometry");
        } else if (std::strstr(name, "exl3_prompt_relu2_half_kernel")) ++act;
        else continue;
        int regs, local, shared;
        driver(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, p.func));
        driver(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, p.func));
        driver(cuFuncGetAttribute(&shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, p.func));
        report("EXL3 products symbol=%s grid=%u regs=%d local_B=%d static_B=%d dynamic_B=%u\n",
                    name, p.gridDimX, regs, local, shared, p.sharedMemBytes);
    }
    if (tiles == gdp_tiles) {
        std::sort(grids.begin(), grids.end());
        require(grids == std::vector<unsigned>{288, 576, 864, 1728}, "GDP per-slice geometry");
    }
    require(dq == a.single + a.batch && act == a.activated, "graph counters");
}

struct Exl3SessionFixture {
    Mistral5Model m;
    std::mt19937 rng{176};
    template<class T>
    T* upload(const std::vector<T>& v) {
        auto* p = static_cast<T*>(m.device_buf(v.size() * sizeof(T)));
        require(p, "device memory");
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }

    // Independent FP64 checks on the first and last 128 outputs of
    // every slice for the first and last token. Compare all bits elsewhere.
    std::vector<double> ref;
    std::vector<size_t> offsets;
    Mx8 matrix(int k, std::vector<int> widths, const std::vector<float>& x, bool mixed) {
        Mx8 w{};
        w.K = k;
        for (int n : widths) w.rows += n;
        int col = 0;
        for (int n : widths) {
            const int type = mixed && col + n == w.rows ? 170 : 174;
            std::vector<uint32_t> codes(kernels::cpu::exl3_matrix_bytes(type, k, n) / 4);
            for (auto& v : codes) v = rng();
            std::vector<uint16_t> scales(k + n);
            for (auto& v : scales) v = kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * (64 + rng() % 32) / 1024.f);
            auto* s = upload(scales);
            w.exl3[w.exl3_n++] = {upload(codes), s, s + k, type, n};
            if (!x.empty()) for (int b : {0, n - 128}) {
                std::vector<float> inner(128 * k);
                auto* raw = reinterpret_cast<const uint8_t*>(codes.data());
                kernels::cpu::exl3_dequant_inner(type, raw + kernels::cpu::exl3_matrix_bytes(type, k, b),
                                                 k, 128, inner.data());
                auto* su = reinterpret_cast<const uint8_t*>(scales.data());
                for (size_t t : {size_t(0), x.size() / k - 1}) {
                    std::vector<double> input(x.begin() + t * k, x.begin() + (t + 1) * k);
                    offsets.push_back(t * w.rows + col + b);
                    ref.resize(ref.size() + 128);
                    exl3_reference::matrix_d(inner, su, su + 2 * (k + b), k, 128, input.data(), ref.data() + ref.size() - 128);
                }
            }
            col += n;
        }
        return w;
    }

    void extremes(cudaStream_t st) {
        std::vector<float> x(4099);
        for (auto& v : x) v = (int(rng() % 65536) - 32768) / 1024.f;
        x[0] = -INFINITY; x[1] = INFINITY; x[2] = NAN; x[3] = -0.f; x[4] = 0.f;
        x[5] = 1.e-8f; x.back() = 3.4e38f;
        auto* src = upload(x);
        auto* tmp = upload(x);
        std::vector<uint16_t> a(x.size() + 2, 0x5555), b = a;
        auto* old = upload(a);
        auto* fused = upload(b);
        for (float cap : {16.f, 7.5f, 512.f}) {
            relu2(src, tmp, x.size(), cap, st);
            kernels::exl3_f32_to_f16(tmp, old + 1, x.size(), st);
            exl3_prompt_relu2_half(src, fused + 1, x.size(), cap, st);
            check(cudaStreamSynchronize(st));
            check(cudaMemcpy(a.data(), old, a.size() * 2, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(b.data(), fused, b.size() * 2, cudaMemcpyDeviceToHost));
            require(a == b && b.front() == 0x5555 && b.back() == 0x5555, "activation tail");
            report("EXL3 products activation n=4099 cap=%g bits=ok guards=ok\n", cap);
        }
    }

    void run(const char* label, int rows, int k, std::vector<int> widths, bool limited = false,
             bool mixed = false, bool ffn = false) {
        auto& g = m.pack_.geo;
        g = exl3_case::geometry(false);
        g.n_moe = 1;
        g.exl3_dense = true;
        g.n_vocab = 262144;
        g.blocks.push_back({0, 0, Kind::Gdp, 0});
        auto& layer = m.pack_.experts.emplace_back();
        layer.gu_type = layer.d_type = 166;
        layer.blob_bytes = g.ex_blob_bytes = pc::blob_bytes;
        m.local_geo_ = g;
        m.tier_ = std::make_unique<core::ExpertTier>(core::ExpertTierSpec{});
        check(cudaStreamCreate(&m.stream_[0]));
        auto st = m.stream_[0];
        m.prompt_ = std::make_unique<PromptPath>(m);
        auto& path = m.prompt();
        std::string error;
        if (!path.init(error)) throw std::runtime_error(error);
        path.rows_ = 512;
        check(path.alloc_all());
        if (ffn && !limited) extremes(st);
        std::vector<float> x(rows * k);
        for (auto& v : x) v = (int(rng() % 2048) - 1024) / 1024.f;
        const auto w = matrix(k, widths, ffn ? std::vector<float>{} : x, mixed);
        const auto down = ffn ? matrix(widths.front(), {3072}, {}, false) : Mx8{};
        auto* input = upload(x);
        if (ffn) check(cudaMemcpy(path.work().xf, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        const bool eh = k == 6144;
        if (limited) {
            if (ffn) path.pipeline_verified_ = path.swizzle_verified_ = false;
            else if (eh) path.dq_bytes_ = 18 << 20;
            else path.exl3_prod_bytes_ = size_t(w.rows) * k * 2 - 1;
        }
        // Independently restore every slice with the original entry and
        // compare the complete concatenation, including both sides of joins.
        const bool grouped = !ffn && !eh && !mixed && !limited;
        const size_t elements = size_t(k) * w.rows;
        auto* bank = reinterpret_cast<uint16_t*>(path.exl3_gemm_prod_);
        std::vector<uint16_t> restored;
        if (grouped) {
            restored.resize(elements);
            size_t start = 0;
            for (int j = 0; j < w.exl3_n; ++j) {
                const auto& s = w.exl3[j];
                kernels::exl3_dequant_slice_f16(s.type, k, s.n_out, s.trellis, s.suh, s.svh, path.dq_, st);
                check(cudaStreamSynchronize(st));
                const size_t n = size_t(k) * s.n_out;
                check(cudaMemcpy(restored.data() + start, path.dq_, 2 * n, cudaMemcpyDeviceToHost));
                start += n;
            }
            if (w.exl3_n == 4) {
                // Keep the old full-group DQ bit test out of product dispatch.
                check(cudaMemsetAsync(bank, 0x55, (elements + 128) * 2, st));
                pc::prompt_dequant(w.exl3, 4, bank, st);
                check(cudaStreamSynchronize(st));
                std::vector<uint16_t> actual(elements + 128);
                check(cudaMemcpy(actual.data(), bank, actual.size() * 2, cudaMemcpyDeviceToHost));
                require(std::equal(restored.begin(), restored.end(), actual.begin()), "full GDP DQ bits");
                require(std::all_of(actual.begin() + elements, actual.end(),
                                    [](uint16_t v) { return v == 0x5555; }), "full GDP DQ guard");
                report("EXL3 products legacy_gdp_dq rows=%d bits=ok guards=ok\n", rows);
            }
        }
        const size_t size = size_t(rows) * (ffn ? 3072 : w.rows);
        std::vector<float> raw(size + 128), baseline;
        auto* output = upload(raw);
        auto poison = [&] {
            check(cudaMemsetAsync(output, 0xff, raw.size() * 4, st));
            if (grouped) check(cudaMemsetAsync(bank, 0x55, (elements + 128) * 2, st));
        };
        auto read = [&] {
            check(cudaStreamSynchronize(st));
            check(cudaMemcpy(raw.data(), output, raw.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < raw.size(); ++i) {
                if (i >= 64 && i < size + 64) require(std::isfinite(raw[i]), "missing output");
                else {
                    uint32_t bits;
                    std::memcpy(&bits, &raw[i], 4);
                    require(bits == 0xffffffffu, "output guard");
                }
            }
            std::vector<float> got(raw.begin() + 64, raw.end() - 64);
            if (baseline.empty()) {
                baseline = got;
                if (!ffn) {
                    std::vector<float> sample;
                    for (auto off : offsets) sample.insert(sample.end(), got.begin() + off, got.begin() + off + 128);
                    report("EXL3 products case=%s fp64_l2=%g\n", label, exl3_ab::l2(ref, sample));
                }
            } else exl3_ab::identical(baseline, got);
        };

        cudaGraphExec_t exec[5]{};
        const char* modes[] = {nullptr, "short", "pipeline", "both", "unknown"};
        for (int i = 0; i < 5; ++i) {
            exl3_ab::select(modes[i]);
            const bool hit = i == 3 || i == (rows <= 256 ? 1 : 2);
            const bool batch = hit && grouped && w.exl3_n == 3;
            const bool reuse = hit && eh && rows > 256 && !limited;
            auto submit = [&] {
                path.products = {pc::requested(), st};
                if (ffn) path.mlp(w, down, rows, output + 64, st);
                else path.mx8(w, input, rows, output + 64, st);
                return path.products.stats;
            };
            auto verify = [&](pc::PromptStats a) {
                require(a.batch == int(batch) && a.slices == (batch ? w.exl3_n : 0) &&
                        a.reused == int(reuse) && a.activated == int(ffn && hit), "dispatch");
                const int single = ffn ? (limited ? 5 : 2) : eh ? (limited ? 4 : rows <= 256 || reuse ? 1 : 2)
                                                               : batch ? 0 : w.exl3_n;
                require(a.single == single, "single DQ");
                require(a.gemms == single + a.slices + int(reuse), "GEMM submissions");
            };
            poison();
            verify(submit());
            read();
            if (grouped) {
                std::vector<uint16_t> actual(elements + 128);
                check(cudaMemcpy(actual.data(), bank, actual.size() * 2, cudaMemcpyDeviceToHost));
                if (batch) require(std::equal(restored.begin(), restored.end(), actual.begin()), "DQ bits");
                require(std::all_of(actual.begin() + (batch ? elements : 0), actual.end(),
                                    [](uint16_t v) { return v == 0x5555; }), "DQ guard");
            }
            check(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            const auto a = submit();
            cudaGraph_t graph{};
            check(cudaStreamEndCapture(st, &graph));
            verify(a);
            inspect(graph, a, k / 128 * (w.rows / 128));
            check(cudaGraphInstantiate(&exec[i], graph, 0));
            check(cudaGraphDestroy(graph));
            for (int replay = 0; replay < 2; ++replay) {
                poison();
                check(cudaGraphLaunch(exec[i], st));
                read();
            }
            report("EXL3 products case=%s rows=%d mode=%s single_dq=%d batch_dq=%d batch_slices=%d "
                        "reuse_skip=%d fused_act=%d gemms=%d direct=ok replay=2 bits=ok guards=ok\n",
                        label, rows, i ? modes[i] : "off", a.single, a.batch, a.slices, a.reused, a.activated, a.gemms);
        }
        cudaEvent_t start, stop;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
        float times[5][7];
        for (int round = 0; round < 7; ++round) {
            for (int j = 0; j < 5; ++j) {
                const int i = (round + j) % 5;
                check(cudaEventRecord(start, st));
                check(cudaGraphLaunch(exec[i], st));
                check(cudaEventRecord(stop, st));
                check(cudaEventSynchronize(stop));
                check(cudaEventElapsedTime(&times[i][round], start, stop));
                if (round == 6) read();
            }
        }
        for (auto e : exec) check(cudaGraphExecDestroy(e));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(stop));
        for (auto& t : times) std::sort(t, t + 7);
        report("EXL3 products timing case=%s rows=%d rounds=7 median_ms off=%g short=%g pipeline=%g both=%g unknown=%g\n",
                    label, rows, times[0][3], times[1][3], times[2][3], times[3][3], times[4][3]);
        exl3_ab::select(nullptr);
    }
};
}  // namespace basalt::models::mistral5

int main() try {
    using basalt::models::mistral5::Exl3SessionFixture;
    int count = 0;
    const auto rc = cudaGetDeviceCount(&count);
    if (rc == cudaErrorNoDevice || rc == cudaErrorInsufficientDriver) return 77;
    exl3_ab::check(rc);
    if (!count) return 77;
    cudaDeviceProp prop{};
    exl3_ab::check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 0 || prop.multiProcessorCount <= 64) return 77;
    for (const char* key : {"KESTREL_EXL3_PREFILL", "KESTREL_EXL3_GROUPED_GEMM"}) {
#ifdef _WIN32
        exl3_ab::require(!_putenv_s(key, ""), "clear strategy");
#else
        exl3_ab::require(!unsetenv(key), "clear strategy");
#endif
    }
    for (int n : {256, 257, 512}) {
        Exl3SessionFixture{}.run("gdp", n, 3072, {3072, 9216, 4608, 1536});
        Exl3SessionFixture{}.run("sdsa", n, 3072, {4096, 256, 256});
    }
    Exl3SessionFixture{}.run("limited", 512, 3072, {3072, 9216, 4608, 1536}, true);
    Exl3SessionFixture{}.run("mixed", 257, 3072, {4096, 256, 256}, false, true);
    Exl3SessionFixture{}.run("eh", 511, 6144, {3072});
    Exl3SessionFixture{}.run("eh_one", 256, 6144, {3072});
    Exl3SessionFixture{}.run("eh_split", 511, 6144, {3072}, true);
    Exl3SessionFixture{}.run("shared", 256, 3072, {4096}, false, false, true);
    Exl3SessionFixture{}.run("early_strip", 512, 3072, {12288}, true, false, true);
    exl3_test::report("EXL3 products cases=13 modes=5 activation=3\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
