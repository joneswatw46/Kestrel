// Exercise the real uniform prompt path, including sort, trellis reconstruction,
// activation and destination scatter. Only the layer inputs are synthetic.
#include "exl3_prompt_case.hpp"
#include "exl3_core_ab.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/cublas_library.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/prompt_exl3_batch.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace basalt::models::mistral5 {

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static void mode(const char* value) {
#ifdef _WIN32
    if (_putenv_s("KESTREL_EXL3_PREFILL", value ? value : "") || _putenv_s("KESTREL_EXL3_GROUPED_GEMM", ""))
#else
    const int rc = value ? setenv("KESTREL_EXL3_PREFILL", value, 1) : unsetenv("KESTREL_EXL3_PREFILL");
    if (rc || unsetenv("KESTREL_EXL3_GROUPED_GEMM"))
#endif
        throw std::runtime_error("cannot select expert GEMM mode");
}

struct Exl3SessionFixture {
    Mistral5Model m;

    template<class T>
    T* upload(const std::vector<T>& src) {
        const size_t bytes = src.size() * sizeof(T);
        auto* p = static_cast<T*>(m.device_buf(bytes));
        if (!p) throw std::runtime_error("allocation failed");
        check(cudaMemcpy(p, src.data(), bytes, cudaMemcpyHostToDevice));
        return p;
    }

    // Isolate the vectorized cast from any change in cuBLAS reduction order.
    void check_activation(PromptPath& path, cudaStream_t st, int width, int rows) {
        std::vector<float> x(rows * width);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (int(i % 65537) - 32768) / 1024.f;
        const float* input = upload(x);
        std::vector<uint16_t> ref(x.size()), got(x.size());
        for (float cap : {16.f, 7.5f}) {
            expert_half(input, nullptr, path.exl3_gemm_act_, rows, width, cap, st);
            check(cudaStreamSynchronize(st));
            check(cudaMemcpy(ref.data(), path.exl3_gemm_act_, ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            check(cudaMemsetAsync(path.exl3_gemm_act_, 0xff, got.size() * sizeof(uint16_t), st));
            expert_wave_activation(input, path.exl3_gemm_act_, rows, width, cap, st);
            check(cudaStreamSynchronize(st));
            check(cudaMemcpy(got.data(), path.exl3_gemm_act_, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (ref != got) throw std::runtime_error("activation differs from expert_half");
            check(cudaMemsetAsync(path.exl3_gemm_act_, 0xff, got.size() * sizeof(uint16_t), st));
            expert_pipeline_activation(input, path.exl3_gemm_act_, rows, width, cap, st);
            check(cudaStreamSynchronize(st));
            check(cudaMemcpy(got.data(), path.exl3_gemm_act_, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (ref != got) throw std::runtime_error("pipeline activation differs from expert_half");
        }
        cudaEvent_t begin{}, end{};
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
        float ms[3][7];
        for (int i = 0; i < 7; ++i) {
            for (int j = 0; j < 3; ++j) {
                const int k = (i + j) % 3;
                check(cudaEventRecord(begin, st));
                if (k == 2) expert_pipeline_activation(input, path.exl3_gemm_act_, rows, width, 16.f, st);
                else if (k) expert_half(input, nullptr, path.exl3_gemm_act_, rows, width, 16.f, st);
                else expert_wave_activation(input, path.exl3_gemm_act_, rows, width, 16.f, st);
                check(cudaEventRecord(end, st));
                check(cudaEventSynchronize(end));
                check(cudaEventElapsedTime(&ms[k][i], begin, end));
            }
        }
        check(cudaEventDestroy(begin));
        check(cudaEventDestroy(end));
        for (auto& samples : ms) std::sort(samples, samples + 7);
        std::printf("EXL3 activation rows=%d median_ms vector=%.4f scalar=%.4f pipeline=%.4f\n", rows, ms[0][3], ms[1][3], ms[2][3]);
    }

    void check_ffn(PromptPath& path, cudaStream_t st, int rows, int width) {
        const auto& g = m.geo();
        const int d = g.n_embd;
        auto& w = path.work();
        if (w.lat != w.ffh) throw std::runtime_error("expected packed latent");
        uint32_t seed = 310;
        auto matrix = [&](int out, int k) {
            Mx8 a;
            a.K = k;
            a.rows = out;
            a.exl3_n = 1;
            std::vector<uint16_t> codes(kernels::cpu::exl3_matrix_bytes(166, k, out) / 2);
            for (auto& c : codes) {
                seed = seed * 1664525u + 1013904223u;
                c = uint16_t(seed >> 16);
            }
            std::vector<uint16_t> scales(out + k);
            for (size_t i = 0; i < scales.size(); ++i)
                scales[i] = kernels::f16_from_f32((i % 3 ? 1.f : -1.f) * (0.0625f + (i % 7) / 512.f));
            auto* scale = upload(scales);
            a.exl3[0] = {upload(codes), scale, scale + k, 166, out};
            return a;
        };
        const auto up = matrix(width, d), down = matrix(d, width);
        const size_t n = (size_t) rows * d;
        std::vector<float> x(n), ref(n), got(n);
        for (size_t i = 0; i < n; ++i) x[i] = (int(i % 127) - 63) / 128.f;
        check(cudaMemcpyAsync(w.xf, x.data(), n * sizeof(float), cudaMemcpyHostToDevice, st));
        check(cudaMemsetAsync(w.routed, 0x35, n * sizeof(float), st));
        check(cudaMemsetAsync(w.lat, 0x42, (size_t) rows * g.n_latent * sizeof(float), st));
        auto invoke = [&] { path.mlp(up, down, rows, w.upd, st); };
        for (int i = 0; i < 2; ++i) {
            mode(i ? nullptr : "tile");
            PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st}, [](PrefillStage) {});
            check(cudaMemsetAsync(w.upd, 0xff, n * sizeof(float), st));
            invoke();
            check(cudaMemcpyAsync(i ? got.data() : ref.data(), w.upd, n * sizeof(float), cudaMemcpyDeviceToHost, st));
            check(cudaStreamSynchronize(st));
            if (i ? clock.dense_dequants != 2 : clock.dense_dequants <= 2)
                throw std::runtime_error("FFN reconstruction count");
            std::printf("EXL3 FFN rows=%d width=%d mode=%s dequants=%d\n",
                        rows, width, i ? "default" : "tile", clock.dense_dequants);
        }
        double error = 0, energy = 0;
        for (size_t i = 0; i < n; ++i) {
            const double delta = double(ref[i]) - got[i];
            error += delta * delta;
            energy += double(ref[i]) * ref[i];
        }
        if (!(energy > 0 && std::isfinite(energy) && error <= 4e-6 * energy))
            throw std::runtime_error("FFN relative L2");
        auto intact = [&](float* ptr, size_t count, uint8_t value) {
            std::vector<uint8_t> bytes(count * sizeof(float));
            check(cudaMemcpy(bytes.data(), ptr, bytes.size(), cudaMemcpyDeviceToHost));
            if (!std::all_of(bytes.begin(), bytes.end(), [=](uint8_t b) { return b == value; }))
                throw std::runtime_error("FFN clobbered live data");
        };
        intact(w.routed, n, 0x35);
        intact(w.lat, (size_t) rows * g.n_latent, 0x42);
        cudaEvent_t a{}, b{};
        check(cudaEventCreate(&a));
        check(cudaEventCreate(&b));
        float times[2][7];
        for (int i = 0; i < 7; ++i) {
            for (int j = 0; j < 2; ++j) {
                const int k = (i + j) % 2;
                mode(k ? nullptr : "tile");
                check(cudaEventRecord(a, st));
                invoke();
                check(cudaEventRecord(b, st));
                check(cudaEventSynchronize(b));
                check(cudaEventElapsedTime(&times[k][i], a, b));
            }
        }
        check(cudaEventDestroy(a));
        check(cudaEventDestroy(b));
        for (auto& t : times) std::sort(t, t + 7);
        std::printf("EXL3 FFN rows=%d width=%d rel_l2=%g median_ms strips=%.4f full=%.4f\n",
                    rows, width, std::sqrt(error / energy), times[0][3], times[1][3]);
    }

    exl3_ab::ShortRefs prepare(int rows, const std::vector<float>* inputs = nullptr) {
        exl3_ab::ShortRefs refs;
        auto& g = m.pack_.geo;
        g = exl3_case::geometry(false);
        g.n_moe = 1;
        g.exl3_dense = true;
        g.blocks.push_back({0, 0, Kind::Gdp, 0});
        const int d = g.n_latent, f = g.n_ff_exp, type = g.ex_gu_type;
        auto& layer = m.pack_.experts.emplace_back();
        layer.gu_type = layer.d_type = type;
        layer.blob_bytes = g.ex_blob_bytes = kernels::cpu::exl3_gateless_blob_bytes(type, type, d, f);
        m.local_geo_ = g;
        m.tier_ = std::make_unique<core::ExpertTier>(core::ExpertTierSpec{});
        check(cudaStreamCreate(&m.stream_[0]));
        m.prompt_ = std::make_unique<PromptPath>(m);
        auto& path = m.prompt();
        std::string err;
        if (!path.init(err)) throw std::runtime_error(err);
        path.rows_ = prompt_exl3_buf_rows(rows);
        check(path.alloc_all());

        // Distinct up/down matrices and distinct experts catch stride or permutation errors.
        std::vector<uint16_t> blob(g.ex_blob_bytes / 2);
        const size_t codes = blob.size() - kernels::cpu::exl3_gateless_vec_bytes(d, f) / 2;
        // Vary both scale axes and signs. A constant cannot catch a
        // transposed scale vector or an incorrect down offset.
        for (size_t i = codes; i < blob.size(); ++i) {
            const float v = 0.09375f + float(i % 13) / 256.f;
            blob[i] = kernels::f16_from_f32(i % 5 ? v : -v);
        }
        uint32_t seed = 23;
        for (int e = 0; e < g.n_expert; ++e) {
            for (size_t i = 0; i < codes; ++i) {
                seed = seed * 1664525u + 1013904223u;
                blob[i] = uint16_t(seed >> 16);
            }
            if (inputs && e % exl3_ab::expert_stride == 0 && e / exl3_ab::expert_stride < int(refs.size()))
                refs[e / exl3_ab::expert_stride] = exl3_ab::reference(blob, *inputs);
            path.up_h_.push_back(upload(blob));
        }
        check(cudaMemcpy(path.up_ptrs_, path.up_h_.data(), g.n_expert * sizeof(void*), cudaMemcpyHostToDevice));
        return refs;
    }

    void decode_ab(const std::vector<unsigned long long>& experts, const exl3_ab::ShortRefs& refs,
                   const std::vector<float>& x, const float* lat, float* storage) {
        namespace ab = exl3_ab;
        namespace ec = kernels::exl3_core;
        constexpr int d = 768, f = 4096, groups = 10;
        const auto st = m.stream();
        auto* scratch = static_cast<uint8_t*>(m.prompt().exl3_scr_);
        const auto layout = expert_layout_for(m.geo());
        for (bool mixed : {false, true}) {
            ExpertLayer layer;
            layer.gu_type = layer.d_type = 166;
            layer.blob_bytes = ec::blob_bytes;
            std::vector<kernels::Exl3GatelessDesc> table;
            size_t bytes = 0;
            for (int e = 0; e < m.geo().n_expert; ++e) {
                const int type = mixed && e == ab::expert_stride ? 164 : 166;
                layer.expert_gu_type.push_back(type);
                layer.expert_up_type.push_back(type);
                layer.expert_d_type.push_back(166);
                layer.expert_off.push_back(bytes);
                layer.expert_bytes.push_back(kernels::cpu::exl3_gateless_blob_bytes(type, 166, d, f));
                bytes += layer.expert_bytes.back();
                table.push_back(kernels::exl3_gateless_desc(type, 166, d, f));
            }
            const bool uniform = ec::decode_layout(layer, table, m.geo().n_expert);
            ab::require(uniform == !mixed, "v8 metadata");
            const auto desc = upload(table);
            auto ptrs = experts;
            std::vector<double> alt;
            if (mixed) {
                // A real 2-bit up / 3-bit down blob, with shifted vectors.
                std::vector<uint16_t> blob(layer.expert_bytes[ab::expert_stride] / 2);
                const auto* src = reinterpret_cast<const uint8_t*>(experts[1]) + ec::blob_bytes - blob.size() * 2;
                check(cudaMemcpy(blob.data(), src, blob.size() * 2, cudaMemcpyDeviceToHost));
                alt = ab::reference(blob, x, 164);
                ptrs[1] = reinterpret_cast<unsigned long long>(upload(blob));
            }
            for (int rows : {1, 2, 4, 5, 8, 9, 17}) {
                const int pairs = groups * rows;
                std::vector<int32_t> ids(pairs), dst(pairs), tokens(pairs), starts;
                std::vector<double> oracle(size_t(pairs) * d);
                for (int e = 0; e < groups; ++e) {
                    starts.push_back(e * rows);
                    const auto& ref = mixed && e == 1 ? alt : refs[e];
                    for (int r = 0; r < rows; ++r) {
                        const int j = e * rows + r;
                        tokens[j] = rows - 1 - r;
                        dst[j] = tokens[j] * groups + groups - 1 - e;
                        ids[dst[j]] = e * ab::expert_stride;
                        std::copy_n(ref.data() + tokens[j] * d, d, oracle.data() + dst[j] * d);
                    }
                }
                starts.push_back(pairs);
                auto addresses = ptrs;
                if (rows == 17) {
                    starts.insert(starts.begin() + 3, starts[3]);
                    addresses.insert(addresses.begin() + 3, 0ull);
                }
                const int ng = int(addresses.size());
                const auto tab = upload(addresses);
                const auto bounds = upload(starts), tok = upload(tokens), scatter = upload(dst);
                const auto count = upload(std::vector<int32_t>{ng}), expert_ids = upload(ids);
                const ab::Output out{storage, size_t(pairs) * d, st};
                ec::Mode mode{};
                auto invoke = [&] {
                    return kernels::exl3_expert_grouped_gateless_v8_dev(
                        d, f, desc, expert_ids, tab, bounds, count, scatter, tok, ng, pairs, lat, scratch,
                        out.data(), st, rows == 17 ? 3 : 0, 16.f, mode, uniform);
                };
                const auto plane = [=](size_t n) {
                    return pairs * n * 4 + ((pairs * (n / 128) * 4 + 255) & ~size_t(255));
                };
                const size_t up = plane(d), down = up + pairs * f * 4 + plane(f);
                const size_t size = kernels::native_expert_scratch_bytes(layout, pairs);
                ab::require(down + pairs * d * 4 <= size, "v8 scratch");
                std::vector<float> baseline, projections;
                auto poison = [&] {
                    out.poison();
                    check(cudaMemsetAsync(scratch, 0xff, size, st));
                };
                auto compare = [&](bool first) {
                    auto y = out.read();
                    std::vector<float> raw(pairs * (f + d));
                    check(cudaMemcpy(raw.data(), scratch + up, pairs * f * 4, cudaMemcpyDeviceToHost));
                    check(cudaMemcpy(raw.data() + pairs * f, scratch + down, pairs * d * 4, cudaMemcpyDeviceToHost));
                    for (float v : raw) ab::require(std::isfinite(v), "v8 projection hole");
                    if (first) {
                        projections = raw;
                        baseline = y;
                        std::printf("EXL3 v8 rows=%d mixed=%d oracle=cpu-fp64 rel_l2=%g\n", rows, int(mixed), ab::l2(oracle, y));
                    }
                    ab::identical(projections, raw);
                    ab::identical(baseline, y);
                };
                for (int k = 0; k < 5; ++k) {
                    mode = ec::parse(ab::modes[k]);
                    const bool fixed = !mixed && (k == 1 || k == 3);
                    poison();
                    ab::V8Trace trace(fixed);
                    if (!k) {
                        // The original descriptor-table entry point is the control.
                        kernels::exl3_expert_grouped_gateless_v8_dev(
                            d, f, desc, expert_ids, tab, bounds, count, scatter, tok, ng, pairs, lat, scratch,
                            out.data(), st, rows == 17 ? 3 : 0, 16.f);
                    } else ab::require(invoke() == fixed, "v8 selector");
                    trace.verify();
                    compare(!k);
                }
                for (int k : {1, 3}) {
                    mode = ec::parse(ab::modes[k]);
                    cudaGraph_t graph{};
                    cudaGraphExec_t exec{};
                    {
                        ab::V8Trace trace(!mixed);
                        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                        invoke();
                        check(cudaStreamEndCapture(st, &graph));
                        trace.verify();
                    }
                    check(cudaGraphInstantiate(&exec, graph, 0));
                    mode = {};
                    for (int j = 0; j < 2; ++j) {
                        poison();
                        check(cudaGraphLaunch(exec, st));
                        compare(false);
                    }
                    check(cudaGraphExecDestroy(exec));
                    check(cudaGraphDestroy(graph));
                    std::printf("EXL3 v8 graph rows=%d mixed=%d capture=%s fixed=%d replays=2\n",
                                rows, int(mixed), ab::modes[k], int(!mixed));
                }
                ab::bench(mixed ? "v8-mixed" : "v8-decode", rows, out, invoke, baseline, &mode);
            }
        }
    }

    void core_ab() {
        namespace ab = exl3_ab;
        constexpr int d = 768, f = 4096, max_rows = 2049;
        mode(nullptr);
        ab::select(nullptr);
        std::vector<float> x(max_rows * d);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (int(i % 127) - 63) / 128.f;
        const auto refs = prepare(max_rows, &x);
        const auto& g = m.geo();
        auto& path = m.prompt();
        const auto st = m.stream();
        const float* lat = upload(x);
        std::vector<unsigned long long> experts;
        for (size_t i = 0; i < refs.size(); ++i) {
            const auto ptr = (unsigned long long) path.up_h_.at(i * ab::expert_stride);
            ab::require(ptr && std::find(experts.begin(), experts.end(), ptr) == experts.end(), "duplicate expert");
            ab::require(refs[i].size() == 24 * d, "missing FP64 expert");
            experts.push_back(ptr);
        }
        auto* storage = static_cast<float*>(m.device_buf(
            (max_rows * g.n_used * d + 2 * ab::Output::guard) * sizeof(float)));
        ab::require(storage, "core output allocation");
        const auto layout = expert_layout_for(g);

        int device = 0, sms = 0;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        if (sms > 64) decode_ab(experts, refs, x, lat, storage);
        else std::puts("EXL3 v8 rows unavailable: small-SM shared reduction");

        // Legacy descriptor-free grouped PDL chain. One group selects a single
        // band twice, ten selects paired up and single down.
        for (int rows : {1, 2, 4, 5, 8, 9, 17, 24}) {
            for (int groups : {1, 10}) {
                const int pairs = rows * groups;
                std::vector<int32_t> starts(groups + 1), tokens(pairs), dst(pairs);
                const std::vector<unsigned long long> ptrs(experts.begin(), experts.begin() + groups);
                for (int i = 0; i <= groups; ++i) starts[i] = i * rows;
                std::vector<double> oracle(pairs * d);
                for (int i = 0; i < pairs; ++i) {
                    tokens[i] = rows - 1 - i % rows;
                    dst[i] = pairs - 1 - i;
                    // The group selects the matrix before the destination permutation.
                    std::copy_n(refs.at(i / rows).data() + tokens[i] * d, d, oracle.data() + dst[i] * d);
                }
                const auto tab = upload(ptrs);
                const auto bounds = upload(starts), tok = upload(tokens), scatter = upload(dst);
                const auto ng = upload(std::vector<int32_t>{groups});
                const ab::Output out{storage, size_t(pairs) * d, st};
                auto invoke = [&] {
                    kernels::native_expert_grouped(layout, tab, bounds, ng, scatter, tok, groups, pairs,
                                                    lat, path.exl3_scr_, out.data(), st);
                };
                // The two FP16 input planes and FP32 inverse scales precede
                // the raw, unactivated up projection in grouped scratch.
                const size_t offset = 2 * pairs * d * 2 + ((pairs * (d / 128) * 4 + 255) & ~255);
                const auto* up = static_cast<uint8_t*>(path.exl3_scr_) + offset;
                std::vector<float> baseline, up_ref;
                for (int k = 0; k < 5; ++k) {
                    ab::select(ab::modes[k]);
                    out.poison();
                    check(cudaMemsetAsync(path.exl3_scr_, 0xff, kernels::native_expert_scratch_bytes(layout, pairs), st));
                    ab::Trace trace;
                    invoke();
                    const auto y = out.read();
                    trace.verify(k, groups == 1 ? 1 : 2, 1, 0);
                    std::vector<float> raw(pairs * f);
                    check(cudaMemcpy(raw.data(), up, raw.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    for (float v : raw) ab::require(std::isfinite(v), "missing up element");
                    if (!k) {
                        baseline = y;
                        up_ref = raw;
                    }
                    std::printf("EXL3 compact groups=%d rows=%d requested=%s oracle=cpu-fp64 rel_l2=%g\n",
                                groups, rows, k ? ab::modes[k] : "unset", ab::l2(oracle, y));
                    ab::identical(baseline, y);
                    ab::identical(up_ref, raw);
                }
                if (groups == 10 && rows == 1) {
                    ab::select("short");
                    cudaGraph_t graph{};
                    cudaGraphExec_t exec{};
                    {
                        ab::DecodeCapture capture;
                        check(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                        invoke();
                        check(cudaStreamEndCapture(st, &graph));
                        capture.verify();
                    }
                    check(cudaGraphInstantiate(&exec, graph, 0));
                    ab::select(nullptr);
                    out.poison();
                    check(cudaGraphLaunch(exec, st));
                    ab::identical(baseline, out.read());
                    check(cudaGraphExecDestroy(exec));
                    check(cudaGraphDestroy(graph));
                    std::puts("EXL3 graph captured=short up_bands=2 down_bands=1 replay_env=unset oracle=default-bitwise");
                }
                ab::bench(groups == 1 ? "single" : "decode-groups", rows, out, invoke, baseline);
            }
        }

        // Run the two real 321-row checks outside launch accounting.
        for (int k : {0, 2}) {
            ab::select(ab::modes[k]);
            bool swizzle = false;
            ab::require(path.verify_exl3_pipeline(st, &swizzle) && swizzle == (k == 2), "321-row verification");
        }
        ab::require(path.pipeline_verified_.value_or(false) && path.swizzle_verified_.value_or(false),
                    "missing independent verification");
        auto prompt = [&](int rows, std::array<int, 10> prefix, unsigned buckets) {
            // Each top-k slot owns two experts. No duplicate within a token.
            std::vector<int32_t> ids(rows * g.n_used);
            int counts[20]{};
            for (size_t i = 0; i < ids.size(); ++i) {
                const int slot = i % 10;
                const int e = slot + (int(i / 10) < prefix[slot] ? 0 : 10);
                ++counts[e];
                ids[i] = e * ab::expert_stride;
            }
            int small = 0, groups = 0, pipe = 0, hot = 0, legacy = 0;
            for (int n : counts) {
                if (n <= 24) { small += n; groups += n > 0; }
                else if (n >= 2048) hot += n;
                else { pipe += n; if (n <= 320) legacy += n; }
            }
            const unsigned up = !small ? 0 : rows <= 256 || groups >= 2 ? 2 : 1;
            const unsigned down = !small ? 0 : rows <= 256 ? 2 : 1;
            const auto choices = upload(ids);
            const ab::Output out{storage, ids.size() * d, st};
            auto invoke = [&] { path.experts(0, lat, choices, rows, out.data(), st); };
            ab::select(nullptr);
            // A short chunk ignores "gemm". Even in long GEMM mode, runs
            // of <=24 stay grouped. Check these independently by token/slot.
            std::vector<double> short_ref;
            std::vector<size_t> short_pairs;
            short_ref.reserve(size_t(small) * d);
            short_pairs.reserve(small);
            for (size_t i = 0; i < ids.size(); ++i) {
                const int e = ids[i] / ab::expert_stride;
                if (counts[e] > 24) continue;
                const size_t token = i / g.n_used;
                ab::require(token < 24 && e < int(refs.size()), "missing short prompt oracle");
                const auto first = refs[e].begin() + token * d;
                short_ref.insert(short_ref.end(), first, first + d);
                short_pairs.push_back(i);
            }
            ab::require(int(short_pairs.size()) == small, "short oracle coverage");
            std::vector<float> gemm;
            if (!prompt_exl3_short_chunk(rows)) {
                mode("gemm");
                out.poison();
                PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st}, [](PrefillStage) {});
                invoke();
                gemm = out.read();
                ab::require(!clock.tile_rows && clock.small_rows == small &&
                            clock.gemm_rows - clock.padding_rows == pipe + hot && pipe + hot > 0, "GEMM oracle coverage");
                mode(nullptr);
            } else {
                ab::require(small == int(ids.size()), "incomplete FP64 prompt oracle");
            }
            std::vector<float> baseline;
            // Sorted rows belonging to GEMM/small experts must remain poisoned.
            const size_t hidden_bytes = ids.size() * f * sizeof(uint16_t);
            std::vector<uint16_t> hidden_ref;
            auto check_hidden = [&] {
                if (!pipe) return;
                std::vector<uint16_t> hidden(ids.size() * f);
                check(cudaMemcpy(hidden.data(), path.exl3_prefill_hid_, hidden_bytes, cudaMemcpyDeviceToHost));
                if (!hidden_ref.empty()) {
                    ab::require(hidden == hidden_ref, "pipeline up bitwise mismatch");
                    return;
                }
                size_t at = 0;
                for (int n : counts) {
                    const bool tiled = n > 24 && n < 2048;
                    for (int i = 0; i < n * f; ++i) {
                        const auto bits = hidden.at(at++);
                        ab::require(tiled ? (bits & 0x7c00) != 0x7c00 : bits == 0xffff, "hidden row coverage");
                    }
                }
                hidden_ref = std::move(hidden);
            };
            for (int k = 0; k < 5; ++k) {
                ab::select(ab::modes[k]);
                ab::Trace trace;
                out.poison();
                if (pipe) check(cudaMemsetAsync(path.exl3_prefill_hid_, 0xff, hidden_bytes, st));
                invoke();
                const auto y = out.read();
                check_hidden();
                trace.verify(k, up, down, buckets);
                // Untimed fixtures have one schedule and fit in a single page.
                ab::require(trace.waves == int((k & 2) && (buckets & (buckets - 1))), "mixed launch count");
                if (!k) baseline = y;
                ab::identical(baseline, y);
                trace.reset();
                out.poison();
                if (pipe) check(cudaMemsetAsync(path.exl3_prefill_hid_, 0xff, hidden_bytes, st));
                PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st, true});
                invoke();
                const auto times = clock.finish();
                ab::require(clock.small_rows == small && clock.tile_rows == pipe &&
                            clock.pipeline_layers == int(pipe > 0) && clock.gemm_rows - clock.padding_rows == hot &&
                            path.read_tile_timing().covers(pipe) && times.total > 0, "timed route coverage");
                ab::identical(baseline, out.read());
                check_hidden();
                trace.verify(k, up, down, buckets);
                std::printf("EXL3 core rows=%d requested=%s launch_masks(up/down) original=%x/%x candidate=%x/%x "
                            "small=%d pipeline=%d gemm=%d", rows, k ? ab::modes[k] : "unset",
                            trace.mask[0][1], trace.mask[0][0], trace.mask[1][1], trace.mask[1][0], small, pipe, hot);
                if (!gemm.empty())
                    std::printf(" oracle=%s rel_l2=%g", small ? "gemm+original-small" : "gemm", ab::l2(gemm, y));
                if (small) {
                    std::vector<float> got;
                    got.reserve(short_ref.size());
                    for (size_t i : short_pairs)
                        got.insert(got.end(), y.begin() + i * d, y.begin() + (i + 1) * d);
                    std::printf(" small_oracle=cpu-fp64 small_rel_l2=%g", ab::l2(short_ref, got));
                }
                std::puts("");
            }
            ab::bench("prompt", rows, out, invoke, baseline);
            if (rows == max_rows) {
                // A failed candidate must not reuse the positive control cache.
                path.swizzle_verified_ = false;
                ab::select("pipeline");
                ab::Trace trace;
                out.poison();
                PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st}, [](PrefillStage) {});
                invoke();
                ab::l2(gemm, out.read());
                trace.verify(0, up, down, 0);
                ab::require(!clock.pipeline_layers && !clock.vector_activations && clock.tile_rows == legacy &&
                            clock.gemm_rows - clock.padding_rows == hot + pipe - legacy, "failed self-check fallback");
                ab::select(nullptr);
                ab::require(path.verify_exl3_pipeline(st), "candidate poisoned control");
            }
        };
        for (int rows : {1, 2, 4, 5, 8, 9, 17, 24}) {
            std::array<int, 10> prefix;
            prefix.fill(rows);  // use the same ten experts in token-major order
            prompt(rows, prefix, 0);
        }
        // Bits 2..6 cover 64/128/192/256/320 including the 321 split.
        prompt(321, {25, 64, 65, 128, 129, 192, 193, 256, 257, 321}, 0x7c);
        prompt(2048, {}, 0);
        prompt(2049, {1, 24, 25, 65, 129, 193, 257, 320, 321, 2049}, 0x7c);
    }

    bool run(int rows, int active, bool skew, bool profile, int hot = 0,
             const char* scenario = nullptr, const std::vector<int>& runs = {}) {
        prepare(rows);
        const auto& g = m.geo();
        const int d = g.n_latent, f = g.n_ff_exp, type = g.ex_gu_type;
        auto& path = m.prompt();
        const auto st = m.stream();
        const size_t codes = (g.ex_blob_bytes - kernels::cpu::exl3_gateless_vec_bytes(d, f)) / 2;
        std::vector<int32_t> ids(rows * g.n_used);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (scenario) {
                // Each top-k slot owns one prefix expert and a disjoint
                // rotating tail. Permute IDs independently of run length.
                const int t = int(i) / g.n_used, slot = int(i) % g.n_used;
                const int e = t < runs.at(slot) ? slot : 10 + (t % 50) * 10 + slot;
                ids[i] = (e * 37) % g.n_expert;
                continue;
            }
            if (hot) {
                // Each token selects ten distinct experts. Half the groups
                // split across two sets on alternate tokens for skew.
                const int t = int(i) / g.n_used, group = t / hot;
                int e = group * g.n_used + int(i) % g.n_used;
                if (skew && group >= active / g.n_used / 2 && (t % hot) % 2)
                    e += active - (active / g.n_used / 2) * g.n_used;
                ids[i] = (e * 37) % g.n_expert;
                continue;
            }
            int e = int(i % active);
            // Move 1..256 hits from each even expert to its odd partner,
            // outside that token's top ten. The 16K case spans 64..576 hits.
            if (skew && e % 2 == 0 && int(i / active) <= e / 2) e = (e + 257) % active;
            // Cross both tile boundaries with the small-run path live.
            constexpr int move[] = {56, 55, 48, 49};
            if (active == 64 && e < 4 && int(i / active) < move[e]) e += 32;
            // Leave a ragged batch of four 420s and four 321s for grouped GEMM.
            if (active == 128 && e < 8 && int(i / active) < (e < 4 ? 100 : 1)) e += 64;
            ids[i] = (e * 37) % active;
        }
        if (active == 17) {
            // Long runs, a singleton last batch and a small run.
            for (int t = 0; t < 12; ++t) ids[t * g.n_used] = g.n_expert - 1;
        }
        std::vector<int> lengths(g.n_expert);
        for (int e : ids) ++lengths.at(e);
        if (scenario) {
            active = 0;
            for (int n : lengths) active += n > 0;
            for (int j = 0; j < g.n_used; ++j)
                if (lengths[j * 37 % g.n_expert] != runs[j]) throw std::runtime_error("bad mixed fixture");
        }
        ExpertCounts histogram{}, hot_pairs{};
        std::vector<int> large;
        int small = 0, tiled[3]{}, pairs[3]{};  // tile, pure pipeline, default
        for (int n : lengths) {
            histogram[expert_bin(n)] += n;
            if (n <= 24) { small += n; continue; }
            if (n >= 2048) {
                large.push_back(n);
                hot_pairs[expert_bin(n)] += n;
            } else {
                ++tiled[2];
                pairs[2] += n;
            }
            for (int k = n > 320; k < 2; ++k) {
                ++tiled[k];
                pairs[k] += n;
            }
        }
        const int max_run = *std::max_element(lengths.begin(), lengths.end());
        if (hot && max_run != hot)
            throw std::runtime_error("missing hot experts");
        // Independent oracle for actual batch launches, including compact
        // singleton waves and the 1/16 padding budget after the first wave.
        std::sort(large.rbegin(), large.rend());
        int pitched = 0, padding = 0, waves = 0;
        for (int i = 0; i < int(large.size()); i += 8) {
            for (int skip = 0; skip < large[i]; skip += 2048) {
                ++waves;
                int useful = 0, live = 0;
                const int pitch = std::min(2048, large[i] - skip);
                for (int j = i; j < std::min(i + 8, int(large.size())) && large[j] > skip; ++j) {
                    useful += std::min(2048, large[j] - skip);
                    ++live;
                }
                const int pad = live * pitch - useful;
                if (live > 1 && pad * 16 <= useful) {
                    ++pitched;
                    padding += pad;
                }
            }
        }
        std::vector<float> x(rows * d);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (int(i % 127) - 63) / 128.f;
        const auto* lat = upload(x);
        const auto* choices = upload(ids);
        const size_t n = ids.size() * d;
        auto* out = static_cast<float*>(m.device_buf(n * sizeof(float)));
        if (!out) throw std::runtime_error("output allocation failed");
        auto invoke = [&] { path.experts(0, lat, choices, rows, out, st); };
        auto result = [&](const char* name, int expected_gemms, int expected_tiles = 0, int expected_pairs = 0) {
            mode(name);
            check(cudaMemsetAsync(out, 0xff, n * sizeof(float), st));
            int ups = 0, downs = 0, scatters = 0, dequants = 0;
            PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st}, [&](PrefillStage stage) {
                if (stage == PrefillStage::Scatter) ++scatters;
                if (stage == PrefillStage::Dequant) ++dequants;
                if (stage == PrefillStage::TileUp) ++ups;
                if (stage == PrefillStage::TileDown) ++downs;
            });
            invoke();
            check(cudaStreamSynchronize(st));
            std::printf("rows=%d active=%d mode=%s strided-gemms=%d grouped-gemms=%d "
                        "grouped-attempts=%d tile-experts=%d tile-rows=%d\n",
                        rows, active, name ? name : "default", clock.strided_gemms, clock.grouped_gemms,
                        clock.grouped_attempts, clock.tile_experts, clock.tile_rows);
            if ((expected_gemms >= 0 && clock.strided_gemms != expected_gemms) ||
                clock.tile_experts != expected_tiles || clock.tile_rows != expected_pairs ||
                clock.small_rows != small || clock.gemm_rows - clock.padding_rows + small + expected_pairs != int(ids.size()) ||
                ups != (expected_tiles != 0) || downs != ups)
                throw std::runtime_error("unexpected batch dispatch");
            const bool pipeline = !name || std::string(name) == "pipeline";
            if (clock.pipeline_layers != int(pipeline && expected_pairs)) throw std::runtime_error("pipeline fallback");
            if (!name && (clock.vector_activations != pitched || clock.padding_rows != padding ||
                          scatters != waves || dequants != 2 * int((large.size() + 7) / 8)))
                throw std::runtime_error("unexpected hot wave dispatch");
            const bool grouped = !pipeline && std::string(name) == "tile" && active == 128 &&
                                 platform::cublas_gemm_grouped_batched_ex_available();
            if ((!hot || pipeline) && clock.grouped_attempts != (grouped ? 2 : 0))
                throw std::runtime_error("unexpected compact dispatch");
            std::vector<float> y(n);
            check(cudaMemcpy(y.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
            return y;
        };
        const auto ref = result("gemm", 0);
        if (path.pipeline_verified_.has_value() || path.swizzle_verified_.has_value())
            throw std::runtime_error("legacy GEMM ran pipeline verification");
        auto compare_to = [&](const std::vector<float>& reference, const std::vector<float>& got) {
            double abs_max = 0, rel_max = 0, peak = 0, error = 0, energy = 0;
            if (reference.size() != got.size()) throw std::runtime_error("pair output size");
            int remaining = d;
            bool nonzero = false;
            for (size_t i = 0; i < reference.size(); ++i) {
                nonzero |= got[i] != 0.f;
                if (--remaining == 0) {
                    remaining = d;
                    if (!nonzero) throw std::runtime_error("empty expert pair");
                    nonzero = false;
                }
                if (!std::isfinite(reference[i]) || !std::isfinite(got[i])) throw std::runtime_error("non-finite pair");
                const double delta = std::abs(double(reference[i]) - got[i]);
                error += delta * delta;
                energy += double(reference[i]) * reference[i];
                peak = std::max(peak, std::abs(double(reference[i])));
                abs_max = std::max(abs_max, delta);
                rel_max = std::max(rel_max, delta / std::max(1e-3, std::abs(double(reference[i]))));
            }
            const double rel_l2 = std::sqrt(error / std::max(1e-30, energy));
            std::printf("rows=%d active=%d peak=%g max_abs=%g max_rel=%g rel_l2=%g\n",
                        rows, active, peak, abs_max, rel_max, rel_l2);
            if (peak == 0 || rel_l2 > 2e-3 || (abs_max > 2e-2 && rel_max > 2e-2))
                throw std::runtime_error("expert output mismatch");
        };
        auto compare = [&](const std::vector<float>& got) { compare_to(ref, got); };
        // Both irregular fixtures have two compact waves on the old path.
        const int fixed = active == 17 ? 4 : active == 64 ? 6 : active == 128 ? 14 : (active + 7) / 8;
        compare(result("strided", hot ? -1 : 2 * fixed));
        if (rows == 258 && active == 63) {
            // 60 runs of 41, three of 40. After seven full batches the
            // remaining seven slots are [41,41,41,41,40,40,40]. No slot 7.
            std::vector<float> pad(d);
            for (int slot : {4, 5, 6}) {
                const int padded_row = slot * 41 + 40;
                check(cudaMemcpy(pad.data(), path.exl3_gemm_prod_ + padded_row * d,
                                 d * sizeof(float), cudaMemcpyDeviceToHost));
                for (float v : pad) if (v != 0.f) throw std::runtime_error("expected zero strided padding");
            }
            check_activation(path, st, f, 1280);
            check_activation(path, st, f, 4818);  // two typical 4096/17 runs
        }

        compare(result("strided-scalar", hot ? -1 : 2 * fixed));
        compare(result("tile", hot ? -1 : skew ? 64 : active == 17 ? 8 : 0, tiled[0], pairs[0]));
        compare(result(nullptr, 2 * pitched, tiled[2], pairs[2]));
        auto& verified = kernels::exl3_core::requested().swizzle ? path.swizzle_verified_ : path.pipeline_verified_;
        if (!verified.value_or(false) || !path.verify_exl3_pipeline(st))
            throw std::runtime_error("321-row GPU self-check failed");
        compare(result("pipeline", 0, tiled[1], pairs[1]));

        cudaEvent_t start{}, end{};
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        // Keep the end-to-end gate free of profiling events.
        // Preserve the four-way #171 gate with the full segmented control.
        const char* names[] = {"gemm", "strided", "tile", "pipeline", nullptr};
        auto benchmark = [&](const char* const* modes, int count, float samples[][7]) {
            for (int i = 0; i < 7; ++i) {
                for (int j = 0; j < count; ++j) {
                    const int k = (i + j) % count;
                    mode(modes[k]);
                    check(cudaEventRecord(start, st));
                    invoke();
                    check(cudaEventRecord(end, st));
                    check(cudaEventSynchronize(end));
                    check(cudaEventElapsedTime(&samples[k][i], start, end));
                    if (!(samples[k][i] > 0)) throw std::runtime_error("missing expert elapsed time");
                }
            }
            for (int k = 0; k < count; ++k) std::sort(samples[k], samples[k] + 7);
        };
        bool pass = true;
        if (!scenario) {
            float ms[4][7];
            benchmark(names, 4, ms);
            const float old = std::min(ms[0][3], ms[1][3]);
            pass = ms[3][3] > 0 && ms[3][3] <= 0.95f * ms[2][3] &&
                   (rows != 16384 || ms[3][3] <= 0.95f * old);
            std::printf("EXL3 expert microbench rows=%d active=%d skew=%d median_ms gemm=%.4f strided=%.4f "
                        "tile=%.4f pipeline=%.4f ratio_to_tile=%.4f ratio_to_best_old=%.4f speed_gate=%s gate_mode=pipeline\n",
                        rows, active, int(skew), ms[0][3], ms[1][3], ms[2][3], ms[3][3],
                        ms[3][3] / ms[2][3], ms[3][3] / old, pass ? "pass" : "fail");

            if (hot) {
                const float blas = std::min(old, ms[2][3]);
                std::printf("EXL3 crossover hot=%d distribution=%s pipeline_ms=%.4f best_fallback_ms=%.4f winner=%s\n",
                            hot, skew ? "skewed" : "uniform", ms[3][3], blas, ms[3][3] <= blas ? "pipeline" : "fallback");
            }
        }
        if (hot || active == 17) {
            const char* modes[] = {nullptr, "pipeline", "strided"};
            float samples[3][7];
            benchmark(modes, 3, samples);
            std::printf("EXL3 hotroute case=%s rows=%d hot=%d skew=%d rounds=7 statistic=median "
                        "default_ms=%.4f pipeline_ms=%.4f strided_ms=%.4f small_pairs=%d pipeline_pairs=%d "
                        "gemm_pairs=%d pad=%d waves=%d pitched=%d\n",
                        scenario ? scenario : hot ? "crossover" : "long17", rows, max_run, int(skew),
                        samples[0][3], samples[1][3], samples[2][3], small, pairs[2], pairs[1] - pairs[2],
                        padding, waves, pitched);
        }
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        if (profile || hot) {
            // Keep the instrumented pass separate from both speed and
            // projection throughput. Account for every original pair.
            using S = PrefillStage;
            for (int k = 0; k < 3; ++k) {
                mode(names[k + 2]);
                std::vector<float> baseline;
                if (k == 2) {
                    baseline.resize(n);
                    check(cudaMemsetAsync(out, 0xff, n * sizeof(float), st));
                    invoke();
                    check(cudaStreamSynchronize(st));
                    check(cudaMemcpy(baseline.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
                }
                check(cudaMemsetAsync(out, 0xff, n * sizeof(float), st));
                PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st, true});
                invoke();
                const auto t = clock.finish();
                const auto up = path.read_tile_timing();
                const double epilogue = up.epilogue_ms(t[S::TileUp]);
                const int useful = clock.gemm_rows - clock.padding_rows;
                for (int i = 0; i < kExpertBins; ++i) {
                    const auto& bin = t.bins[i];
                    const int gemm = k == 2 ? hot_pairs[i] : !k && i > 3 ? histogram[i] : 0;
                    const int pipe = k && i ? histogram[i] - gemm : 0;
                    auto matches = [&](ExpertPath path, int count) {
                        return bin.path_pairs[(size_t) path] == count && (bin[path] > 0) == (count > 0);
                    };
                    if (bin.pairs != histogram[i] || bin.apportioned || !matches(ExpertPath::Gemm, gemm) ||
                        !matches(ExpertPath::Pipeline, pipe) || !matches(ExpertPath::Small, i ? 0 : small) ||
                        !matches(ExpertPath::Tile, !k && i && i <= 3 ? histogram[i] : 0))
                        throw std::runtime_error("expert histogram mismatch");
                }
                if (clock.pipeline_layers != int(k && pairs[k]) || clock.tile_rows != pairs[k] || clock.small_rows != small ||
                    useful + pairs[k] + small != int(ids.size()) || !up.covers(pairs[k]) ||
                    (epilogue > 0) != (pairs[k] > 0) || (t[S::Activation] > 0) != (useful > 0) ||
                    (t[S::SmallActivation] > 0) != (small > 0))
                    throw std::runtime_error("incomplete activation coverage");
                std::printf("EXL3 profile mode=%s rows=%d active=%d skew=%d gemm_pairs=%d pad=%d "
                            "small_pairs=%d tiled_pairs=%d activation_ms=%.4f gemm_act_ms=%.4f "
                            "small_act_ms=%.4f tile_act_est_ms=%.4f up_gemm_ms=%.4f down_gemm_ms=%.4f "
                            "dequant_ms=%.4f gather_ms=%.4f scatter_ms=%.4f\n",
                            k == 2 ? "default" : names[k + 2], rows, active, int(skew), useful, clock.padding_rows,
                            small, pairs[k], t.activation(epilogue), t[S::Activation], t[S::SmallActivation],
                            epilogue, t[S::Up], t[S::Down], t[S::Dequant], t[S::Gather], t[S::Scatter]);
                std::vector<float> y(n);
                check(cudaMemcpy(y.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
                compare(y);
                if (k == 2 && std::memcmp(baseline.data(), y.data(), n * sizeof(float)))
                    throw std::runtime_error("timing changed mixed dispatch output");
            }
        }

        if ((rows == 258 && active == 63) || (rows == 512 && (active == 63 || active == 64))) {
            // Include a full 64-row tile as well as 32-row tiles and tails.
            // Whole-chunk fallbacks do not use the hybrid schedule. Compare
            // each instrumented execution with its own uninstrumented output
            // (fused2 uses a different transform and reduction order).
            using S = PrefillStage;
            for (const char* name : {"fused", "fused2"}) {
                const bool separate = std::string(name) == "fused2";
                mode(name);
                check(cudaMemsetAsync(out, 0xff, n * sizeof(float), st));
                invoke();  // warm up with no observer or timing
                check(cudaStreamSynchronize(st));
                std::vector<float> baseline(n);
                check(cudaMemcpy(baseline.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
                if (!separate) {
                    compare(baseline);
                } else {
                    // Reference the same transform in dense mode. Build the
                    // permutation independently and activate outside the kernel.
                    // All synthetic inputs are exactly representable in FP16.
                    std::vector<int32_t> tok, dst;
                    for (int e = 0; e < active; ++e)
                        for (size_t i = 0; i < ids.size(); ++i)
                            if (ids[i] == e) {
                                tok.push_back(int(i) / g.n_used);
                                dst.push_back(int(i));
                            }
                    const auto* tokens = upload(tok);
                    const auto* positions = upload(dst);
                    check(cudaMemsetAsync(out, 0xff, n * sizeof(float), st));
                    int at = 0;
                    for (int e = 0; e < active; ++e) {
                        const int count = lengths[e];
                        const auto* w = static_cast<const uint16_t*>(path.up_h_[e]);
                        const auto* scales = w + codes;
                        auto* a = path.exl3_gemm_act_;
                        auto* y = path.exl3_gemm_prod_;
                        expert_half(lat, tokens + at, a, count, d, 0.f, st);
                        kernels::exl3_prefill_dense_fused2(type, d, f, w, scales, scales + d, a, count, y, f, st);
                        expert_half(y, nullptr, a, count, f, g.clamp, st);
                        const auto* down = w + kernels::cpu::exl3_matrix_bytes(type, d, f) / 2;
                        scales += d + f;
                        kernels::exl3_prefill_dense_fused2(type, f, d, down, scales, scales + f, a, count, y, d, st);
                        expert_scatter(y, positions + at, out, count, d, st);
                        at += count;
                    }
                    check(cudaStreamSynchronize(st));
                    std::vector<float> dense(n);
                    check(cudaMemcpy(dense.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
                    compare_to(dense, baseline);
                }
                float elapsed[7], samples[7];
                check(cudaEventCreate(&start));
                check(cudaEventCreate(&end));
                for (float& ms : elapsed) {
                    check(cudaEventRecord(start, st));
                    invoke();
                    check(cudaEventRecord(end, st));
                    check(cudaEventSynchronize(end));
                    check(cudaEventElapsedTime(&ms, start, end));
                    if (!(ms > 0)) throw std::runtime_error("missing whole-chunk elapsed time");
                }
                check(cudaEventDestroy(start));
                check(cudaEventDestroy(end));
                std::sort(elapsed, elapsed + 7);
                std::vector<float> y(n);
                for (float& sample : samples) {
                    check(cudaMemsetAsync(out, 0xff, n * sizeof(float), st));
                    PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st, true});
                    invoke();
                    const auto t = clock.finish();
                    const auto up = path.read_activation_timing();
                    const double epilogue = up.fused.epilogue_ms(t[S::FusedUp]);
                    const double act = t.activation(0, epilogue);
                    for (int i = 0; i < kExpertBins; ++i) {
                        const auto& bin = t.bins[i];
                        const double share = t.fused() * histogram[i] / ids.size();
                        if (bin.pairs != histogram[i] ||
                            bin.apportioned != (histogram[i] > 0 && histogram[i] < int(ids.size())) ||
                            std::abs(bin[ExpertPath::Fused] - share) > 1e-6)
                            throw std::runtime_error("whole-chunk histogram mismatch");
                    }
                    if (clock.tile_rows || clock.gemm_rows || clock.small_rows || clock.pipeline_layers ||
                        clock.strided_gemms || clock.grouped_attempts || clock.padding_rows ||
                        (t[S::FusedUp] > 0) == separate || clock.fused_rows != (separate ? 0 : int(ids.size())) ||
                        clock.fused2_rows != (separate ? int(ids.size()) : 0) ||
                        (t[S::Fused2Output] > 0) != separate || (epilogue > 0) == separate ||
                        !(act > 0 && act <= t.fused() && t.fused() <= t.experts() + 1e-6))
                        throw std::runtime_error("incomplete whole-chunk activation timing");
                    sample = float(act);
                    check(cudaMemcpy(y.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
                    if (std::memcmp(y.data(), baseline.data(), n * sizeof(float)))
                        throw std::runtime_error("timing changed whole-chunk output");
                }
                std::sort(samples, samples + 7);
                std::printf("EXL3 activation mode=%s rows=%d active=%d median_ms=%.4f median_%s_ms=%.4f\n",
                            name, rows, active, elapsed[3],
                            separate ? "output" : "epilogue_est", samples[3]);
            }
        }
        if (profile && pairs[1]) {
            // Record just the whole-run projections. Mixed cases must not
            // credit cuBLAS or small-run rows to either fused kernel.
            cudaEvent_t a{}, b{}, c{};
            check(cudaEventCreate(&a));
            check(cudaEventCreate(&b));
            check(cudaEventCreate(&c));
            float times[3][3][7];
            for (int i = 0; i < 7; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const int k = (i + j) % 3;
                    if (!pairs[k]) continue;
                    mode(names[k + 2]);
                    bool started = false;
                    PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st}, [&](PrefillStage stage) {
                        if (!started && stage == PrefillStage::Gather) {
                            check(cudaEventRecord(a, st));
                            started = true;
                        }
                        if (stage == PrefillStage::TileUp) check(cudaEventRecord(b, st));
                        if (stage == PrefillStage::TileDown) check(cudaEventRecord(c, st));
                    });
                    invoke();
                    check(cudaStreamSynchronize(st));
                    if (clock.tile_rows != pairs[k] || clock.pipeline_layers != int(k != 0))
                        throw std::runtime_error("profile dispatch changed");
                    check(cudaEventElapsedTime(&times[k][0][i], a, b));
                    check(cudaEventElapsedTime(&times[k][1][i], b, c));
                    check(cudaEventElapsedTime(&times[k][2][i], a, c));
                }
            }
            check(cudaEventDestroy(a));
            check(cudaEventDestroy(b));
            check(cudaEventDestroy(c));
            for (int k = 0; k < 3; ++k) {
                if (!pairs[k]) continue;
                for (auto& values : times[k]) std::sort(values, values + 7);
                const double flops = 2.0 * pairs[k] * d * f / 1e9;
                const double tflops = 2 * flops / times[k][2][3];
                std::printf("EXL3 profile mode=%s rows=%d active=%d skew=%d tiled_pairs=%d "
                            "up_ms=%.4f down_ms=%.4f up_TFLOP/s=%.2f down_TFLOP/s=%.2f "
                            "combined_TFLOP/s=%.2f target155=%s\n", k == 2 ? "default" : names[k + 2], rows, active, int(skew),
                            pairs[k], times[k][0][3], times[k][1][3], flops / times[k][0][3],
                            flops / times[k][1][3], tflops, tflops >= 155 ? "pass" : "fail");
            }
        }
        if (scenario && std::strcmp(scenario, "boundary") == 0) {
            // Replay a shorter chunk in the same banks. All three former
            // boundary experts now have 2047 rows. Guard the unused tail.
            constexpr int next = 2047;
            const size_t used = (size_t) next * g.n_used * d;
            auto chunk = [&](const char* name) {
                mode(name);
                check(cudaMemsetAsync(out, 0xff, n * sizeof(float), st));
                PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st}, [](PrefillStage) {});
                path.experts(0, lat, choices, next, out, st);
                check(cudaStreamSynchronize(st));
                if (!name && (clock.gemm_rows || clock.tile_rows + clock.small_rows != next * g.n_used ||
                              clock.pipeline_layers != 1))
                    throw std::runtime_error("stale hot experts across chunks");
                std::vector<float> y(n);
                check(cudaMemcpy(y.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
                const auto* bytes = reinterpret_cast<const unsigned char*>(y.data());
                if (!std::all_of(bytes + used * sizeof(float), bytes + n * sizeof(float),
                                 [](unsigned char v) { return v == 0xff; }))
                    throw std::runtime_error("scatter past final chunk");
                y.resize(used);
                return y;
            };
            const auto shorter = chunk(nullptr);
            compare_to(chunk("gemm"), shorter);

            // Simulate a cached negative self-check after validating the
            // real one above. No pipeline or vector wave may escape fallback.
            verified = false;
            mode(nullptr);
            check(cudaMemsetAsync(out, 0xff, n * sizeof(float), st));
            PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st}, [](PrefillStage) {});
            invoke();
            check(cudaStreamSynchronize(st));
            if (clock.pipeline_layers || clock.vector_activations || clock.tile_rows != pairs[0] ||
                clock.gemm_rows - clock.padding_rows != pairs[1] - pairs[0])
                throw std::runtime_error("failed verification did not restore tile dispatch");
            std::vector<float> y(n);
            check(cudaMemcpy(y.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
            compare(y);
        }
        if (rows == 16384 && active == 512 && !skew) {
            check_ffn(path, st, rows, g.n_ff_exp);
            check_ffn(path, st, rows, g.n_ff);
        }
        return pass;
    }
};

static void occupancy() {
    namespace tile = basalt::kernels::exl3_tile;
    for (bool pipeline : {false, true})
        for (bool up : {true, false})
            for (int rows = 64; rows <= 320; rows += 64) {
                if (!pipeline && rows != 128 && rows != 320) continue;
                const auto r = tile::resources(pipeline, up, rows);
                std::printf("EXL3 occupancy mode=%s projection=%s capacity=%d regs/thread=%d local_B/thread=%d "
                            "dynamic_smem_B=%d blocks/SM=%d theoretical_occupancy=%.3f\n",
                            pipeline ? "pipeline" : "tile", up ? "up" : "down", rows, r.registers, r.local_bytes,
                            r.shared_bytes, r.active_blocks, double(r.active_blocks * tile::kThreads / 32) / r.max_warps);
            }
}

}  // namespace basalt::models::mistral5

int main(int argc, char** argv) {
    using namespace basalt::models::mistral5;
    try {
        const bool core_ab = argc == 2 && std::string(argv[1]) == "--core-ab";
        bool require = false, profile = false;
        for (int i = 1; !core_ab && i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--require-speedup") require = true;
            else if (arg == "--profile") profile = true;
            else throw std::runtime_error("expected --profile or --require-speedup");
        }
        int count = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || (status == cudaSuccess && !count)) return 77;
        check(status);
        int device = 0;
        cudaDeviceProp props{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&props, device));
        if (props.major != 12 || props.minor != 0) return 77;
        if (core_ab) {
            Exl3SessionFixture{}.core_ab();
            return 0;
        }
        if (profile) occupancy();
        bool fast = true;
        auto run = [&](int rows, int active, bool skew = false) {
            if (!Exl3SessionFixture{}.run(rows, active, skew, profile)) fast = false;
        };
        run(258, 63);
        run(512, 63);
        run(4096, 512);
        run(512, 64);
        run(4096, 128);
        run(4096, 17);
        run(16384, 512);
        run(16384, 512, true);
        // Probe both sides of the former cutoff through a full 16K run.
        // Compare with dequant + cuBLAS on the same IDs, weights and stream.
        for (int hot : {321, 384, 512, 640, 641, 1024, 1025, 2048, 4096, 4097, 8192, 16384}) {
            if (!profile && !require && hot != 321 && hot != 641 && hot != 4097) continue;
            const int groups = std::min(16, 16384 / hot);
            for (bool skew : {false, true}) {
                if (skew && groups < 2) continue;
                if (!Exl3SessionFixture{}.run(hot * groups, 10 * groups, skew, profile, hot)) fast = false;
            }
        }
        // Exactly M hits at each expert. Probe both ends of every bucket.
        if (profile || require)
            for (int m : {25, 64, 65, 128, 129, 192, 193, 256, 257, 320}) run(51 * m, 510);
        // Additional comparisons are independent of the 41-case pipeline gate.
        auto mixed = [&](const char* name, int rows, const std::vector<int>& runs) {
            const int hot = *std::max_element(runs.begin(), runs.end());
            Exl3SessionFixture{}.run(rows, 0, true, profile, hot, name, runs);
        };
        mixed("boundary", 2049, {2047, 2048, 2049, 1, 24, 25, 320, 321, 1024, 1025});
        mixed("single", 4097, {4097, 24, 1, 2047, 1025, 640, 321, 25, 128, 0});
        mixed("padded", 4096, {2082, 2081, 2047, 1025, 641, 320, 24, 1, 25, 0});
        mixed("skew9", 8192, {2048, 4097, 2049, 8192, 2047, 4096, 2050, 2082, 4095, 2048});
        if (require && !fast) throw std::runtime_error("one or more expert medians missed the 5% gate");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXL3 strided: %s\n", e.what());
        return 1;
    }
}
