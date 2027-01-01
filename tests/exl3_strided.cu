// Exercise the real uniform prompt path, including sort, trellis reconstruction,
// activation and destination scatter. Only the layer inputs are synthetic.
#include "exl3_prompt_case.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/cublas_library.hpp"
#include "models/mistral5/prompt.hpp"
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

    bool run(int rows, int active, bool skew, bool profile) {
        auto& g = m.pack_.geo;
        g = exl3_case::geometry(false);
        g.n_moe = 1;
        g.blocks.push_back({0, 0, Kind::Gdp, 0});
        const int d = g.n_latent, f = g.n_ff_exp, type = g.ex_gu_type;
        auto& layer = m.pack_.experts.emplace_back();
        layer.gu_type = layer.d_type = type;
        layer.blob_bytes = g.ex_blob_bytes = kernels::cpu::exl3_gateless_blob_bytes(type, type, d, f);
        m.local_geo_ = g;
        m.tier_ = std::make_unique<core::ExpertTier>(core::ExpertTierSpec{});
        check(cudaStreamCreate(&m.stream_[0]));
        const auto st = m.stream();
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
            path.up_h_.push_back(upload(blob));
        }
        check(cudaMemcpy(path.up_ptrs_, path.up_h_.data(), g.n_expert * sizeof(void*), cudaMemcpyHostToDevice));
        std::vector<int32_t> ids(rows * g.n_used);
        for (size_t i = 0; i < ids.size(); ++i) {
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
        std::vector<float> x(rows * d);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (int(i % 127) - 63) / 128.f;
        const auto* lat = upload(x);
        const auto* choices = upload(ids);
        const size_t n = ids.size() * d;
        auto* out = static_cast<float*>(m.device_buf(n * sizeof(float)));
        if (!out) throw std::runtime_error("output allocation failed");
        auto invoke = [&] { path.experts(0, lat, choices, rows, out, st); };
        auto result = [&](const char* name, int expected_gemms, int tiled = 0, int pairs = 0) {
            mode(name);
            check(cudaMemsetAsync(out, 0xff, n * sizeof(float), st));
            int ups = 0, downs = 0;
            PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st}, [&](PrefillStage stage) {
                if (stage == PrefillStage::TileUp) ++ups;
                if (stage == PrefillStage::TileDown) ++downs;
            });
            invoke();
            check(cudaStreamSynchronize(st));
            std::printf("rows=%d active=%d mode=%s strided-gemms=%d grouped-gemms=%d "
                        "grouped-attempts=%d tile-experts=%d tile-rows=%d\n",
                        rows, active, name ? name : "default", clock.strided_gemms, clock.grouped_gemms,
                        clock.grouped_attempts, clock.tile_experts, clock.tile_rows);
            if (clock.strided_gemms != expected_gemms || clock.tile_experts != tiled ||
                clock.tile_rows != pairs || ups != (tiled != 0) || downs != ups)
                throw std::runtime_error("unexpected batch dispatch");
            const bool pipeline = !name || std::string(name) == "pipeline";
            if (clock.pipeline_layers != int(pipeline)) throw std::runtime_error("pipeline fallback");
            const bool hybrid = pipeline || std::string(name) == "tile";
            const bool grouped = hybrid && active == 128 && platform::cublas_gemm_grouped_batched_ex_available();
            if (clock.grouped_attempts != (grouped ? 2 : 0))
                throw std::runtime_error("unexpected compact dispatch");
            std::vector<float> y(n);
            check(cudaMemcpy(y.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
            return y;
        };
        const auto ref = result("gemm", 0);
        auto compare = [&](const std::vector<float>& got) {
            double abs_max = 0, rel_max = 0, peak = 0, error = 0, energy = 0;
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) throw std::runtime_error("non-finite pair");
                const double delta = std::abs(double(ref[i]) - got[i]);
                error += delta * delta;
                energy += double(ref[i]) * ref[i];
                peak = std::max(peak, std::abs(double(ref[i])));
                abs_max = std::max(abs_max, delta);
                rel_max = std::max(rel_max, delta / std::max(1e-3, std::abs(double(ref[i]))));
            }
            const double rel_l2 = std::sqrt(error / std::max(1e-30, energy));
            std::printf("rows=%d active=%d peak=%g max_abs=%g max_rel=%g rel_l2=%g\n",
                        rows, active, peak, abs_max, rel_max, rel_l2);
            if (peak == 0 || rel_l2 > 2e-3 || (abs_max > 2e-2 && rel_max > 2e-2))
                throw std::runtime_error("GEMM mismatch");
        };
        // Both irregular fixtures have two compact waves on the old path.
        const int fixed = active == 17 ? 4 : active == 64 ? 6 : active == 128 ? 14 : (active + 7) / 8;
        compare(result("strided", 2 * fixed));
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

        compare(result("strided-scalar", 2 * fixed));
        const int tiled = skew ? 256 : active == 17 ? 0 : active == 64 ? 63 : active == 128 ? 120 : active;
        const int pairs = skew ? 49024 : active == 17 ? 0 : active == 64 ? 5096 :
                          active == 128 ? 37996 : rows * g.n_used;
        for (const char* name : std::vector<const char*>{"tile", "pipeline", nullptr}) {
            const bool pipeline = !name || std::string(name) == "pipeline";
            // 17 long runs: eight pairs in one wave each vs two groups of eight in two waves.
            const int calls = skew ? 64 : active == 17 ? (pipeline ? 16 : 8) : 0;
            compare(result(name, calls, tiled, pairs));
        }

        cudaEvent_t start{}, end{};
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        // Keep the end-to-end gate free of profiling events.
        // Time the actual unset mode, including the cuBLAS-only long-run case.
        const char* names[] = {"gemm", "strided", "tile", nullptr};
        float ms[4][7];
        for (int i = 0; i < 7; ++i) {
            for (int j = 0; j < 4; ++j) {
                const int k = (i + j) % 4;
                mode(names[k]);
                check(cudaEventRecord(start, st));
                invoke();
                check(cudaEventRecord(end, st));
                check(cudaEventSynchronize(end));
                check(cudaEventElapsedTime(&ms[k][i], start, end));
            }
        }
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        for (auto& samples : ms) std::sort(samples, samples + 7);
        const float old = std::min(ms[0][3], ms[1][3]);
        const bool pass = ms[3][3] > 0 && ms[3][3] <= 0.95f * ms[2][3] &&
                          (rows != 16384 || ms[3][3] <= 0.95f * old);
        std::printf("EXL3 expert microbench rows=%d active=%d skew=%d median_ms gemm=%.4f strided=%.4f "
                    "tile=%.4f pipeline=%.4f ratio_to_tile=%.4f ratio_to_best_old=%.4f speed_gate=%s\n",
                    rows, active, int(skew), ms[0][3], ms[1][3], ms[2][3], ms[3][3],
                    ms[3][3] / ms[2][3], ms[3][3] / old, pass ? "pass" : "fail");

        if (profile) {
            // Keep the instrumented pass separate from both speed and
            // projection throughput. Account for every pair, even when
            // 4096/17 sends no work to the tile kernels.
            using S = PrefillStage;
            for (int k = 0; k < 2; ++k) {
                mode(names[k + 2]);
                check(cudaMemsetAsync(out, 0xff, n * sizeof(float), st));
                PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st, true});
                invoke();
                const auto t = clock.finish();
                const auto up = path.read_activation_timing().tile;
                const double epilogue = up.epilogue_ms(t[S::TileUp]);
                const int useful = clock.gemm_rows - clock.padding_rows;
                const int small = active == 17 ? 12 : active == 64 ? 24 : 0;
                if (clock.pipeline_layers != k || clock.tile_rows != pairs || clock.small_rows != small ||
                    useful + pairs + small != int(ids.size()) || !up.covers(pairs) ||
                    (epilogue > 0) != (pairs > 0) || (t[S::Activation] > 0) != (useful > 0) ||
                    (t[S::SmallActivation] > 0) != (small > 0))
                    throw std::runtime_error("incomplete activation coverage");
                std::printf("EXL3 profile mode=%s rows=%d active=%d skew=%d gemm_pairs=%d pad=%d "
                            "small_pairs=%d tiled_pairs=%d activation_ms=%.4f gemm_act_ms=%.4f "
                            "small_act_ms=%.4f tile_act_est_ms=%.4f up_gemm_ms=%.4f down_gemm_ms=%.4f "
                            "dequant_ms=%.4f gather_ms=%.4f scatter_ms=%.4f\n",
                            k ? "default" : "tile", rows, active, int(skew), useful, clock.padding_rows,
                            small, pairs, t.activation(epilogue, 0), t[S::Activation], t[S::SmallActivation],
                            epilogue, t[S::Up], t[S::Down], t[S::Dequant], t[S::Gather], t[S::Scatter]);
                std::vector<float> y(n);
                check(cudaMemcpy(y.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
                compare(y);
            }
        }

        if ((rows == 258 || rows == 512) && active == 63) {
            // Include a full 64-row tile as well as 32-row tiles and tails.
            // Whole-chunk fallbacks do not use the hybrid schedule. Compare
            // each instrumented execution with its own uninstrumented output
            // (fused2 uses a different transform and reduction order).
            using S = PrefillStage;
            for (const char* name : {"fused", "fused2"}) {
                const bool separate = std::string(name) == "fused2";
                const auto baseline = result(name, 0);
                if (!separate) compare(baseline);
                float samples[7];
                for (float& sample : samples) {
                    check(cudaMemsetAsync(out, 0xff, n * sizeof(float), st));
                    PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st, true});
                    invoke();
                    const auto t = clock.finish();
                    const auto up = path.read_activation_timing();
                    const double epilogue = up.fused.epilogue_ms(t[S::FusedUp]);
                    const double act = t.activation(0, epilogue);
                    if (clock.fused_rows != (separate ? 0 : int(ids.size())) ||
                        clock.fused2_rows != (separate ? int(ids.size()) : 0) ||
                        (t[S::Fused2Output] > 0) != separate || (epilogue > 0) == separate ||
                        !(act > 0 && act <= t.fused() && t.fused() <= t.experts() + 1e-6))
                        throw std::runtime_error("incomplete whole-chunk activation timing");
                    sample = float(act);
                }
                std::vector<float> y(n);
                check(cudaMemcpy(y.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
                if (std::memcmp(y.data(), baseline.data(), n * sizeof(float)) ||
                    !std::all_of(y.begin(), y.end(), [](float v) { return std::isfinite(v); }) ||
                    std::all_of(y.begin(), y.end(), [](float v) { return v == 0.f; }))
                    throw std::runtime_error("timing changed whole-chunk output");
                std::sort(samples, samples + 7);
                std::printf("EXL3 activation mode=%s rows=%d median_%s_ms=%.4f\n", name, rows,
                            separate ? "output" : "epilogue_est", samples[3]);
            }
        }
        if (profile && pairs) {
            // Record just the whole-run projections. Mixed cases must not
            // credit cuBLAS or small-run rows to either fused kernel.
            cudaEvent_t a{}, b{}, c{};
            check(cudaEventCreate(&a));
            check(cudaEventCreate(&b));
            check(cudaEventCreate(&c));
            float times[2][3][7];
            for (int i = 0; i < 7; ++i) {
                for (int j = 0; j < 2; ++j) {
                    const int k = (i + j) % 2;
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
                    if (clock.tile_rows != pairs || clock.pipeline_layers != k)
                        throw std::runtime_error("profile dispatch changed");
                    check(cudaEventElapsedTime(&times[k][0][i], a, b));
                    check(cudaEventElapsedTime(&times[k][1][i], b, c));
                    check(cudaEventElapsedTime(&times[k][2][i], a, c));
                }
            }
            check(cudaEventDestroy(a));
            check(cudaEventDestroy(b));
            check(cudaEventDestroy(c));
            for (int k = 0; k < 2; ++k) {
                for (auto& values : times[k]) std::sort(values, values + 7);
                const double flops = 2.0 * pairs * d * f / 1e9;
                const double tflops = 2 * flops / times[k][2][3];
                std::printf("EXL3 profile mode=%s rows=%d active=%d skew=%d tiled_pairs=%d "
                            "up_ms=%.4f down_ms=%.4f up_TFLOP/s=%.2f down_TFLOP/s=%.2f "
                            "combined_TFLOP/s=%.2f target155=%s\n", k ? "default" : "tile", rows, active, int(skew),
                            pairs, times[k][0][3], times[k][1][3], flops / times[k][0][3],
                            flops / times[k][1][3], tflops, tflops >= 155 ? "pass" : "fail");
            }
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
        bool require = false, profile = false;
        for (int i = 1; i < argc; ++i) {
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
        // Exactly M hits at each expert. Probe both ends of every bucket.
        if (profile || require)
            for (int m : {25, 64, 65, 128, 129, 192, 193, 256, 257, 320}) run(51 * m, 510);
        if (require && !fast) throw std::runtime_error("one or more expert medians missed the 5% gate");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXL3 strided: %s\n", e.what());
        return 1;
    }
}
