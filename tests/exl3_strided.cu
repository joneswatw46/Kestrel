// Exercise the real uniform prompt path, including sort, trellis reconstruction,
// activation and destination scatter. Only the layer inputs are synthetic.
#include "exl3_prompt_case.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/cublas_library.hpp"
#include "models/mistral5/prompt.hpp"

#include <cmath>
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
    void check_activation(PromptPath& path, cudaStream_t st, int width) {
        constexpr int rows = 1280;  // four 320-row runs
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
        }
        cudaEvent_t begin{}, end{};
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
        float ms[2][7];
        for (int i = 0; i < 7; ++i) {
            for (int j = 0; j < 2; ++j) {
                const int k = (i + j) % 2;
                check(cudaEventRecord(begin, st));
                if (k) expert_half(input, nullptr, path.exl3_gemm_act_, rows, width, 16.f, st);
                else expert_wave_activation(input, path.exl3_gemm_act_, rows, width, 16.f, st);
                check(cudaEventRecord(end, st));
                check(cudaEventSynchronize(end));
                check(cudaEventElapsedTime(&ms[k][i], begin, end));
            }
        }
        check(cudaEventDestroy(begin));
        check(cudaEventDestroy(end));
        for (auto& samples : ms) std::sort(samples, samples + 7);
        std::printf("EXL3 activation rows=%d median_ms vector=%.4f scalar=%.4f\n", rows, ms[0][3], ms[1][3]);
    }

    float run(int rows, int active, bool skew = false) {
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
            // Two tiles per expert, a singleton last batch and a small run.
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
            const bool grouped = !name && active == 128 && platform::cublas_gemm_grouped_batched_ex_available();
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
            check_activation(path, st, f);
        }

        compare(result("strided-scalar", 2 * fixed));
        if (skew) compare(result(nullptr, 64, 256, 49024));
        else if (active == 17) compare(result(nullptr, 8));  // multi-tile + singleton + small
        else if (active == 64) compare(result(nullptr, 0, 63, 5096));
        else if (active == 128) compare(result(nullptr, 0, 120, 37996));
        else compare(result(nullptr, 0, active, rows * g.n_used));

        cudaEvent_t start{}, end{};
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        // Rotate all three warmed paths. Require a gain over both baselines.
        const char* names[] = {"gemm", "strided", nullptr};
        float ms[3][7];
        for (int i = 0; i < 7; ++i) {
            for (int j = 0; j < 3; ++j) {
                const int k = (i + j) % 3;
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
        const float ratio = ms[2][3] / std::min(ms[0][3], ms[1][3]);
        std::printf("EXL3 expert microbench rows=%d active=%d skew=%d median_ms gemm=%.4f strided=%.4f default=%.4f ratio_to_best_old=%.4f\n",
                    rows, active, int(skew), ms[0][3], ms[1][3], ms[2][3], ratio);
        return ratio;
    }
};

}  // namespace basalt::models::mistral5

int main(int argc, char** argv) {
    using namespace basalt::models::mistral5;
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && !count)) return 77;
    try {
        check(status);
        for (int rows : {258, 512, 4096}) Exl3SessionFixture{}.run(rows, rows < 4096 ? 63 : 512);
        Exl3SessionFixture{}.run(512, 64);
        Exl3SessionFixture{}.run(4096, 128);
        Exl3SessionFixture{}.run(4096, 17);
        const float balanced = Exl3SessionFixture{}.run(16384, 512);
        const float skew = Exl3SessionFixture{}.run(16384, 512, true);
        if (argc == 2 && std::string(argv[1]) == "--require-speedup" && !(balanced <= 0.95f && skew <= 0.95f))
            throw std::runtime_error("16K expert median did not improve by 5%");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXL3 strided: %s\n", e.what());
        return 1;
    }
}
