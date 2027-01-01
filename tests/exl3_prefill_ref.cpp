// CPU contract and numerics for the fused EXL3 prefill plan and tiled GEMM.
#include "basalt/kernels/cpu/exl3_prefill_ref.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/mistral5/pack.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace nano = basalt::models::mistral5;

static int g_fails = 0;

static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_fails;
    }
}

static void fill_bytes(std::vector<uint8_t>& w, uint32_t seed) {
    for (size_t i = 0; i < w.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        w[i] = (uint8_t) (seed >> 24);
    }
}

int main() {
    require(nano::prompt_exl3_short_chunk(256), "short chunk stays on the decode fused kernel");
    require(nano::prompt_exl3_long_chunk(257), "257-row chunk is a long uniform prefill");
    require(nano::prompt_exl3_long_chunk(4096), "a 4096-token prompt takes the long uniform prefill path");
    require(!nano::prompt_exl3_use_fused_prefill(), "the default long uniform path is reconstruct-then-GEMM");
    require(nano::kExl3PrefillTileRows == 64 && nano::kExl3PrefillTileRowsMin == 32, "prefill tiles are 32/64 rows");

    std::vector<int32_t> bounds = {0, 10, 42, 42, 107};
    nano::Exl3PrefillTileHost tiles[16];
    const int n = nano::prompt_exl3_prefill_plan(bounds.data(), 4, tiles, 16);
    require(n == 4, "plan emits one tile per 32/64-row run");
    require(tiles[0].expert == 0 && tiles[0].start == 0 && tiles[0].count == 10, "short expert stays one tail tile");
    require(tiles[1].expert == 1 && tiles[1].count == 32, "32-row expert uses the 32-row tile");
    require(tiles[2].expert == 3 && tiles[2].start == 42 && tiles[2].count == 64, "65-row expert starts with 64");
    require(tiles[3].expert == 3 && tiles[3].start == 106 && tiles[3].count == 1, "65-row expert ends with a 1-row tail");
    int covered = 0;
    for (int i = 0; i < n; ++i) covered += tiles[i].count;
    require(covered == 107, "tiles cover every sorted pair");
    require(nano::prompt_exl3_prefill_max_tiles(16384, 10, 512) >= 16384 * 10 / 32 + 512, "tile cap covers a 16K chunk");

    constexpr int kType = 166;  // 3.0 bpw, k2 = 6
    constexpr int n_in = 128, n_out = 128, rows = 40;
    std::vector<uint8_t> trellis((size_t) n_in * n_out * 6 / 16);
    fill_bytes(trellis, 7);
    std::vector<uint16_t> suh(n_in), svh(n_out), x((size_t) rows * n_in);
    for (int i = 0; i < n_in; ++i) suh[(size_t) i] = basalt::kernels::f16_from_f32(0.5f + 0.01f * (float) (i % 17));
    for (int i = 0; i < n_out; ++i) svh[(size_t) i] = basalt::kernels::f16_from_f32(0.75f + 0.01f * (float) (i % 13));
    for (size_t i = 0; i < x.size(); ++i) x[i] = basalt::kernels::f16_from_f32(0.02f * (float) ((int) i % 29) - 0.2f);

    std::vector<float> y_ref((size_t) rows * n_out), y_tile((size_t) rows * n_out);
    cpu::exl3_prefill_gemm_ref(kType, n_in, n_out, trellis.data(), suh.data(), svh.data(), x.data(), rows, y_ref.data());
    cpu::exl3_prefill_gemm_tiled(kType, n_in, n_out, trellis.data(), suh.data(), svh.data(), x.data(), rows, y_tile.data());
    double max_abs = 0, max_rel = 0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        const double d = std::fabs((double) y_ref[i] - (double) y_tile[i]);
        const double den = std::max(1e-6, std::fabs((double) y_ref[i]));
        if (d > max_abs) max_abs = d;
        if (d / den > max_rel) max_rel = d / den;
    }
    require(max_abs < 1e-4 && max_rel < 1e-4, "tiled reconstruct+GEMM matches the full FP16-GEMM reference");

    std::vector<uint16_t> w((size_t) n_out * n_in);
    cpu::exl3_reconstruct_f16(kType, n_in, n_out, trellis.data(), suh.data(), svh.data(), w.data());
    bool finite = true;
    for (uint16_t h : w) {
        const float v = basalt::kernels::f32_from_f16(h);
        if (!std::isfinite(v)) finite = false;
    }
    require(finite, "reconstructed FP16 weights are finite");

    // A 4096-token prompt, top-10 of 512, is well past the 256-row short path.
    // Compare the long-path tiled product with the full FP16-GEMM reference.
    constexpr int prompt_rows = 4096, n_used = 10, n_expert = 512;
    std::vector<int32_t> long_bounds((size_t) n_expert + 1, 0);
    const int long_pairs = prompt_rows * n_used;
    for (int e = 0; e < n_expert; ++e)
        long_bounds[(size_t) e + 1] = (int32_t) ((int64_t) (e + 1) * long_pairs / n_expert);
    std::vector<nano::Exl3PrefillTileHost> long_tiles(
        (size_t) nano::prompt_exl3_prefill_max_tiles(prompt_rows, n_used, n_expert));
    const int long_n = nano::prompt_exl3_prefill_plan(long_bounds.data(), n_expert, long_tiles.data(), (int) long_tiles.size());
    require(long_n > 0, "4096-token plan produces tiles");
    int long_covered = 0;
    for (int i = 0; i < long_n; ++i) long_covered += long_tiles[(size_t) i].count;
    require(long_covered == long_pairs, "4096-token plan covers every pair");
    const int expert_rows = long_bounds[1] - long_bounds[0];
    require(expert_rows > 0, "a 4096-token prompt routes pairs to the first expert");
    require(!nano::prompt_exl3_short_chunk(prompt_rows), "a 4096-token chunk leaves the short fused path");

    std::vector<uint16_t> x_long((size_t) expert_rows * n_in);
    for (size_t i = 0; i < x_long.size(); ++i)
        x_long[i] = basalt::kernels::f16_from_f32(0.01f * (float) ((int) i % 23) - 0.1f);
    std::vector<float> y_long_ref((size_t) expert_rows * n_out), y_long_tile((size_t) expert_rows * n_out);
    cpu::exl3_prefill_gemm_ref(kType, n_in, n_out, trellis.data(), suh.data(), svh.data(), x_long.data(), expert_rows,
                               y_long_ref.data());
    cpu::exl3_prefill_gemm_tiled(kType, n_in, n_out, trellis.data(), suh.data(), svh.data(), x_long.data(), expert_rows,
                                 y_long_tile.data());
    double long_abs = 0;
    for (size_t i = 0; i < y_long_ref.size(); ++i) {
        const double d = std::fabs((double) y_long_ref[i] - (double) y_long_tile[i]);
        if (d > long_abs) long_abs = d;
    }
    require(long_abs < 1e-4, "4096-token long-path tiled GEMM matches the FP16-GEMM reference");

    if (g_fails) {
        std::fprintf(stderr, "%d checks failed\n", g_fails);
        return 1;
    }
    std::printf("exl3 prefill reference: plan and tiled GEMM match\n");
    return 0;
}
