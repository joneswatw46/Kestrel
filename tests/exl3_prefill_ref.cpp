// CPU contract and numerics for the fused EXL3 prefill plan and tiled GEMM.
#include "basalt/kernels/cpu/exl3_prefill_ref.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/exl3_tile.hpp"
#include "exl3_prompt_case.hpp"
#include "models/mistral5/prefill_timing.hpp"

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

struct FakeEvents {
    using Event = int;
    struct Counts {
        int records = 0, waits = 0, reads = 0, destroys = 0;
    };
    Counts& count;
    bool on;
    bool enabled() const { return on; }
    Event record() { return ++count.records; }
    void destroy(Event) { ++count.destroys; }
    void wait(Event e) {
        require(e == count.records, "only wait on final event");
        ++count.waits;
    }
    float elapsed(Event start, Event end) {
        require(count.waits == 1, "read timing after pass wait");
        ++count.reads;
        return (float) (end - start);
    }
};

static void check_timing() {
    using Clock = nano::PrefillStageClock<FakeEvents>;
    using S = nano::PrefillStage;
    Clock* active = nullptr;
    FakeEvents::Counts counts;
    using Sample = basalt::kernels::exl3_tile::UpTiming;
    require(Sample{200, 100, 2 * 16}.covers(2, 2048) && !Sample{200, 100, 32}.covers(2, 2049),
            "whole-chunk fallback validates bands against the actual expert width");
    require(Sample{}.covers(0) && Sample{}.epilogue_ms(7) == 0, "no tile work");
    const Sample up{400, 100, 2 * 25 * 32};
    require(up.covers(50) && !up.covers(51) && !Sample{1, 2, 32}.covers(1) &&
            !Sample{1, 0, 32}.covers(1), "reject missing or inconsistent CTA samples");
    {
        Clock observer(active, {counts, true}, [](S) {});
        require(!observer.measuring(), "observer does not instrument fused kernels");
    }
    {
        Clock pass(active, {counts, false});
        require(!active && counts.records == 0, "disabled pass publishes no clock and records no events");
    }
    {
        Clock pass(active, {counts, true});
        require(active == &pass && pass.measuring(), "publish this pass only");
        for (int chunk = 0; chunk < 2; ++chunk)
            for (S s : {S::Route, S::Sort, S::Bounds, S::Plan, S::Dequant, S::Gather, S::Up, S::Activation,
                        S::Down, S::Scatter, S::TileUp, S::TileDown, S::Small, S::SmallActivation, S::Small,
                        S::Fused, S::FusedUp, S::Fused2Output, S::Combine, S::Experts, S::Attention, S::Finish})
                pass.mark(s);
        require(counts.waits == 0 && counts.reads == 0, "no waits or reads between marks or chunks");
        const auto t = pass.finish();
        require(counts.waits == 1 && counts.reads == counts.records, "one wait, adjacent intervals and end-to-end");
        require(t[S::Up] == 2 && t[S::Scatter] == 2 && t[S::TileUp] == 2 && t[S::TileDown] == 2 &&
                t.experts() == 40, "both chunks contribute exactly once");
        const Sample legacy{200, 100, 2 * 25 * 32};
        require(t.activation(up.epilogue_ms(t[S::TileUp]), legacy.epilogue_ms(t[S::FusedUp])) == 7.5 &&
                t.small() == 6 && t.fused() == 6,
                "GEMM, small runs, tile and both whole-chunk fallbacks contribute exactly once");
        require(t.total == 45 && t.total == t.experts() + t[S::Attention] + t[S::Finish] + t[S::Other],
                "coarse intervals plus pass overhead equal independently timed total");
    }
    require(!active && counts.records == counts.destroys, "release completed pass events");
    {
        FakeEvents::Counts c;
        Clock pass(active, {c, true});
        using Path = nano::ExpertPath;
        const int lengths[] = {1,24,25,128,129,256,257,320,321,640,641,1024,1025,16384};
        for (int i = 0; i < 14; ++i) require(nano::expert_bin(lengths[i]) == i / 2, "expert bin boundary");
        const int32_t bounds[] = {0, 321, 961, 1985};
        const int experts[] = {0, 1, 2};
        require(pass.gemm_group(bounds, experts, 3) == 2, "stop GEMM batch at histogram boundary");
        pass.mark(S::Up);
        pass.mark(S::Down);
        pass.end_group();
        pass.mark(S::Plan);
        pass.begin_group(Path::Pipeline, {0, 0, 0, 0, 0, 1024});
        pass.mark(S::TileUp);
        pass.mark(S::TileDown);
        pass.end_group();
        pass.begin_group(Path::Small, {10, 30});
        pass.mark(S::Small);
        pass.end_group();
        const auto t = pass.finish();
        require(t.bins[4].pairs == 961 && t.bins[4][Path::Gemm] == 2 && t.bins[5].pairs == 1024 &&
                t.bins[5][Path::Pipeline] == 2 && !t.bins[5].apportioned && t.experts() == 6,
                "time each group once without charging plan or inflating stage totals");
        require(t.bins[0].pairs == 10 && t.bins[1].pairs == 30 && t.bins[1].apportioned &&
                t.bins[0][Path::Small] == .25 && t.bins[1][Path::Small] == .75, "indivisible fused interval");
    }
    {
        FakeEvents::Counts c;
        Clock pass(active, {c, true});
        using Path = nano::ExpertPath;
        for (bool separate : {false, true}) {
            pass.begin_group(Path::Fused, {10, 30});
            pass.mark(S::Fused);  // plan
            if (separate) pass.mark(S::Fused);  // input and MMA
            pass.mark(separate ? S::Fused2Output : S::FusedUp);
            pass.mark(S::Fused);  // down
            pass.end_group();
            pass.mark(S::Combine);
        }
        const auto t = pass.finish();
        require(t.fused() == 7 && t.experts() == 9 && t.activation(0, .25) == 1.25 &&
                t.bins[0].pairs == 20 && t.bins[1].pairs == 60 &&
                t.bins[0].apportioned && t.bins[1].apportioned &&
                t.bins[0][Path::Fused] == 1.75 && t.bins[1][Path::Fused] == 5.25,
                "split whole-chunk events share one histogram group per chunk");
    }
    {
        FakeEvents::Counts c;
        Clock pass(active, {c, true});
        using Path = nano::ExpertPath;
        const int32_t bounds[] = {0, 2049, 4097};
        const int experts[] = {0, 1};
        for (int chunk = 0; chunk < 2; ++chunk) {
            pass.begin_group(Path::Pipeline, {0, 0, 0, 0, 0, 0, 2047});
            pass.mark(S::TileUp);
            pass.end_group();
            require(pass.gemm_group(bounds, experts, 2) == 2, "keep hot batch");
            pass.mark(S::Up);
            pass.mark(S::Up);
            pass.end_group();
        }
        const auto b = pass.finish().bins[6];
        require(!b.apportioned && b.pairs == 12288 && b.path_pairs[(size_t) Path::Pipeline] == 4094 &&
                b.path_pairs[(size_t) Path::Gemm] == 8194 && b[Path::Pipeline] == 2 && b[Path::Gemm] == 4,
                "mixed hot bin across chunks and waves");
    }
    {
        Clock stopped(active, {counts, true});
        stopped.mark(S::Gather);
    }
    require(!active && counts.waits == 1 && counts.records == counts.destroys, "release stopped pass without reporting");
}

static void check_live_ranges(int rows, bool mixed) {
    auto g = exl3_case::geometry(mixed);
    const size_t planes = exl3_case::planes(g, rows);
    const nano::WorkScratchPlan plan(g, rows, true, true, planes);
    require(plan.split && plan.overlay && plan.fit, "Nano prompt overlays the update on expert rows");
    // Use FP32 offsets, placing the separate ffh allocation immediately after proj.
    const int64_t out = plan.front, upd = out + plan.offset, ffh = plan.proj / sizeof(float);
    const int64_t lat = plan.packed_latent(upd, ffh);
    require(out + plan.pairs <= ffh, "expert outputs stay within proj");
    require(lat + plan.latent <= out || out + plan.pairs <= lat, "FP32 latent survives all expert scatters");
    require(lat == ffh && lat + plan.latent <= ffh + rows * plan.wide, "latent fits existing FFN scratch");
    require(plan.overlay && plan.fit && (!plan.pack || plan.prefix + plan.latent <= out),
            "combined latent in xr is separate from expert rows");

    const int64_t old = upd + plan.logits;
    require(old == out + 6LL * rows * g.n_latent && old + plan.latent == out + 7LL * rows * g.n_latent,
            "old latent overlaps output rows [6R,7R)");
    const auto ids = exl3_case::choices(g, rows);
    std::vector<int32_t> bounds(g.n_expert + 1);
    for (int e : ids) ++bounds[e + 1];
    for (int e = 0; e < g.n_expert; ++e) {
        require(bounds[e + 1] == rows * g.n_used / g.n_expert, "uniform expert hits");
        bounds[e + 1] += bounds[e];
    }
    std::vector<int> small, gemm;
    nano::prompt_exl3_split(bounds.data(), g.n_expert, small, gemm);
    require(small.empty() && (int) gemm.size() == g.n_expert && gemm.front() == 0 &&
                gemm[nano::kExl3PromptDq] == 8 && ids[6 * rows] == 0 && ids[8] == 8,
            "expert 0 scatters over old token 0 before expert 8 gathers it");
    if (rows == 16384)
        require(6 * rows == 9830 * g.n_used + 4 && bounds[1] == 320, "16K destination 98304 and 320 hits");

    require(!nano::WorkScratchPlan(g, rows, true, false, planes).fit, "tier budget remains disjoint");
    require(!nano::WorkScratchPlan(g, 1, false, false, 0).fit, "decode and draft keep independent storage");
    const auto separate = nano::WorkScratchPlan(g, rows, true, true, plan.proj);
    require(!separate.overlay && separate.packed_latent(upd, ffh) == old, "separate update retains original packing");
    g.ex_gu_type = g.ex_d_type = nano::kTypeMxfp4;
    g.exl3_v8 = false;
    require(nano::WorkScratchPlan(g, rows, true, true, planes).packed_latent(upd, ffh) == old,
            "MXFP4 quantizes before scatter and keeps its layout");
}

int main() {
    check_timing();
    for (int rows : {4096, 16384})
        for (bool mixed : {false, true}) check_live_ranges(rows, mixed);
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
