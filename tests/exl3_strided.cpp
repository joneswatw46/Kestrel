// Exercise the production host plan with sorted pair IDs as stand-ins for
// rows. Each original pair must appear exactly once under its own expert.
#include "models/mistral5/prompt_exl3_batch.hpp"
#include "exl3_prompt_case.hpp"

#include <cstdio>
#include <random>
#include <stdexcept>

namespace nano = basalt::models::mistral5;

static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct Counts {
    int calls = 0, padding = 0, compact = 0;
    nano::Exl3TilePlan tiles;
};

static Counts check(const std::vector<int>& lengths, bool strided, bool tiled = false,
                    bool pipeline = false, bool mixed = false) {
    namespace t = basalt::kernels::exl3_tile;
    std::vector<int32_t> bounds{0};
    for (int n : lengths) bounds.push_back(bounds.back() + n);
    std::vector<int> small, gemm;
    nano::prompt_exl3_split(bounds.data(), (int) lengths.size(), small, gemm);
    if (strided) nano::prompt_exl3_order_by_rows(bounds.data(), gemm);
    std::vector<int> seen(bounds.back());
    for (int e : small) {
        require(lengths[e] <= 24, "large run in small path");
        for (int i = bounds[e]; i < bounds[e + 1]; ++i) ++seen[i];
    }
    Counts result;
    constexpr int batch = nano::kExl3PromptDq, capacity = batch * nano::kExl3PromptGemmTile;
    if (tiled) {
        result.tiles = nano::prompt_exl3_tiles(bounds.data(), gemm, pipeline, false, mixed);
        if (pipeline) {
            std::vector<int> scheduled(lengths.size());
            const auto& schedule = result.tiles.groups[0].schedule;
            for (int b = 0; b < t::kBuckets; ++b) {
                for (const auto& page : schedule.buckets[b]) {
                    require(page.size > 0 && page.size <= t::kPage, "invalid launch size");
                    for (int j = 0; j < page.size; ++j) {
                        const auto s = page.segments[j];
                        const int e = s.expert;
                        require(e < (int) lengths.size() && s.count && (s.count - 1) / 64 == b, "wrong CTA bucket");
                        require(s.start >= bounds[e] && s.start + s.count <= bounds[e + 1], "cross-expert segment");
                        for (int r = 0; r < s.count; ++r) ++seen[s.start + r];
                        ++scheduled[e];
                    }
                }
            }
            for (size_t e = 0; e < lengths.size(); ++e) {
                const bool segmented = lengths[e] > 24 && (!mixed || lengths[e] < 2048);
                require(scheduled[e] == (segmented ? (lengths[e] + 319) / 320 : 0), "segment count");
            }
        }
        int short_runs = 0, long_runs = 0, rows = 0;
        for (int e = 0; e < (int) lengths.size(); ++e) {
            if (lengths[e] < 25 || (!pipeline && lengths[e] > 320) ||
                (pipeline && mixed && lengths[e] >= 2048)) continue;
            if (lengths[e] <= 128) ++short_runs;
            else ++long_runs;
            rows += lengths[e];
            if (!pipeline) for (int i = bounds[e]; i < bounds[e + 1]; ++i) ++seen[i];
        }
        require(result.tiles.small == short_runs && result.tiles.large == long_runs && result.tiles.rows == rows,
                "whole-run tile selection");
    }
    if (strided)
        require(std::is_sorted(gemm.begin(), gemm.end(), [&](int a, int b) {
            return lengths[a] > lengths[b] || (lengths[a] == lengths[b] && a < b);
        }), "remaining matrix slots lost stable length order");
    for (int i = 0; i < (int) gemm.size(); ) {
        const int tile = nano::kExl3PromptGemmTile;
        const int count = std::min(batch, (int) gemm.size() - i);
        for (int skip = 0; ; skip += tile) {
            const auto p = nano::prompt_exl3_gemm_wave(bounds.data(), gemm.data() + i, count, skip, strided, tile);
            require(p.packed <= capacity, "wave exceeds scratch");
            if (!p.live) break;
            require(nano::prompt_exl3_wave_fits(p, count, bounds.back(), capacity, tile), "wave bounds");
            require(!p.pitch || (strided && p.live >= 2 && p.pitch <= tile), "unexpected strided wave");
            std::vector<int> packed(p.packed, -1);
            int useful = 0, live = 0;
            for (int j = 0; j < count; ++j) {
                const int e = gemm[i + j], n = p.wave.rows[j];
                require(lengths[e] > 24 && n == std::clamp(lengths[e] - skip, 0, tile), "incorrect run");
                if (!n) continue;
                require(!p.pitch || (j == live && n <= p.pitch), "missing slot or short stride");
                require(p.offset[j] == (p.pitch ? j * p.pitch : useful), "overlapping rows");
                require(p.offset[j] + n <= p.packed, "out of bounds");
                require(p.wave.start[j] == bounds[e] + skip, "wrong expert");
                for (int r = 0; r < n; ++r) packed[p.offset[j] + r] = p.wave.start[j] + r;
                useful += n;
                ++live;
            }
            for (int j = 0; j < count; ++j) {
                const int n = p.wave.rows[j];
                for (int r = 0; r < n; ++r) {
                    const int id = packed[p.offset[j] + r];
                    require(id == bounds[gemm[i + j]] + skip + r, "scatter changed pair");
                    ++seen.at(id);
                }
                if (n && p.pitch) for (int r = n; r < p.pitch; ++r)
                    require(packed[j * p.pitch + r] == -1, "padding contains real pair");
            }
            require(live == p.live && p.packed == (p.pitch ? live * p.pitch : useful), "wave size");
            require(16 * (p.packed - useful) <= useful, "padding budget exceeded");
            if (!p.pitch && live > 1) ++result.compact;
            result.calls += p.pitch ? 1 : live;
            result.padding += p.packed - useful;
        }
        i += count;
    }
    for (int hits : seen) require(hits == 1, "missing or duplicate pair");
    return result;
}

// Reconstruct the PTX ldmatrix.x4 lane mapping independently of the
// production address functions. Every accumulator has one output owner.
static void check_layout(int rows) {
    namespace t = basalt::kernels::exl3_tile;
    std::vector<int> output(rows * 128);
    for (int warp = 0; warp < 16; ++warp) {
        for (int lane = 0; lane < 32; ++lane) {
            for (int strip = 0; strip < rows / 64; ++strip) {
                const int r = t::row_base(warp, strip), c = t::col_base(warp);
                for (int j = 0; j < 4; ++j) {
                    for (int u = 0; u < 4; ++u) {
                        const int row = r + lane / 4 + 8 * (u / 2);
                        const int col = c + 8 * j + 2 * (lane % 4) + u % 2;
                        require(row < rows && col < 128, "MMA accumulator coordinate");
                        ++output[row * 128 + col];
                    }
                    const int supplier = 8 * j + lane / 4;
                    for (int k = 0; k < 64; k += 16) {
                        for (int e = 0; e < 2; ++e) {
                            const int offset = 2 * (lane % 4) + e;
                            const int a = t::a_address(r, k, supplier) + offset;
                            require(a < rows * 64 && a == t::activation(r + 8 * (j % 2) + lane / 4,
                                    k + 8 * (j / 2) + offset), "A lane permutation");
                            for (int n : {c, c + 16}) {
                                const int b = t::b_address(n, k, supplier) + offset;
                                const int out = n + 8 * (j / 2) + lane / 4;
                                const int rot = (out % 16 + 2 * (out / 16)) % 16;
                                require(b == (out / 16 * 16 + rot) * 72 + k + 8 * (j % 2) + offset,
                                        "B lane permutation");
                                const int rot1 = (out % 16 + out / 16) % 16;
                                require(t::pipeline_b_address(n, k, supplier) + offset ==
                                        (out / 16 * 16 + rot1) * 72 + k + 8 * (j % 2) + offset,
                                        "pipeline B lane permutation");
                            }
                        }
                    }
                }
            }
        }
    }
    for (int hits : output) require(hits == 1, "missing or duplicate MMA output");
}

// Decode the two half values delivered to each lane by each of the
// four non-transposed 8x8 ldmatrix groups of the whole-chunk fallback.
static void check_fused_layout() {
    namespace t = basalt::kernels::exl3_tile;
    constexpr int pitch = 136;
    for (int n = 0; n < 128; n += 8)
        for (int k = 0; k < 128; k += 16)
            for (int lane = 0; lane < 32; ++lane)
                for (int elem = 0; elem < 4; ++elem) {
                    const int reg = (n % 16) / 8 * 2 + elem / 2;
                    const int supplier = reg * 8 + lane / 4;
                    const int base = t::fused_b_address(n / 16 * 16, k, supplier, pitch);
                    const int at = base + 2 * (lane % 4) + elem % 2;
                    const int out = n + lane / 4, in = k + 2 * (lane % 4) + (elem / 2) * 8 + elem % 2;
                    require(at == out * pitch + in, "whole-chunk B fragment must read W[out][in]");
                }
}

int main() {
    check_fused_layout();
    namespace t = basalt::kernels::exl3_tile;
    for (int n = 64; n <= 320; n += 64) check_layout(n);
    for (int r = 0; r < 16; ++r) {
        bool banks[32]{};
        for (int group = 0; group < 8; ++group) {
            const int bank = t::pipeline_weight(16 * group + r, 0) / 2 % 32;
            require(!banks[bank], "B store groups alias banks");
            banks[bank] = true;
        }
    }
    std::vector<int> lengths;
    for (int n = 0; n <= 321; ++n) lengths.push_back(n);
    check(lengths, true, true, true);
    check(std::vector<int>(512, 320), true, true, true);
    // Replay the GPU 4096/17 fixture, including the twelve small-run hits.
    std::vector<int> long_runs(512);
    for (int i = 0; i < 4096 * 10; ++i)
        ++long_runs[i < 120 && i % 10 == 0 ? 511 : (i * 37) % 17];
    const auto current = check(long_runs, true, true, true), old = check(long_runs, true, true);
    require(current.tiles.rows == 40948 && !current.calls, "all 17 hot runs on pipeline");
    require(!old.tiles.rows && old.calls == 6, "legacy 8+8+1 batches with tail");
    for (int n : {321, 322, 383, 384, 511, 639, 640, 641, 1024, 1025, 2048, 2049, 2409, 4096, 4097, 16384})
        require(check({n, n}, true, true, true).tiles.rows == 2 * n, "pipeline boundary");
    check(std::vector<int>(256, 640), true, true, true); // multiple pages and offsets above 65535
    check({2561, 2409, 2408, 2049, 2048, 641, 512, 320, 24}, true, true, true);
    auto g = exl3_case::geometry(false);
    for (int capacity : {512, 4096, 16384}) {
        for (int n : {1, 257, capacity - 1, capacity}) {
            for (int width : {4096, 12288}) {
                const auto plan = nano::prompt_exl3_ffn(g, capacity, n, 3072, width, 3072);
                const size_t plane = (size_t) n * width;
                require(plan && plan.hidden_offset == 2 * plane &&
                        plan.hidden_offset + plane <= (size_t) capacity * 10 * 4096, "FFN hidden overlap");
                require(plan.weight_bytes >= 2ull * 3072 * width && plan.weight_bytes <= 8ull * 2048 * 4096 * 4,
                        "one full FFN reconstruction per projection fits expert product bank");
            }
        }
    }
    auto narrow = g;
    narrow.n_used = 8;
    require(!nano::prompt_exl3_ffn(narrow, 16384, 16384, 3072, 12288, 3072) &&
            !nano::prompt_exl3_ffn(g, 512, 513, 3072, 4096, 3072) &&
            !nano::prompt_exl3_ffn(g, 512, 512, 3072, 4096, 4096) &&
            !nano::prompt_exl3_ffn(exl3_case::geometry(true), 512, 512, 3072, 4096, 3072),
            "reject undersized, mixed-rate or incompatible FFN banks");
    require(nano::prompt_exl3_tile_supported(g, 166, 166), "Nano K2=6");
    require(!nano::prompt_exl3_tile_supported(g, 166, 164) &&
            !nano::prompt_exl3_tile_supported(g, 168, 166) &&
            !nano::prompt_exl3_tile_supported(exl3_case::geometry(true), 166, 166), "unsupported EXL3 rate");
    g.n_latent = 1024;
    require(!nano::prompt_exl3_tile_supported(g, 166, 166), "unsupported geometry");
    auto policy = [](const char* mode, const char* grouped) {
        return nano::prompt_exl3_batch_policy(mode, nano::prompt_exl3_grouped(grouped));
    };
    require(policy(nullptr, nullptr).pipeline && policy("", "").pipeline && policy("pipeline", nullptr).pipeline,
            "default and explicit pipeline");
    const auto legacy = policy("tile", nullptr);
    require(legacy.tile && !legacy.pipeline && legacy.strided && legacy.grouped, "hybrid fallback");
    for (const char* mode : {"strided", "gemm", "strided-scalar", "fused", "fused2"})
        require(!policy(mode, nullptr).pipeline && !policy(mode, nullptr).tile, "legacy rollback");
    require(!policy(nullptr, "on").pipeline, "grouped override");
    auto def = policy(nullptr, nullptr);
    require(def.strided && def.tile && def.mixed && !def.grouped && def.vector_activation, "default hybrid dispatch");
    require(policy("", "").mixed && !policy("", "").grouped, "empty default");
    const auto pure = policy("pipeline", nullptr);
    require(!pure.mixed && pure.grouped && !pure.vector_activation && pure.strided, "pure pipeline control");
    require(!policy("pipeline", "0").grouped && policy("pipeline", "1").grouped &&
            policy(nullptr, "0").mixed && !policy(nullptr, "1").mixed, "manual grouped precedence");
    auto route = [&](const std::vector<int>& runs) {
        return check(runs, def.strided, def.tile, def.pipeline, def.mixed);
    };
    const auto edge = route({2049, 24, 2047, 0, 25, 2048, 1, 321});
    require(edge.tiles.rows == 2393 && edge.calls == 2, "hot split before segmentation");
    require(route({2048}).calls == 1 && route({4097, 321}).calls == 3, "single hot compact waves");
    require(route(std::vector<int>(9, 2049)).calls == 4, "8+1 across waves");
    require(route({2082, 2081, 2047}).padding == 1, "second wave padding");
    require(route({2082, 2077, 2047}).compact == 1, "reject excessive tail padding");
    require(check({24, 25, 320, 321, 2047, 2048}, true, true, false, true).tiles.rows == 345,
            "self-check failure restores whole-run tile cutoff");
    route({16384, 16384, 16384, 16384, 2047, 8192, 25, 2049, 24});
    route({2047, 2048, 2049, 4097, 24});  // fresh chunk, reclassify expert IDs
    require(policy(nullptr, "0").tile && !policy(nullptr, "0").grouped, "disable grouped fallback");
    require(!policy(nullptr, "1").strided && !policy(nullptr, "1").tile && policy(nullptr, "on").grouped,
            "legacy compact grouped");
    require(policy("strided", nullptr).strided && !policy("strided", nullptr).tile &&
            !policy("strided", nullptr).grouped && policy("strided", "1").grouped, "fixed strided rollback");
    const auto scalar = policy("strided-scalar", nullptr);
    require(scalar.strided && !scalar.tile && !scalar.grouped && !scalar.vector_activation &&
            policy("strided", nullptr).vector_activation, "isolate scalar activation");
    require(!policy("gemm", nullptr).tile && !policy("gemm", nullptr).grouped, "GEMM rollback");
    require(nano::prompt_exl3_strided("strided"), "opt-in");
    require(!nano::prompt_exl3_strided(nullptr), "default changed");
    for (auto mode : {"", "gemm", "fused", "fused2", "strided2"})
        require(!nano::prompt_exl3_strided(mode), "unexpected opt-in");
    require(check({34, 30}, true).padding == 4, "exact 1/16 padding");
    require(check({34, 29}, true).calls == 2, "excess padding must fall back");
    require(check({24, 0, 25, 1}, true).calls == 1, "singleton fallback");
    require(check({4097, 2049, 2048}, true).calls == 4, "long tail fallback");
    for (bool on : {false, true}) {
        check({2048, 2049, 0, 24, 4097, 16384, 25, 4100, 8192, 4096, 1, 2033, 26}, on);
        for (int rows : {258, 512, 4096, 16384}) {
            const int active = rows < 4096 ? 64 : 512;
            std::vector<int> runs(512);
            for (int i = 0; i < rows * 10; ++i) ++runs[i % active];
            const auto c = check(runs, on);
            require(c.calls == (on ? active / 8 : active), "balanced projection launch count");
            std::printf("rows=%d strided=%d calls/projection=%d padding=%d\n", rows, on, c.calls, c.padding);
        }
    }
    // Alternating lengths require reordering to batch without wasted work.
    std::vector<int> skew;
    for (int i = 0; i < 256; ++i) skew.insert(skew.end(), {80, 560});
    require(check(skew, true).calls == 64, "length bucketing");

    // 16384 x 10 pairs, distinct lengths over a wide range, shuffled by expert.
    for (int e = 0; e < 512; ++e) {
        const int rank = (e * 37) % 512;
        skew[e] = 64 + rank + (rank >= 256);
    }
    const auto ragged = check(skew, true);
    require(ragged.calls == 64 && ragged.padding == 1792, "ragged batching");
    std::printf("ragged rows=16384 calls/projection=%d padding=%d\n", ragged.calls, ragged.padding);

    const auto segmented = check(skew, true, true, true);
    require(!segmented.calls && segmented.tiles.rows == 163840 && segmented.tiles.large == 447,
            "16K skew fully segmented");
    const auto hybrid = check(skew, true, true);
    require(hybrid.calls == 32 && hybrid.padding == 896 && hybrid.tiles.rows == 49024, "16K mixed dispatch");
    std::printf("16K skew calls/projection=%d padding=%d tiled=%d pairs=%d\n",
                hybrid.calls, hybrid.padding, hybrid.tiles.large + hybrid.tiles.small, hybrid.tiles.rows);
    const auto balanced = check(std::vector<int>(512, 320), true, true);
    require(!balanced.calls && balanced.tiles.large == 512 && balanced.tiles.rows == 163840, "16K whole run");
    require(check(std::vector<int>(512, 80), true, true).tiles.small == 512, "4K whole run");
    check({0, 1, 24, 25, 64, 127, 128, 129, 255, 319, 320, 321, 2048, 2049, 16384}, true, true);
    std::vector<int> uneven(128, 320);
    for (int e = 0; e < 8; ++e) {
        const int move = e < 4 ? 100 : 1;
        uneven[e] -= move;
        uneven[e + 64] += move;
    }
    const auto mixed = check(uneven, true, true);
    require(mixed.compact == 1 && mixed.tiles.rows == 37996 && mixed.padding == 0, "compact fallback");
    require(check(uneven, true).compact == 2, "fixed compact batches");
    std::mt19937 rng(167);
    for (int trial = 0; trial < 512; ++trial) {
        std::vector<int> runs(1 + rng() % 64);
        for (int& n : runs) n = rng() % (trial % 2 ? 2050 : 600);
        if (trial % 4 == 0) runs.back() = 16384;
        check(runs, true, true);
        check(runs, true, true, true);
        route(runs);
    }
}
