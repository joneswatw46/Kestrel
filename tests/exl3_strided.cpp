// Exercise the production host plan with sorted pair IDs as stand-ins for
// rows. Each original pair must appear exactly once under its own expert.
#include "models/mistral5/pack.hpp"

#include <cstdio>
#include <stdexcept>

namespace nano = basalt::models::mistral5;

static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

struct Counts {
    int calls = 0, padding = 0;
};

static Counts check(const std::vector<int>& lengths, bool strided) {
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
    constexpr int batch = nano::kExl3PromptDq, tile = nano::kExl3PromptGemmTile;
    for (int i = 0; i < (int) gemm.size(); i += batch) {
        const int count = std::min(batch, (int) gemm.size() - i);
        for (int skip = 0; ; skip += tile) {
            const auto p = nano::prompt_exl3_gemm_wave(bounds.data(), gemm.data() + i, count, skip, strided);
            require(p.packed <= batch * tile, "wave exceeds scratch");
            if (!p.live) break;
            require(!p.pitch || (strided && p.live >= 2 && p.pitch <= tile), "unexpected strided wave");
            int useful = 0, live = 0;
            for (int j = 0; j < count; ++j) {
                const int e = gemm[i + j], n = p.wave.rows[j];
                require(lengths[e] > 24 && n == std::clamp(lengths[e] - skip, 0, tile), "incorrect run");
                if (!n) continue;
                require(!p.pitch || (j == live && n <= p.pitch), "missing slot or short stride");
                require(p.offset[j] == (p.pitch ? j * p.pitch : useful), "overlapping rows");
                require(p.offset[j] + n <= p.packed, "out of bounds");
                require(p.wave.start[j] == bounds[e] + skip, "wrong expert");
                for (int r = 0; r < n; ++r) ++seen[p.wave.start[j] + r];
                useful += n;
                ++live;
            }
            require(live == p.live && p.packed == (p.pitch ? live * p.pitch : useful), "wave size");
            require(16 * (p.packed - useful) <= useful, "padding budget exceeded");
            result.calls += p.pitch ? 1 : live;
            result.padding += p.packed - useful;
        }
    }
    for (int hits : seen) require(hits == 1, "missing or duplicate pair");
    return result;
}

int main() {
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
}
