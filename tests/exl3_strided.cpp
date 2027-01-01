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
    int calls = 0, padding = 0, reused = 0, compact = 0;
};

static Counts check(const std::vector<int>& lengths, bool strided, bool reuse = false) {
    const auto g = exl3_case::geometry(false);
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
    for (int i = 0; i < (int) gemm.size();) {
        const int remaining = (int) gemm.size() - i;
        const auto group = nano::prompt_exl3_batch(g, bounds.data(), gemm.data() + i, remaining, reuse);
        const int count = group.count;
        require(count >= 1 && count <= std::min(batch, remaining), "bad batch size");
        if (group.overwrite_up) {
            ++result.reused;
            require(reuse && strided, "unsafe bank reuse");
            for (int j = 0; j < count; ++j)
                require(lengths[gemm[i + j]] <= tile, "overwrote next tile's weights");
        } else {
            require(count == std::min(batch, remaining), "legacy batch size");
        }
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
            if (group.overwrite_up && count > 2)
                require(6ll * (1 << 20) * count + 6ll * p.packed * g.n_ff_exp <= (64ll << 20), "scratch budget");
            if (!p.pitch && live > 1) ++result.compact;
            result.calls += p.pitch ? 1 : live;
            result.padding += p.packed - useful;
        }
        i += count;
    }
    for (int hits : seen) require(hits == 1, "missing or duplicate pair");
    return result;
}

int main() {
    auto policy = [](const char* mode, const char* grouped) {
        return nano::prompt_exl3_batch_policy(mode, nano::prompt_exl3_grouped(grouped));
    };
    auto def = policy(nullptr, nullptr);
    require(def.strided && def.reuse && def.grouped, "default hybrid dispatch");
    require(policy("", "").reuse && policy("", "").grouped, "empty default");
    require(policy(nullptr, "0").reuse && !policy(nullptr, "0").grouped, "disable grouped fallback");
    require(!policy(nullptr, "1").strided && !policy(nullptr, "1").reuse && policy(nullptr, "on").grouped,
            "legacy compact grouped");
    require(policy("strided", nullptr).strided && !policy("strided", nullptr).reuse &&
            !policy("strided", nullptr).grouped && policy("strided", "1").grouped, "fixed strided rollback");
    require(!policy("gemm", nullptr).reuse && !policy("gemm", nullptr).grouped, "GEMM rollback");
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

    const auto cached = check(skew, true, true);
    require(cached.calls == 123 && cached.reused == 123 && cached.padding == 914, "16K adaptive waves");
    std::printf("adaptive rows=16384 calls/projection=%d padding=%d reused=%d\n",
                cached.calls, cached.padding, cached.reused);
    require(check(std::vector<int>(512, 320), true, true).reused == 128, "balanced 16K");
    require(check(std::vector<int>(512, 80), true, true).reused == 64, "balanced 4K");
    std::vector<int> uneven(64, 80);
    for (int i = 0; i < 4; ++i) {
        uneven[i] = 110;
        uneven[i + 32] = 50;
    }
    const auto hybrid = check(uneven, true, true);
    require(hybrid.compact == 2 && hybrid.reused == 9 && hybrid.padding == 0, "hybrid fallback");
    require(check({2048, 2048}, true, true).reused == 1, "last allowed overwrite");
    require(check({2049, 2048, 25}, true, true).reused == 0, "preserve long runs");
    std::mt19937 rng(167);
    for (int trial = 0; trial < 512; ++trial) {
        std::vector<int> runs(1 + rng() % 64);
        for (int& n : runs) n = rng() % (trial % 2 ? 2050 : 600);
        if (trial % 4 == 0) runs.back() = 16384;
        check(runs, true, true);
    }
}
