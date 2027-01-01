// Differential check against the compact cursor loop in the pre-PR GEMM path.
#include "models/mistral5/pack.hpp"

#include <climits>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace nano = basalt::models::mistral5;
constexpr int batch = nano::kExl3PromptDq, tile = nano::kExl3PromptGemmTile;
constexpr int capacity = batch * tile;

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static void compare(const std::vector<int>& lengths) {
    std::vector<int32_t> bounds{0};
    for (int n : lengths) bounds.push_back(bounds.back() + n);
    const int pairs = bounds.back();
    std::vector<int> small, gemm;
    nano::prompt_exl3_split(bounds.data(), (int) lengths.size(), small, gemm);
    for (int i = 0; i < (int) gemm.size(); i += batch) {
        const int count = std::min(batch, (int) gemm.size() - i);
        int cursor[batch];
        for (int j = 0; j < count; ++j) cursor[j] = bounds[gemm[i + j]];
        int skip = 0;
        bool more = true;
        while (more) {
            more = false;
            const auto p = nano::prompt_exl3_gemm_wave(bounds.data(), gemm.data() + i, count, skip, false);
            require(!p.pitch && nano::prompt_exl3_wave_fits(p, count, pairs, capacity), "invalid compact wave");
            int live = 0, packed = 0;
            for (int j = 0; j < count; ++j) {
                const int end = bounds[gemm[i + j] + 1];
                const int nr = std::min(tile, end - cursor[j]);
                require(p.wave.rows[j] == nr, "row count mismatch");
                if (!nr) continue;
                require(cursor[j] >= 0 && cursor[j] + nr <= pairs && packed + nr <= capacity, "cursor bounds");
                require(p.wave.start[j] == cursor[j] && p.offset[j] == packed, "cursor/offset mismatch");
                cursor[j] += nr;
                packed += nr;
                ++live;
                if (cursor[j] < end) more = true;
            }
            require(p.live == live && p.packed == packed, "compact GEMM dimensions");
            skip += tile;
        }
        require(!nano::prompt_exl3_gemm_wave(bounds.data(), gemm.data() + i, count, skip, false).live, "extra wave");
    }
}

int main() {
    require(nano::prompt_exl3_use_strided(nullptr, false) && nano::prompt_exl3_use_strided("", false), "default");
    require(!nano::prompt_exl3_use_strided(nullptr, true), "legacy grouped opt-in");
    require(nano::prompt_exl3_use_strided("strided", false), "explicit strided");
    for (const char* mode : {"gemm", "fused", "fused2", "unknown"})
        require(!nano::prompt_exl3_use_strided(mode, false), "mode leaked into strided");

    compare({0, 1, 24});
    compare({2048, 24, 2049, 25, 8192, 4096, 0, 16384, 4097, 2047, 3072, 1, 4098});
    std::mt19937 rng(164);
    for (int trial = 0; trial < 4096; ++trial) {
        std::vector<int> lengths(1 + rng() % 32);
        for (int& n : lengths) n = rng() % 16385;
        compare(lengths);
    }

    nano::Geometry g;
    g.n_expert = 3;
    g.n_used = 1;
    const char* why = nullptr;
    const int32_t bad[] = {0, INT_MAX, INT_MIN, 512};
    require(!nano::prompt_exl3_uniform_fits(g, 512, bad, why), "nonmonotone bounds");

    const int32_t bounds[] = {0, 34, 64};
    const int experts[] = {0, 1};
    for (bool strided : {false, true}) {
        auto p = nano::prompt_exl3_gemm_wave(bounds, experts, 2, 0, strided);
        require(nano::prompt_exl3_wave_fits(p, 2, 64, capacity), "valid range");
        require(!nano::prompt_exl3_wave_fits(p, 2, 63, capacity), "source overrun");
        require(!nano::prompt_exl3_wave_fits(p, 2, 64, p.packed - 1), "scratch overrun");
        for (int start : {-1, INT_MAX}) {
            p.wave.start[0] = start;
            require(!nano::prompt_exl3_wave_fits(p, 2, 64, capacity), "bad token start");
        }
    }
    std::puts("compact cursor matched 4098 plans, default dispatch and bounds checks passed");
}
