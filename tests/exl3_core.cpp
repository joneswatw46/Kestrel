#include "basalt/kernels/exl3_core.hpp"

#include <array>
#include <bitset>
#include <cstdio>
#include <random>
#include <stdexcept>

namespace core = basalt::kernels::exl3_core;

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

using Tile = std::array<uint32_t, 24>;
static void check(const Tile& tile) {
    for (int lane = 0; lane < 32; ++lane) {
        core::TwoWordWindow win(lane);
        static_assert(core::TwoWordWindow::NW == 2);
        require(win.shift >= 0 && win.shift <= 24 && win.shift % 8 == 0, "shift");
        const uint32_t words[] = {tile.at(win.idx(0)), tile.at(win.idx(1))};
        uint32_t got[8];
        win.states(words, got);
        for (int i = 0; i < 8; ++i) {
            // Serial MSB-first circular stream, independent of word windows.
            uint32_t ref = 0;
            for (int j = 0; j < 16; ++j) {
                const int pos = (3 * (8 * lane + i + 1) - 16 + j + 768) % 768;
                ref = 2 * ref + ((tile[pos / 32] >> (31 - pos % 32)) & 1u);
            }
            require(got[i] == ref, "state");
        }
    }
}

static void windows() {
    for (int i = 0; i < 768; ++i) {
        Tile tile{};
        tile[i / 32] = 1u << (i % 32);
        check(tile);
    }
    Tile tile{};
    tile.front() = 0xf3fe1201;
    tile.back() = 0x788da579;
    check(tile);
    std::mt19937 rng(173);
    for (int n = 0; n < 4096; ++n) {
        for (auto& w : tile) w = rng();
        check(tile);
    }
}

template<bool Swizzle>
static void transpose() {
    for (int half = 0; half < 2; ++half) {
        std::array<int, 64 * 136> writes{}, reads{};
        for (int warp = 0; warp < 16; ++warp) {
            for (int op = 0; op < 16; ++op) {
                std::bitset<32> wb, rb;
                for (int lane = 0; lane < 32; ++lane) {
                    const int t = 32 * warp + lane;
                    const int k = op / 4, j = op / 2 % 2, i = op % 2;
                    const int col = 16 * k + 8 * j + 2 * (t & 3) + i;
                    const int group = t / 64, r = t / 4 % 16;
                    const int wc = core::physical_col<Swizzle>(col);
                    const int rc = core::physical_col<Swizzle>(t / 8);
                    const int a = wc * 136 + 17 * group + r;
                    const int b = rc * 136 + 17 * (t % 8) + op;
                    require(!writes.at(a) && !reads.at(b), "transpose alias");
                    // Independent logical [K][N] identities, including the source half.
                    writes[a] = 1 + ((4 * half + k) * 16 + j * 8 + lane % 4 * 2 + i) * 128 + group * 16 + r;
                    reads[b] = 1 + (half * 64 + t / 8) * 128 + (t % 8) * 16 + op;
                    wb.set(a % 32);
                    rb.set(b % 32);
                }
                require(wb.count() == (Swizzle ? 32 : 16) && rb.all(), "warp bank coverage");
            }
        }
        require(writes == reads, "transpose correspondence");
        int used = 0;
        for (int i = 0; i < int(writes.size()); ++i) {
            if (writes[i]) ++used;
            require(bool(writes[i]) == (i % 17 != 16), "row padding");
        }
        require(used == 8192, "half-tile coverage");
    }
}

static void modes() {
    auto expect = [](core::Mode m, bool s, bool p) {
        require(m.two_words == s && m.swizzle == p, "selection");
    };
    expect(core::parse(nullptr), false, false);
    for (auto s : {"", "default", "Short", "both ", "gemm", "1", "short,pipeline"}) expect(core::parse(s), false, false);
    expect(core::parse("short"), true, false);
    expect(core::parse("pipeline"), false, true);
    const auto both = core::parse("both");
    expect(core::select(both, 120, true, 6, 6, 768, 4096, 16), true, true);
    for (int sm : {0, 89, 120, 121})
        for (bool uniform : {true, false})
            for (int up : {0, 6, 7})
                for (int dn : {6, 8})
                    for (int d : {768, 1024})
                        for (int f : {4096, 2048})
                            for (float cap : {-1.f, 0.f, 7.5f}) {
                                const bool ok = sm == 120 && uniform && up == 6 && dn == 6 &&
                                                d == 768 && f == 4096 && cap > 0;
                                expect(core::select(both, sm, uniform, up, dn, d, f, cap), ok, ok);
                            }
}

int main() {
    modes();
    windows();
    transpose<false>();
    transpose<true>();
    std::puts("EXL3 core: modes, 768 one-hot + wrap + 4096 random tiles, both FWHT halves and warp banks OK");
}
