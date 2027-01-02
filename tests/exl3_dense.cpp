#include "exl3_dense_case.hpp"
#include "../third_party/basalt/src/models/mistral5/residency.hpp"

#include <array>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>

namespace core = basalt::kernels::exl3_core;
using basalt::kernels::Exl3DenseSlice;

static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

template<int K2>
static void windows() {
    using Window = core::DenseWindow<K2>;
    constexpr int bits = 128 * K2;
    static_assert(Window::NW == (K2 == 8 ? 2 : 3));
    std::array<uint32_t, bits / 32> tile{};
    auto check = [&] {
        for (int lane = 0; lane < 32; ++lane) {
            Window win(lane, K2);
            uint32_t words[Window::NW], st[8];
            require(win.shift >= 0 && win.shift <= (K2 == 8 ? 0 : 24), "unsafe shift");
            for (int j = 0; j < Window::NW; ++j) words[j] = tile.at(win.idx[j]);
            win.states(words, st);
            for (int i = 0; i < 8; ++i) {
                // Read one bit at a time from the whole MSB-first tile.
                uint32_t ref = 0;
                const int end = (8 * lane + i + 1) * K2 / 2;
                for (int b = end - 16; b < end; ++b) {
                    const int pos = (bits + b) % bits;
                    ref = (ref << 1) | ((tile[pos / 32] >> (31 - pos % 32)) & 1u);
                }
                require(st[i] == ref, "circular state");
            }
        }
    };
    for (int bit = 0; bit < bits; ++bit) {
        tile[bit / 32] = 1u << (bit % 32);
        check();
        tile[bit / 32] = 0;
    }
    tile.front() = 0xf123abcd;
    tile.back() = 0x8ffef003;
    check();
    std::mt19937 rng(175);
    for (int i = 0; i < 4096; ++i) {
        for (auto& v : tile) v = rng();
        check();
    }
}

static void dispatch() {
    DenseNano g;
    for (auto mode : std::array<const char*, 6>{nullptr, "short", "both", "pipeline", "unknown", "short "})
        for (int sm : {0, 89, 120, 121})
            for (int sms : {0, 64, 65, 96})
                for (bool native : {true, false})
                    for (bool uniform : {true, false}) {
                        bool want = mode && (!std::strcmp(mode, "short") || !std::strcmp(mode, "both"));
                        want &= native && uniform && sm == 120 && sms > 64;
                        require(core::dense_enabled(core::parse(mode), sm, sms, native, uniform, g) == want, "mode");
                    }
    auto enabled = [&] { return core::dense_enabled(core::parse("both"), 120, 96, true, true, g); };
    for (auto p : {&g.n_embd, &g.n_ff, &g.n_vocab, &g.n_expert, &g.n_used, &g.n_head, &g.head_dim,
                   &g.n_latent, &g.n_ff_exp, &g.gdp.heads, &g.gdp.n}) {
        ++*p;
        require(!enabled(), "geometry");
        --*p;
    }
    g.exl3_dense = false;
    require(!enabled(), "dense missing");
    g.exl3_dense = true;
    g.clamp = std::numeric_limits<float>::infinity();
    require(!enabled(), "invalid clamp");

    const float image = 0;
    require(core::dense_window(true, true, nullptr, 1, 1) && core::dense_window(true, true, nullptr, 4, 4) &&
            !core::dense_window(true, false, nullptr, 1, 1) && !core::dense_window(true, true, &image, 1, 1) &&
            !core::dense_window(true, true, nullptr, 0, 1) && !core::dense_window(true, true, nullptr, 1, 5) &&
            !core::dense_window(false, true, nullptr, 1, 1), "generation scope");

    alignas(16) char data[16]{};
    auto slice = [&](int n, int type = 174) { return Exl3DenseSlice{data, data, data, type, n}; };
    for (int k : {8, 10, 14}) {
        for (auto [in, out] : {std::pair{3072, 4096}, {3072, 12288}, {3072, 262144},
                               {1536, 3072}, {4096, 3072}, {12288, 3072}}) {
            auto s = slice(out, 160 + k);
            for (int rows : {-1, 0, 1, 2, 3, 4, 5, 8, 9, 12, 16})
                require(core::dense_k2(true, in, 1, &s, out, rows) == (rows > 0 && rows <= 4 ? k : 0), "rows");
        }
    }
    const std::array gdp{slice(3072), slice(9216), slice(4608), slice(1536)};
    const std::array qkv{slice(4096), slice(256), slice(256)};
    auto valid = [&](const auto& s) { return core::dense_k2(true, 3072, int(s.size()), s.data(), 18449, 2); };
    require(valid(gdp) == 14 && valid(qkv) == 14, "multi-slice");
    for (int i = 0; i < 4; ++i) {
        auto s = gdp;
        for (int n : {-128, 0, 1, 128, 1025, 2147483520}) {
            s[i].n_out = n;
            require(!valid(s), "bad slice size");
        }
        s = gdp;
        s[i].type = 170;
        require(!valid(s), "mixed");
        for (auto p : {&Exl3DenseSlice::trellis, &Exl3DenseSlice::suh, &Exl3DenseSlice::svh}) {
            s = gdp;
            s[i].*p = nullptr;
            require(!valid(s), "null slice");
            s[i].*p = data + 1;
            require(!valid(s), "alignment");
        }
    }
    auto swapped = gdp;
    std::swap(swapped[2], swapped[3]);
    require(!valid(swapped), "wrong slice order");
    for (int count : {-1, 0, 2, 3, 5}) require(!core::dense_k2(true, 3072, count, gdp.data(), 18432, 1), "count");
    require(!core::dense_k2(true, 3072, 4, nullptr, 18432, 1) &&
            !core::dense_k2(false, 3072, 4, gdp.data(), 18432, 1) &&
            !core::dense_k2(true, 3072, 4, gdp.data(), 18431, 1), "invalid projection");
    for (int type : {0, 166, 172, 176, 179}) {
        auto s = slice(4096, type);
        require(!core::dense_k2(true, 3072, 1, &s, 4096, 1), "rate");
    }
    const auto down = slice(3072);
    for (int in : {-1, 0, 768, 3071, 3072, 6144, 9216})
        require(!core::dense_k2(true, in, 1, &down, 3072, 1), "unknown input");
}

int main() {
    windows<14>();
    windows<10>();
    windows<8>();
    dispatch();
    using namespace basalt::models::mistral5;
    for (int n = 1; n <= 4; ++n) {
        auto key = single_window_graph_key(256, true, 1, n, 1, false, true);
        require(single_window_graph_keys(key) == 256, "bucket");
        for (int rows = 1; rows <= 64; ++rows)
            require(key != single_window_graph_key(256, true, 1, rows, 1), "prompt alias");
    }
    std::puts("Dense windows K2=14/10/8, Nano dispatch and graph keys OK");
}
