#include "basalt/kernels/exl3_core.hpp"
#include "basalt/kernels/exl3_tile.hpp"

#include <array>
#include <bitset>
#include <cstdio>
#include <random>
#include <limits>
#include <vector>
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
                    const int a = col * 136 + 17 * group + core::physical_row<Swizzle>(2 * (t & 3), r);
                    const int b = (t / 8) * 136 + 17 * (t % 8) + core::physical_row<Swizzle>(t / 8, op);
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

static void decode() {
    struct Layer {
        int gu_type = 166, d_type = 166;
        size_t blob_bytes = 2378752;
        std::vector<int> expert_gu_type{166, 166}, expert_up_type{166, 166}, expert_d_type{166, 166};
        std::vector<size_t> expert_off{0, 2378752}, expert_bytes{2378752, 2378752};
    };
    struct Desc { int up_k2 = 6, down_k2 = 6, down_off = 1179648, vec_off = 2359296; };
    const Layer good;
    const std::vector<Desc> table(2);
    require(core::decode_layout(good, table, 2), "native gateless layout");
    require(!core::decode_layout(good, table, 0) && !core::decode_layout(good, table, 1), "table size");
    for (auto field : {&Desc::up_k2, &Desc::down_k2, &Desc::down_off, &Desc::vec_off}) {
        auto bad = table;
        ++(bad.back().*field);
        require(!core::decode_layout(good, bad, 2), "late descriptor mismatch");
    }
    for (auto field : {&Layer::expert_gu_type, &Layer::expert_up_type, &Layer::expert_d_type}) {
        auto bad = good;
        (bad.*field).back() = 164;
        require(!core::decode_layout(bad, table, 2), "mixed layer");
        (bad.*field).clear();
        require(!core::decode_layout(bad, table, 2), "missing metadata");
    }
    for (auto field : {&Layer::expert_off, &Layer::expert_bytes}) {
        auto bad = good;
        ++(bad.*field).back();
        require(!core::decode_layout(bad, table, 2), "stride or blob mismatch");
        (bad.*field).clear();
        require(!core::decode_layout(bad, table, 2), "missing offsets or sizes");
    }
    for (const char* s : std::array<const char*, 5>{nullptr, "short", "pipeline", "both", "unknown"})
        for (int sms : {0, 64, 65, 96})
            for (bool uniform : {true, false})
                for (float cap : {0.f, 16.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
                    const bool expected = s && (!std::strcmp(s, "short") || !std::strcmp(s, "both")) &&
                                          uniform && sms > 64 && cap == 16;
                    require(core::decode(core::parse(s), 120, sms, uniform, 768, 4096, cap) == expected, "decode gate");
                }
    const auto mode = core::parse("both");
    require(!core::decode(mode, 121, 96, true, 768, 4096, 16) &&
            !core::decode(mode, 120, 96, true, 768, 2048, 16), "decode fallback");
}

static void pages() {
    namespace tile = basalt::kernels::exl3_tile;
    auto run = [](std::array<int, 5> counts, std::vector<unsigned> expected) {
        tile::Schedule schedule;
        int start = 65531;
        std::vector<tile::Segment> ref;
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < counts[i]; ++j) {
                const int n = 64 * i + (j % 2 ? 64 : 25);
                const auto id = static_cast<uint16_t>(ref.size());
                schedule.add(id, start, n);
                ref.push_back({start, id, static_cast<uint16_t>(n)});
                start += n;
            }
        }
        std::vector<bool> seen(ref.size());
        size_t pages = 0, total = 0;
        const bool packed = tile::down_pages(schedule, [&](const tile::Bucket& b, unsigned mask) {
            require(b.size > 0 && b.size <= 480 && mask == expected.at(pages++), "page classification");
            unsigned bits = 0;
            int prior = 5;
            for (int i = 0; i < b.size; ++i) {
                const auto s = b.segments[i];
                const auto& original = ref.at(s.expert);
                require(!seen[s.expert] && original.start == s.start && original.count == s.count, "segment lost");
                seen[s.expert] = true;
                ++total;
                const int bucket = (s.count - 1) / 64;
                require(bucket <= prior, "page order");
                prior = bucket;
                bits |= 1u << bucket;
            }
            require(bits == mask, "capacity bits");
        });
        require(packed == !expected.empty() && pages == expected.size() && total == (packed ? ref.size() : 0),
                "fallback or page coverage");
    };
    run({}, {});
    run({481}, {});
    run({480, 0, 1}, {});
    run({22, 1, 1, 1, 1}, {31});
    run({479, 1}, {3});
    run({479, 2}, {3, 1});
    run({481, 479, 2, 0, 1}, {22, 1, 3});
    run({479, 479, 479, 479, 479}, {24, 12, 6, 3, 1});
    tile::Schedule check;
    check.add(0, 65530, 321);
    require(!tile::down_pages(check, [](const auto&, unsigned) {}) &&
            check.buckets[2][0].segments[1].start == 65722, "321 verification stays homogeneous");
}

int main() {
    pages();
    decode();
    modes();
    windows();
    transpose<false>();
    transpose<true>();
    std::puts("EXL3 core: modes, 768 one-hot + wrap + 4096 random tiles, both FWHT halves and warp banks OK");
}
