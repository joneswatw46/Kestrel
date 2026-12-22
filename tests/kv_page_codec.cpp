#include "../src/kv_page_codec.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

using namespace kestrel;

static bool check_dsa_rewrite() {
    KvRow row{};
    std::vector<std::uint8_t> page(kPageBytes, 0xa5);
    const auto layer = 1;
    const auto token = 16;
    const std::size_t len = 17;
    const auto loc = locate(layer, token, len);
    const std::size_t dsaOff = static_cast<std::size_t>(loc.offsets[2]);
    const std::size_t scaleOff = static_cast<std::size_t>(loc.offsets[5]);
    const float scales[3] = {0.75f, 0.25f, 1.f};

    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 128; ++j) row.dsa[j] = 0.f;
        row.dsa[63] = -0.f;
        if (i == 0) row.dsa[127] = -336.f;
        else if (i == 1) row.dsa[0] = 112.f;

        const auto expectedDsa = row.dsa;
        store_row(page, loc.page, layer, token, len, row);

        float scale;
        std::memcpy(&scale, page.data() + scaleOff, sizeof(scale));
        if (scale != scales[i]) return false;

        const std::uint8_t* raw = page.data() + dsaOff;
        for (std::size_t j = 0; j < 128; ++j) {
            std::uint8_t expectedByte = 0;
            if (j == 63) expectedByte = 0x80;
            if (i == 0 && j == 127) expectedByte = 0xfe;
            else if (i == 1 && j == 0) expectedByte = 0x7e;
            if (raw[j] != expectedByte) return false;
        }

        const KvRow decoded = load_row(page, loc.page, layer, token, len);
        for (std::size_t j = 0; j < 128; ++j) {
            std::uint32_t actualBits;
            std::uint32_t expectedBits;
            std::memcpy(&actualBits, &decoded.dsa[j], sizeof(actualBits));
            std::memcpy(&expectedBits, &expectedDsa[j], sizeof(expectedBits));
            if (actualBits != expectedBits) return false;
        }
    }
    return true;
}

int main() {
    if (!check_dsa_rewrite()) { std::cerr << "DSA rewrite failed\n"; return 1; }
    const std::size_t len = kPageBytes;
    std::vector<std::uint8_t> page(kPageBytes, 0);
    const std::size_t p0 = locate(0, 0, len).page;
    std::size_t last = 0;
    for (std::size_t t = 0; t < len && locate(0, t, len).page == p0; ++t) last = t;

    KvRow small{}, large{}, bad{};
    for (float& x : small.k) x = 8.f;
    for (float& x : small.v) x = 8.f;
    for (float& x : small.dsa) x = 8.f;
    for (float& x : large.k) x = 448.f;
    for (float& x : large.v) x = 224.f;
    for (float& x : large.dsa) x = 112.f;

    auto near_all = [](const auto& xs, float expected) {
        for (float x : xs)
            if (std::abs(x - expected) > expected * .12f + .1f) return false;
        return true;
    };
    auto throws_invalid = [](auto&& fn) {
        try { fn(); return false; }
        catch (const std::invalid_argument&) { return true; }
        catch (...) { return false; }
    };

    bool ok = true;
    store_row(page, p0, 0, last, len, large);
    if (last != 0) {
        store_row(page, p0, 0, 0, len, small);
        const KvRow r0 = load_row(page, p0, 0, 0, len);
        ok &= near_all(r0.k, 8.f) && near_all(r0.v, 8.f) && near_all(r0.dsa, 8.f);
    }
    const KvRow rl = load_row(page, p0, 0, last, len);
    ok &= near_all(rl.k, 448.f) && near_all(rl.v, 224.f) && near_all(rl.dsa, 112.f);

    ok &= throws_invalid([&] { store_row(page, p0 + 1, 0, last, len, large); });
    ok &= throws_invalid([&] { load_row(page, p0 + 1, 0, last, len); });
    ok &= throws_invalid([&] {
        store_row(std::span<std::uint8_t>(page.data(), kPageBytes - 1), p0, 0, last, len, large);
    });
    ok &= throws_invalid([&] {
        load_row(std::span<const std::uint8_t>(page.data(), kPageBytes - 1), p0, 0, last, len);
    });

    auto snapshot = page;
    for (float& x : bad.k) x = 8.f;
    for (float& x : bad.v) x = 8.f;
    bad.dsa[0] = std::numeric_limits<float>::quiet_NaN();
    ok &= throws_invalid([&] { store_row(page, p0, 0, last, len, bad); });
    ok &= page == snapshot;

    if (!ok) { std::cerr << "FAIL\n"; return 1; }
    return 0;
}
