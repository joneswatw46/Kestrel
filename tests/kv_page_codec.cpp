#include "../src/kv_page_codec.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

using namespace kestrel;

int main() {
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
