#include "kv_page.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

int main() {
    using namespace kestrel;
    bool ok = true;
    auto check = [&](bool c, const char* m) {
        if (!c) { std::cerr << m << '\n'; ok = false; }
    };
    auto oor = [&](auto f) {
        try { f(); return false; }
        catch (const std::out_of_range&) { return true; }
        catch (...) { return false; }
    };

    const std::size_t lens[]{0, 1, 15, 16, 17, 2047, 2048, 2049, kMaxTokens};
    const std::size_t pages[]{0, 1, 1, 1, 2, 128, 128, 129, 16384};
    for (std::size_t i = 0; i < 9; ++i) {
        check(pageCount(lens[i]) == pages[i], "page count");
        check(totalPageBytes(lens[i]) == pages[i] * kPageBytes, "total bytes");
    }
    check(pageTableBytes(0) == 0, "table empty");
    check(pageTableBytes(16) == 256, "table one page");
    check(pageTableBytes(1024) == 256, "table 64 pages");
    check(pageTableBytes(1040) == 512, "table 65 pages");

    auto p0 = locate(0, 0, kMaxTokens);
    check(p0.page == 0 && p0.offsets == kPartOffsets, "origin placement");
    auto p1 = locate(1, 1, kMaxTokens);
    check(p1.page == 0 && p1.offsets[0] == 4352 && p1.offsets[2] == 65536 + 17 * 128,
          "layer-token order");
    auto p2047 = locate(0, 2047, 2048);
    check(p2047.page == 127 && p2047.offsets[0] == 15 * 256, "2047 boundary");
    auto p2048 = locate(0, 2048, 2049);
    check(p2048.page == 128 && p2048.offsets[0] == 0, "2048 boundary");
    auto last = locate(7, kMaxTokens - 1, kMaxTokens);
    check(last.page == 16383 && last.offsets[0] == 127 * 256 &&
          last.offsets[2] == 65536 + 127 * 128 &&
          last.offsets[5] == 82944 + 127 * 4, "last token");

    const auto smax = std::numeric_limits<std::size_t>::max();
    check(oor([&] { locate(8, 0, kMaxTokens); }), "layer overflow");
    check(oor([&] { locate(smax, 0, kMaxTokens); }), "layer SIZE_MAX");
    check(oor([&] { locate(0, kMaxTokens, kMaxTokens); }), "token overflow");
    check(oor([&] { locate(0, smax, kMaxTokens); }), "token SIZE_MAX");
    check(oor([&] { locate(0, 0, smax); }), "locate len SIZE_MAX");
    check(oor([&] { locate(0, 0, 0); }), "empty length");
    check(oor([&] { pageCount(smax); }), "pageCount SIZE_MAX");
    check(oor([&] { totalPageBytes(smax); }), "total SIZE_MAX");
    check(oor([&] { pageTableBytes(smax); }), "table SIZE_MAX");

    std::vector<unsigned char> hits(kPageBytes, 0);
    const std::size_t base = kMaxTokens - kPageTokens;
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        for (std::size_t t = 0; t < kPageTokens; ++t) {
            auto p = locate(layer, base + t, kMaxTokens);
            check(p.page == 16383, "last-page index");
            for (std::size_t i = 0; i < p.offsets.size(); ++i) {
                for (std::size_t b = p.offsets[i]; b < p.offsets[i] + kVecBytes[i]; ++b) {
                    if (b >= kPageBytes) ok = false;
                    else ++hits[b];
                }
            }
        }
    }
    bool covered = true;
    for (auto h : hits) covered = covered && h == 1;
    check(covered, "disjoint complete page coverage");
    return ok ? 0 : 1;
}
