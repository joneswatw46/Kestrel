#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <unordered_map>
#include <vector>
#include "dsa_select.hpp"
#include "dsa_rows.hpp"
#include "kv_page_codec.hpp"

namespace {
kestrel::KvRow marker(std::size_t token) {
    kestrel::KvRow row;
    const float peak = 448.f * float(token + 1);
    row.k.front() = peak;
    row.v.back() = -peak / 2;
    row.dsa[token % row.dsa.size()] = peak / 4;
    return row;
}
}

int main() {
    using namespace std;
    bool ok = true;
    auto fail = [&](const char* msg) { cout << "FAIL: " << msg << '\n'; ok = false; };

    for (size_t len : {size_t{8192}, size_t{32768}, size_t{131072}, size_t{262144}}) {
        vector<float> scores(len, 0.f);
        const uint32_t mid = static_cast<uint32_t>(len / 2);
        scores[0] = 3.f; scores[mid] = 2.f; scores[len - 1] = 1.f;

        vector<uint32_t> want;
        want.reserve(2048);
        want.push_back(0); want.push_back(mid); want.push_back(static_cast<uint32_t>(len - 1));
        for (uint32_t p = 1; want.size() < 2048; ++p)
            if (p != mid && p != len - 1) want.push_back(p);

        auto selected = kestrel::select_dsa_positions(scores, scores.size() - 1, 2048);
        bool order_ok = selected.size() == want.size();
        for (size_t i = 0; order_ok && i < want.size(); ++i) order_ok = selected[i] == want[i];
        if (!order_ok) fail("2048 selection order");

        const size_t pages = len / 16;
        vector<uint32_t> table(pages);
        iota(table.begin(), table.end(), uint32_t{0});
        mt19937 rng(static_cast<uint32_t>(len) ^ 0x9e3779b9u);
        shuffle(table.begin(), table.end(), rng);

        auto placements = kestrel::dsa_rows(7, len, selected, table, pages);
        bool map_ok = placements.size() == selected.size();
        for (size_t i = 0; map_ok && i < selected.size(); ++i) {
            const uint32_t pos = selected[i];
            const uint32_t expected_page = table[pos / 16];
            const uint32_t expected_k = (7u * 16u + pos % 16u) * 256u;
            map_ok = placements[i].page == expected_page && placements[i].offsets[0] == expected_k;
        }
        if (!map_ok) fail("placement page/K offset mapping");

        // Back only the first, middle and final markers with real FP8 pages.
        // Write by logical position and read by ranked physical placement.
        unordered_map<size_t, vector<uint8_t>> sparse;
        for (size_t token : {size_t{0}, len / 2, len - 1}) {
            const size_t logical = token / kestrel::kPageTokens;
            auto& page = sparse[table[logical]];
            page.resize(kestrel::kPageBytes);
            kestrel::store_row(page, logical, 7, token, len, marker(token));
        }
        for (size_t rank = 0; order_ok && map_ok && rank < 3; ++rank) {
            const auto token = selected[rank];
            const auto logical = kestrel::locate(7, token, len);
            const auto& physical = placements[rank];
            if (physical.offsets != logical.offsets) fail("FP8 plane offsets");
            const auto row = kestrel::load_row(sparse.at(physical.page), logical.page, 7, token, len);
            const auto expected = marker(want[rank]);
            if (row.k != expected.k || row.v != expected.v || row.dsa != expected.dsa)
                fail("first/middle/last FP8 retrieval");
        }

        vector<uint32_t> bad_table = table;
        bad_table[0] = static_cast<uint32_t>(pages);
        const uint32_t token = 0;
        bool rejected = false;
        try {
            (void)kestrel::dsa_rows(
                7, len, span<const uint32_t>(&token, 1), bad_table, pages);
        } catch (const std::invalid_argument&) {
            rejected = true;
        } catch (...) {
        }
        if (!rejected) fail("out-of-range physical page");
    }

    cout << (ok ? "PASS\n" : "FAILED\n");
    return ok ? 0 : 1;
}
