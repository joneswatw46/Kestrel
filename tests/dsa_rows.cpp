#include "dsa_rows.hpp"
#include "kv_attention.cuh"
#include <array>
#include <iostream>
#include <vector>
#include <cstdint>
#include <stdexcept>
using namespace kestrel;
template<class F> bool rejects(F f) {
    try { f(); return false; } catch (const std::exception&) { return true; }
}
int main() {
    bool ok = true;
    constexpr std::size_t n = kMaxTokens;
    // Even a short sequence can reach the last bitmap word. Odd pools
    // need a final half-word, where physical aliases must still fail.
    using device::kv_detail::mapped_row_words;
    static_assert(mapped_row_words(512) == 256 && mapped_row_words(2048) == 1024);
    for (unsigned pages = 1; pages <= pageCount(n); ++pages) {
        const auto last = pages * kPageTokens - 1;
        ok &= mapped_row_words(pages) == last / 32 + 1;
        ok &= mapped_row_words(pages) <= (n + 31) / 32;
    }
    const std::vector<std::uint32_t> high{128, 128};
    auto last_row = dsa_rows(0, 16, std::array{15u}, high, 129);
    ok &= last_row.size() == 1 && last_row.front().page == 128 && mapped_row_words(129) == 65;
    ok &= rejects([&] { (void)dsa_rows(0, 32, std::array{15u, 31u}, high, 129); });
    std::vector<std::uint32_t> table(pageCount(n));
    for (std::size_t i = 0; i < table.size(); ++i)
        table[i] = static_cast<std::uint32_t>(table.size() - 1 - i);
    std::vector<std::uint32_t> selected{35, 0, static_cast<std::uint32_t>(n - 1), 16};
    auto rows = dsa_rows(3, n, selected, table, table.size());
    ok &= rows.size() == selected.size();
    ok &= rows[0].page == table[35 / 16];
    ok &= rows[1].page == table[0];
    ok &= rows[2].page == table[(n - 1) / 16];
    ok &= rows[3].page == table[16 / 16];
    auto empty = dsa_rows(0, n, {}, table, table.size());
    ok &= empty.empty();
    auto short_table = table;
    short_table.pop_back();
    ok &= rejects([&] { (void)dsa_rows(0, n, selected, short_table, table.size()); });
    ok &= rejects([&] { (void)dsa_rows(kLayers, n, {}, table, table.size()); });
    ok &= rejects([&] { (void)dsa_rows(0, kMaxTokens + 1, {}, table, table.size()); });
    std::vector<std::uint32_t> bad{static_cast<std::uint32_t>(n)};
    ok &= rejects([&] { (void)dsa_rows(0, n, bad, table, table.size()); });
    std::vector<std::uint32_t> dup{1, 1};
    ok &= rejects([&] { (void)dsa_rows(0, n, dup, table, table.size()); });
    std::vector<std::uint32_t> many(2049);
    for (std::size_t i = 0; i < many.size(); ++i) many[i] = static_cast<std::uint32_t>(i);
    ok &= rejects([&] { (void)dsa_rows(0, n, many, table, table.size()); });
    std::vector<std::uint32_t> bad_table(pageCount(n), static_cast<std::uint32_t>(table.size()));
    ok &= rejects([&] { (void)dsa_rows(0, n, selected, bad_table, table.size()); });
    auto alias_table = table;
    alias_table[1] = alias_table[0];
    ok &= rejects([&] { (void)dsa_rows(0, n, selected, alias_table, table.size()); });
    if (!ok) std::cout << "FAIL\n";
    else std::cout << "PASS\n";
    return ok ? 0 : 1;
}
