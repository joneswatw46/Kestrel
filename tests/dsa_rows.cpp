#include "dsa_rows.hpp"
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
