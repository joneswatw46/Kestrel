#include "../src/kv_prefill.hpp"
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace kestrel;

int main() {
    int fails = 0;
    auto check = [&](bool ok) { if (!ok) ++fails; };

    std::vector<PrefillChunk> chunks;
    auto collect = [&](PrefillChunk c) {
        chunks.push_back(c);
        return true;
    };

    chunks.clear();
    check(visit_prefill(2040, 30, 0, 100, collect));
    check(chunks.size() == 3);
    check(chunks.size() == 3 && chunks[0].position == 2040 && chunks[0].count == 8);
    check(chunks.size() == 3 && chunks[1].position == 2048 && chunks[1].count == 16);
    check(chunks.size() == 3 && chunks[2].position == 2064 && chunks[2].count == 6);

    chunks.clear();
    check(visit_prefill(3, 20, 0, 7, collect));
    check(chunks.size() == 3);
    check(chunks.size() == 3 && chunks[0].position == 3 && chunks[0].count == 7);
    check(chunks.size() == 3 && chunks[1].position == 10 && chunks[1].count == 6);
    check(chunks.size() == 3 && chunks[2].position == 16 && chunks[2].count == 7);

    int emits = 0;
    auto cancel = [&](PrefillChunk) { return ++emits < 2; };
    check(!visit_prefill(16, 40, 0, 10, cancel));
    check(emits == 2);

    chunks.clear();
    check(visit_prefill(kMaxTokens, 0, 0, 1, collect));
    check(chunks.empty());

    chunks.clear();
    check(visit_prefill(kMaxTokens - 144, 100, 44, 1000, collect));
    std::size_t total = 0;
    for (const auto& c : chunks) total += c.count;
    check(total == 100);

    int counted = 0;
    auto counting = [&](PrefillChunk) { ++counted; return true; };

    bool threw = false;
    counted = 0;
    try {
        visit_prefill(kMaxTokens - 144, 100, 45, 8, counting);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    check(threw && counted == 0);

    threw = false;
    counted = 0;
    try {
        visit_prefill(kMaxTokens,
                      std::numeric_limits<std::size_t>::max(),
                      std::numeric_limits<std::size_t>::max(),
                      8, counting);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    check(threw && counted == 0);

    threw = false;
    counted = 0;
    try {
        visit_prefill(0, 1, 0, 0, counting);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw && counted == 0);

    return fails == 0 ? 0 : 1;
}
