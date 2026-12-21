#include "full_index.hpp"
#include <iostream>

using namespace bench;
using namespace bench::full_index;

namespace {
template<class F>
void reject(const char* test, F run) {
    try {
        run();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error(string("accepted ") + test);
}
} // namespace

int main() try {
    // The two shards use different header lengths. A scale may precede
    // its own weight or be stored in another shard.
    const string rows =
        "embedding a 80 8 0\n"
        "layers.0.experts.0.w1.weight a 88 1572864 0\n"
        "layers.0.experts.0.w2.weight_scale a 1572952 98304 128\n"
        "layers.0.experts.0.w1.weight_scale b 112 98304 24\n"
        "layers.0.experts.0.w2.weight b 98416 1572864 0\n";
    const Range shards[] = {{"a", 80, 1671176}, {"b", 112, 1671168}};
    auto valid = parse(rows, 5);
    layout(valid, shards, 3342344, 2);
    const size_t offsets[] = {0, 8, 1572872, 1671176, 1769480};
    for (size_t i = 0; i < valid.size(); ++i)
        if (valid[i].dest != offsets[i]) throw std::runtime_error("wrong destination");
    if (valid[3].source.start != 112 || valid[3].groups != 24 || valid[2].groups != 128)
        throw std::runtime_error("wrong scale layout");

    reject("trailing partial row", [&] { parse(rows + "tail b 1", 5); });
    reject("extra row", [&] { parse(rows + "tail b 1 1 0\n", 5); });
    reject("missing row", [&] { parse(rows, 6); });
    reject("short row", [] { parse("a file 0 1\n", 1); });
    reject("missing newline", [] { parse("a file 0 1 0", 1); });
    reject("overflow", [] { parse("a file 18446744073709551616 1 0\n", 1); });
    reject("signed integer", [] { parse("a file 10 -1 0\n", 1); });
    reject("merged records", [] { parse("a\nb file 0 1 0\n", 1); });
    auto bad = [&](const char* test, auto mutate) {
        reject(test, [&] {
            auto entries = valid;
            mutate(entries);
            layout(entries, shards, 3342344, 2);
        });
    };
    bad("duplicate", [](auto& e) { e[0].name = e[1].name; });
    bad("orphan", [](auto& e) { e[1].name = "layers.0.experts.1.w1.weight"; });
    bad("wrong groups", [](auto& e) { e[2].groups = 24; });
    bad("missing groups", [](auto& e) { e[3].groups = 0; });
    bad("misclassified scale", [](auto& e) { e[0].groups = 128; });
    bad("header overlap", [](auto& e) { --e[0].source.start; });
    bad("hole", [](auto& e) { ++e[1].source.start; });
    bad("overlap", [](auto& e) { --e[2].source.start; });
    bad("wrong shard", [](auto& e) { e[3].source.shard = "a"; });
    bad("empty", [](auto& e) { e[0].source.bytes = 0; });
    bad("oversize", [](auto& e) { e.back().source.bytes = UINT64_MAX; });
    bad("missing tail", [](auto& e) { e.pop_back(); });
    bad("unconsumed tail", [](auto& e) { e.push_back(e.front()); });
    reject("wrong total", [&] { layout(valid, shards, 3342343, 2); });
    reject("wrong scale count", [&] { layout(valid, shards, 3342344, 1); });
    std::cout << "TP1 full index passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
