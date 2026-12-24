#include "dsa_audit.hpp"
#include "indexer_key.hpp"

#include <iostream>
#include <numeric>
#include <vector>

namespace {
using bench::sample_dsa;
static_assert(!sample_dsa(0, 0) && !sample_dsa(1, 1) && !sample_dsa(4096, 4096));
static_assert(sample_dsa(0, 1) && sample_dsa(1, 2) && sample_dsa(2, 4));
static_assert(!sample_dsa(2, 6) && sample_dsa(3, 6) && sample_dsa(4, 6));
static_assert(!sample_dsa(SIZE_MAX, SIZE_MAX) && sample_dsa(SIZE_MAX - 1, SIZE_MAX));

void schedule(std::size_t rows, const std::vector<std::size_t>& expected) {
    std::vector<std::size_t> actual;
    for (std::size_t t = 0; t < rows; ++t)
        if (sample_dsa(t, rows)) actual.push_back(t);
    if (actual != expected) throw std::runtime_error("wrong sampled DSA positions");
}

// All keys have a unit scale and the same score. The last position
// beyond top-k is evicted, but a sampled query must still check it.
std::size_t replay(std::size_t rows, bool full, std::size_t corrupt = SIZE_MAX) {
    bench::IndexReadback audit(full);
    std::array<float, 128> key{};
    key[0] = 448.f;
    bench::IndexQuery query{};
    query[0] = query[512] = 1.f;
    const bench::IndexHeads heads{1., 0., 0., 0.};
    const auto score = float(448. / std::sqrt(512.));
    std::vector<float> scores(rows, score);
    std::vector<std::uint32_t> ids(kestrel::kDsaTopK);
    std::iota(ids.begin(), ids.end(), 0u);
    for (std::size_t t = 0; t < rows; ++t) {
        audit.append(0, t, key);
        if (t == corrupt) scores[t] = 0;
        if (full || sample_dsa(t, rows)) {
            const auto winners = std::span(ids).first(std::min(t + 1, ids.size()));
            audit.check_rank(0, query, std::span(scores).first(t + 1), winners, &heads, winners);
        }
        scores[t] = score;
    }
    return audit.verified_scores;
}

void expect_mismatch(std::size_t rows, bool full, std::size_t token) {
    try {
        replay(rows, full, token);
    } catch (const bench::IndexScoreMismatch& error) {
        if (error.layer == 0 && error.position == token && error.actual == 0) return;
        throw;
    }
    throw std::runtime_error("missed DSA score mismatch");
}
} // namespace

int main() {
    schedule(8191, {0, 1, 15, 16, 17, 44, 907, 908, 1023, 1024, 2047, 2048, 2049,
                    4095, 4096, 8189, 8190});
    schedule(32767, {0, 1, 15, 16, 17, 44, 907, 908, 1023, 1024, 2047, 2048, 2049,
                     4096, 8192, 12288, 16383, 16384, 20480, 24576, 28672, 32765, 32766});
    if (replay(8191, false) != 34686 || replay(32767, false) != 206724 ||
        replay(32, true) != 528 || replay(32, false) != 117)
        throw std::runtime_error("wrong causal DSA score count");
    expect_mismatch(8191, false, 2048);
    expect_mismatch(32, false, 15);
    expect_mismatch(32, true, 15);
    // A transient error in one unsampled query leaves no bad key to
    // notice later. Only full verification detects it.
    expect_mismatch(32, true, 14);
    if (replay(32, false, 14) != 117)
        throw std::runtime_error("unexpected sampled DSA coverage");
    std::cout << "PASS\n";
}
