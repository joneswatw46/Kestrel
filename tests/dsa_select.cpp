#include "dsa_select.hpp"

#include <array>
#include <limits>

namespace {

using kestrel::select_dsa_positions;

void check(bool ok) {
    if (!ok) throw std::runtime_error("DSA selection mismatch");
}

template<class Error, class F>
void rejects(F run) {
    try {
        run();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("accepted invalid DSA input");
}

void boundaries() {
    using limits = std::numeric_limits<float>;
    std::array<float, 6> scores{-2, -0.f, 0.f, 4, 5, limits::quiet_NaN()};
    // Future values, even a larger score or NaN, remain masked.
    check(select_dsa_positions(scores, 0) == std::vector<std::uint32_t>{0});
    check(select_dsa_positions(scores, 3) == std::vector<std::uint32_t>{3, 1, 2, 0});
    check(select_dsa_positions(scores, 3, 2) == std::vector<std::uint32_t>{3, 1});
    check(select_dsa_positions(scores, 4, 1) == std::vector<std::uint32_t>{4});
    rejects<std::out_of_range>([] { select_dsa_positions({}, 0); });
    rejects<std::out_of_range>([&] { select_dsa_positions(scores, scores.size()); });
    rejects<std::out_of_range>([&] {
        select_dsa_positions(scores, std::numeric_limits<std::size_t>::max());
    });
    rejects<std::invalid_argument>([&] { select_dsa_positions(scores, 3, 0); });
    rejects<std::invalid_argument>([&] { select_dsa_positions(scores, 3, 2049); });
    for (float bad : {limits::quiet_NaN(), limits::infinity(), -limits::infinity()}) {
        scores.back() = bad;
        rejects<std::invalid_argument>([&] { select_dsa_positions(scores, 5, 1); });
    }
    std::vector<float> long_scores(262145);
    rejects<std::out_of_range>([&] { select_dsa_positions(long_scores, 0); });
    long_scores.resize(262144);
    const auto ties = select_dsa_positions(long_scores, 262143);
    check(ties.size() == 2048);
    for (std::size_t i = 0; i < ties.size(); ++i) check(ties[i] == i);
    long_scores.back() = -limits::infinity();
    rejects<std::invalid_argument>([&] { select_dsa_positions(long_scores, 262143); });
}

void compare_history(std::uint32_t length) {
    std::vector<float> scores(length);
    for (std::uint32_t i = 0; i < length; ++i)
        scores[i] = static_cast<float>((i * 7919u) % 257u) - 128.f;
    // Keep distinct winners on the first, middle and last pages.
    scores.front() = 500;
    scores[length / 2] = 600;
    scores.back() = 700;
    const auto ranked = select_dsa_positions(scores, length - 1);
    check(ranked.size() == std::min(length, 2048u));
    check(ranked[0] == length - 1 && ranked[1] == length / 2 && ranked[2] == 0);

    // Independent full sort: preserve input order for equal scores without
    // using the heap comparator's explicit position tie break.
    std::vector<std::uint32_t> expected(length);
    std::iota(expected.begin(), expected.end(), 0u);
    std::stable_sort(expected.begin(), expected.end(),
                     [&](auto a, auto b) { return scores[a] > scores[b]; });
    expected.resize(std::min(length, 2048u));
    check(ranked == expected);
    check(select_dsa_positions(scores, length / 2, 2) ==
          std::vector<std::uint32_t>{length / 2, 0});
}

} // namespace

int main() {
    boundaries();
    for (auto n : {15u, 16u, 17u, 2047u, 2048u, 2049u, 8192u, 32768u, 131072u, 262144u})
        compare_history(n);
}
