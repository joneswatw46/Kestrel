#include "dsa_select.hpp"
#include "dsa_select.cuh"
#include "dsa_cutoff.hpp"

#include <array>
#include <bit>
#include <limits>

namespace {

using kestrel::select_dsa_positions;

void check(bool ok) {
    if (!ok) throw std::runtime_error("DSA selection mismatch");
}

struct SerialBlock {
    static constexpr unsigned lane = 0, size = 1;
    unsigned& waits;
    void wait() const { ++waits; }
    bool any(bool value) const { return value; }
    unsigned bits(float score) const { return std::bit_cast<std::uint32_t>(score); }
};

void compare_network(std::span<const float> scores, unsigned visible,
                     const std::vector<std::uint32_t>& expected) {
    std::array<std::uint64_t, 2 * kestrel::kDsaTopK> keys;
    std::vector<std::uint32_t> out(std::min(visible, 2048u), 0xdeadbeefu);
    const auto initial = out;
    int accepted = -1;
    unsigned waits = 0;
    device::dsa_detail::rank(SerialBlock{waits}, keys.data(), scores.data(), visible,
                             out.data(), &accepted);
    check(accepted == (expected.empty() ? 0 : 1));
    check(out == (expected.empty() ? initial : expected));
    // A singleton needs no internal sort. A singleton tail needs only
    // the split and eleven merge stages after the first 66-stage sort.
    if (visible == 1) check(waits <= 1);
    if (visible == 2049) check(waits <= 66 + 12 + 1);
}

void exact_network() {
    using namespace device::dsa_detail;
    std::array<double, width + chunk> values;
    std::array<std::uint32_t, width + chunk> ids;
    std::array<double, width> winners;
    std::array<std::uint32_t, width> out;
    int accepted = -1;
    auto run = [&](const std::vector<double>& scores, bool check_float_range = false) {
        for (unsigned base = 0; base < scores.size(); base += chunk) {
            const auto n = std::min(chunk, unsigned(scores.size()) - base);
            unsigned waits = 0;
            rank_exact(SerialBlock{waits}, values.data(), ids.data(), scores.data() + base, base, n,
                       winners.data(), out.data(), &accepted, check_float_range);
            // No first-tile merge and at most a padded four-way tail sort.
            if (!base) check(waits <= 55 + 1);
            if (n <= 4) check(waits <= 3 + (base ? 12 : 0) + 1);
        }
    };
    for (unsigned size : {1u, 2u, 7u, 63u, 64u, 65u, 1023u, 1024u, 1025u, 2047u, 2048u, 2049u,
                          3071u, 3072u, 3073u, 8192u, 8195u, 32768u, 32771u, 131072u, 262144u}) {
        std::vector<double> scores(size);
        for (unsigned i = 0; i < size; ++i) {
            const double base = double((i * 73) % 17) - 8.;
            scores[i] = i % 3 ? base : std::nextafter(base, 9.);
        }
        if (size >= 7) {
            scores[0] = -DBL_MAX;
            scores[1] = -0.;
            scores[2] = 0.;
            scores[3] = scores.back() = DBL_MAX;
        }
        std::vector<std::uint32_t> expected(size);
        std::iota(expected.begin(), expected.end(), 0u);
        std::stable_sort(expected.begin(), expected.end(),
                         [&](auto a, auto b) { return scores[a] > scores[b]; });
        expected.resize(std::min(size, width));
        out.fill(UINT32_MAX);
        run(scores);
        check(accepted == 1);
        for (unsigned i = 0; i < expected.size(); ++i) {
            check(out[i] == expected[i]);
            check(std::bit_cast<std::uint64_t>(winners[i]) ==
                  std::bit_cast<std::uint64_t>(scores[expected[i]]));
        }
        // Attention consumes the FP64 winners in absolute position order.
        // Keep the independent stable-sort oracle, including its tie choices.
        std::sort(expected.begin(), expected.end());
        kestrel::order_dsa_positions(std::span(out).first(expected.size()), size);
        check(std::equal(expected.begin(), expected.end(), out.begin()));
        if (size < width) check(out[size] == UINT32_MAX);
    }
    // Full K, followed by a losing tile, then a partial tile which wins
    // only on the final bit of the FP64 score. No ties may displace IDs.
    std::vector<double> equal(width, 1.);
    run(equal);
    std::array<double, chunk> tail;
    auto append = [&](unsigned base, unsigned n) {
        unsigned waits = 0;
        rank_exact(SerialBlock{waits}, values.data(), ids.data(), tail.data(), base, n,
                   winners.data(), out.data(), &accepted, true);
        return waits;
    };
    tail.fill(1.);
    tail[0] = -2.;
    // A losing tile must not stage the 24 KiB of retained scores and IDs.
    std::fill_n(values.begin(), width, -7.);
    std::fill_n(ids.begin(), width, UINT32_MAX);
    check(append(width, chunk) == 0 && accepted == 1);
    for (unsigned i = 0; i < width; ++i) check(values[i] == -7. && ids[i] == UINT32_MAX);
    for (unsigned i = 0; i < width; ++i) check(out[i] == i && winners[i] == 1.);
    tail[16] = std::nextafter(1., 2.);
    append(width + chunk, 17);
    check(accepted == 1 && out[0] == width + chunk + 16 && winners[0] == tail[16]);
    for (unsigned i = 1; i < width; ++i) check(out[i] == i - 1 && winners[i] == 1.);
    // A winning singleton has no tile sort. Lane zero must wait for the
    // last retained ID before the split, then synchronize the split and
    // each of the log2(width) merge stages.
    run(equal);
    tail[0] = 2.;
    check(append(width, 1) >= 2 + std::countr_zero(width));
    check(accepted == 1 && out[0] == width && winners[0] == 2. && out.back() == width - 2);
    // Reject a losing overflow and keep the failure through a later tile.
    run(equal);
    tail[0] = -2.;
    tail[16] = -0x1.ffffffp127;
    append(width, chunk);
    check(accepted == 0);
    tail[16] = 2.;
    append(width + chunk, 17);
    check(accepted == 0);

    equal.push_back(1.);
    for (unsigned pos : {0u, chunk + 1, 2 * chunk}) {
        // Halfway between FLT_MAX and 2^128 rounds to infinity, even
        // when the score is negative and would drop out of the top K.
        for (double edge : {0x1.ffffffp127, -0x1.ffffffp127}) {
            equal[pos] = edge;
            run(equal, true);
            check(accepted == 0);
            equal[pos] = std::nextafter(edge, 0.);
            run(equal, true);
            check(accepted == 1);
            if (edge > 0) check(out[0] == pos && winners[0] == equal[pos]);
            equal[pos] = 1.;
        }
        for (double bad : {double(NAN), double(INFINITY), -double(INFINITY)}) {
            equal[pos] = bad;
            run(equal);
            check(accepted == 0);
            equal[pos] = 1.;
            run(equal);
            check(accepted == 1);
            for (unsigned i = 0; i < width; ++i) check(out[i] == i);
        }
    }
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

void position_order_failures() {
    using kestrel::order_dsa_positions;
    auto invalid = [](std::vector<std::uint32_t> ids, std::size_t visible) {
        const auto original = ids;
        rejects<std::exception>([&] { order_dsa_positions(ids, visible); });
        check(ids == original);
    };
    invalid({}, 0);
    invalid({1, 0}, 3);
    invalid({2, 1, 0}, 2);
    invalid({2, 1, 2}, 3);
    invalid({2, 1, 3}, 3);
    // Both monotone shortcuts require strict order and a visible maximum.
    invalid({0, 1, 1}, 3);
    invalid({2, 1, 1}, 3);
    invalid({0, 1, 3}, 3);
    invalid({3, 1, 0}, 3);
    std::array<std::uint32_t, 3> ascending{0, 1, 2};
    const auto original = ascending;
    order_dsa_positions(ascending, ascending.size());
    check(ascending == original);

    std::vector<std::uint32_t> ids(kestrel::kDsaTopK);
    std::iota(ids.rbegin(), ids.rend(), 0u);
    invalid(ids, kestrel::kMaxTokens + 1);
    ids.push_back(2048);
    invalid(ids, kestrel::kMaxTokens);
    ids.resize(kestrel::kDsaTopK - 1);
    invalid(ids, kestrel::kMaxTokens);
    ids.push_back(0);
    // A late error cannot partially reorder this answer or leave positions
    // set for the next, shorter one. Exercise both sides of a word boundary.
    for (auto bad : {63u, 64u, 262144u, UINT32_MAX}) {
        ids.back() = bad;
        invalid(ids, kestrel::kMaxTokens);
        std::array<std::uint32_t, 65> next;
        std::iota(next.rbegin(), next.rend(), 0u);
        order_dsa_positions(next, next.size());
        for (unsigned i = 0; i < next.size(); ++i) check(next[i] == i);
    }
    ids.back() = 262143;
    auto expected = ids;
    std::sort(expected.begin(), expected.end());
    order_dsa_positions(ids, kestrel::kMaxTokens);
    check(ids == expected);
}

void boundaries() {
    using limits = std::numeric_limits<float>;
    std::array<float, 6> scores{-2, -0.f, 0.f, 4, 5, limits::quiet_NaN()};
    // Future values, even a larger score or NaN, remain masked.
    check(select_dsa_positions(scores, 0) == std::vector<std::uint32_t>{0});
    check(select_dsa_positions(scores, 3) == std::vector<std::uint32_t>{3, 1, 2, 0});
    check(select_dsa_positions(scores, 3, 2) == std::vector<std::uint32_t>{3, 1});
    check(select_dsa_positions(scores, 4, 1) == std::vector<std::uint32_t>{4});
    compare_network(scores, 1, {0});
    compare_network(scores, 4, {3, 1, 2, 0});
    const std::array extremes{limits::lowest(), -limits::denorm_min(), -0.f, 0.f,
                              limits::denorm_min(), limits::max()};
    compare_network(extremes, 6, {5, 4, 2, 3, 1, 0});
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
        compare_network(scores, 6, {});
    }
    std::vector<float> long_scores(262145);
    rejects<std::out_of_range>([&] { select_dsa_positions(long_scores, 0); });
    long_scores.resize(262144);
    const auto ties = select_dsa_positions(long_scores, 262143);
    check(ties.size() == 2048);
    for (std::size_t i = 0; i < ties.size(); ++i) check(ties[i] == i);
    compare_network(long_scores, 262144, ties);
    long_scores.back() = -limits::infinity();
    rejects<std::invalid_argument>([&] { select_dsa_positions(long_scores, 262143); });
    compare_network(long_scores, 262144, {});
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
    compare_network(scores, length, expected);
    check(select_dsa_positions(scores, length / 2, 2) ==
          std::vector<std::uint32_t>{length / 2, 0});
}

} // namespace

int main() {
    boundaries();
    exact_network();
    position_order_failures();
    std::vector<std::uint32_t> table(kestrel::pageCount(2049));
    std::iota(table.begin(), table.end(), 0u);
    std::swap(table.front(), table.back());
    std::vector<std::uint8_t> pages(kestrel::totalPageBytes(2049));
    cutoff::encode(pages, table, 7);
    for (float w : {0x1p-26f, 0x1p-20f}) {
        auto scores = cutoff::expected(w);
        const auto ranked = select_dsa_positions(scores, 2048);
        check(ranked.back() == (w == 0x1p-26f ? 2047u : 2048u));
        compare_network(scores, 2049, ranked);
    }
    for (auto n : {15u, 16u, 17u, 2047u, 2048u, 2049u, 4095u, 4096u, 4097u,
                   8192u, 8195u, 32768u, 32771u, 131072u, 262144u})
        compare_history(n);
}
