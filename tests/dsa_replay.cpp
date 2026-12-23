#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>
#include "dsa_select.hpp"
#include "dsa_select.cuh"
#include "dsa_rows.hpp"
#include "indexer_key.hpp"
#include "kv_page_codec.hpp"
#include "kv_slot.hpp"
#include "rank_replay_fixture.hpp"

namespace {
// Probe each query word with a single nonzero key component. Reuse the
// history with a different active head, including three scalar tail rows.
void replay_query_features() {
    bench::IndexReadback audit;
    std::array<float, 131> scores;
    for (std::size_t t = 0; t < scores.size(); ++t) {
        std::array<float, 128> key{};
        key[t % 128] = 448.f;
        audit.append(0, t, key);
    }
    for (std::size_t h = 0; h < 4; ++h) {
        bench::IndexQuery query{};
        bench::IndexHeads heads{};
        heads[h] = query[512 + h] = h % 2 ? -1.f : 1.f;
        for (std::size_t i = 0; i < 128; ++i)
            query[h * 128 + i] = float(1 + i);
        for (std::size_t t = 0; t < scores.size(); ++t)
            scores[t] = float(heads[h] * 448. * (1 + t % 128) / std::sqrt(512.));
        const auto ids = kestrel::select_dsa_positions(scores, scores.size() - 1);
        audit.check_rank(0, query, scores, ids, &heads, ids);
    }
    if (audit.verified_scores != 4 * scores.size())
        throw std::runtime_error("incomplete query feature replay");
}

// Exercise the device sorting network and the independent readback together.
// Reproduce the *location* of T48-3828B's first inversion with synthetic keys.
void replay_precision_pair(unsigned count, unsigned rank, bool report = false) {
    using namespace device::dsa_detail;
    using Clock = std::chrono::steady_clock;
    const auto start = report ? Clock::now() : Clock::time_point{};
    struct Serial {
        unsigned lane = 0, size = 1;
        void wait() const {}
        bool any(bool value) const { return value; }
    };
    bench::IndexReadback audit;
    bench::IndexQuery query{};
    query[0] = query[129] = query[512] = query[513] = 1.f;
    const bench::IndexHeads heads{1., 1. + 0x1p-26, 0., 0.};
    std::vector<double> exact;
    for (auto mark : rank_pair_fixture(count, rank, count - 1)) {
        std::array<float, 128> key{};
        key[127] = 448.f; // exact scale of one, outside the active components
        key[0] = mark == 2 ? 2.f : mark == 0 ? 1.f : 0.f;
        key[1] = mark == 1 ? 1.f : 0.f;
        audit.append(0, exact.size(), key);
        exact.push_back((key[0] + key[1] * heads[1]) / std::sqrt(512.));
    }
    std::vector<float> scores(exact.begin(), exact.end());
    auto rounded = kestrel::select_dsa_positions(scores, count - 1);
    std::array<double, width + chunk> scratch;
    std::array<std::uint32_t, width + chunk> ids;
    std::array<double, width> winners;
    std::array<std::uint32_t, width> out;
    int accepted = 0;
    for (unsigned base = 0; base < count; base += chunk)
        rank_exact(Serial{}, scratch.data(), ids.data(), exact.data() + base, base,
                   std::min(chunk, count - base), winners.data(), out.data(), &accepted);
    const auto computed = report ? Clock::now() : Clock::time_point{};
    // Keep the original suite's failure order. In local mode let the
    // independent audit report the earliest differing rank and both IDs.
    const bool distinct = accepted == 1 && rounded[rank] == rank && out[rank] == count - 1;
    if (!distinct && (!report || accepted != 1))
        throw std::runtime_error("lost distinct FP32 and FP64 winners");
    audit.check_rank(0, query, scores, rounded, &heads, {out.data(), rounded.size()});
    if (!distinct)
        throw std::runtime_error("lost distinct FP32 and FP64 winners");
    if (audit.verified_scores != count)
        throw std::runtime_error("incomplete dual rank replay");
    if (report) {
        using namespace std::chrono;
        const auto verified = Clock::now();
        const auto compute_ns = duration_cast<nanoseconds>(computed - start).count();
        const auto verify_ns = duration_cast<nanoseconds>(verified - computed).count();
        if (compute_ns <= 0 || verify_ns <= 0)
            throw std::runtime_error("local pair timing unavailable");
        std::cout << "{\"rows\":" << count << ",\"rank\":" << rank
                  << ",\"compute_ns\":" << compute_ns << ",\"verify_ns\":" << verify_ns << "}\n";
    }
}

// A sorted, duplicate-free prefix can still omit a better winner. All
// scores tie here, so the omitted position beats the last one only by ID.
void replay_missing_rank() {
    constexpr unsigned count = 32768;
    bench::IndexReadback audit;
    bench::IndexQuery query{};
    bench::IndexHeads heads{};
    for (unsigned i = 0; i < count; ++i)
        audit.append(0, i, std::array<float, 128>{});
    std::vector<float> scores(count);
    std::vector<std::uint32_t> order(kestrel::kDsaTopK);
    std::iota(order.begin(), order.end(), 0u);
    for (auto rank : {0u, 1023u, 2047u}) {
        auto bad = order;
        bad.erase(bad.begin() + rank);
        bad.push_back(count - 1);
        // Check a displaced position, then an out-of-range ID at the same rank.
        for (auto actual : {bad[rank], std::numeric_limits<std::uint32_t>::max()}) {
            bad[rank] = actual;
            for (bool exact : {false, true}) {
                try {
                    audit.check_rank(0, query, scores, exact ? order : bad, &heads, bad);
                    throw std::runtime_error("accepted missing tied winner");
                } catch (const bench::IndexRankMismatch& e) {
                    const auto expected = std::string("resident index mismatch slot=0 query=32767") +
                                          (exact ? " fp64_rank=" : " rank=") + std::to_string(rank);
                    const auto detail = expected + " expected_position=" + std::to_string(rank) +
                                        " actual_position=" + std::to_string(actual);
                    if (expected != e.what() || detail != e.diagnostic() || audit.verified_scores) throw;
                }
            }
        }
    }
    audit.check_rank(0, query, scores, order, &heads, order);
    if (audit.verified_scores != count)
        throw std::runtime_error("missing rank retry failed");
}

kestrel::KvRow marker(std::size_t token) {
    kestrel::KvRow row;
    const float peak = 448.f * float(token + 1);
    row.k.front() = peak;
    row.v.back() = -peak / 2;
    row.dsa[token % row.dsa.size()] = peak / 4;
    return row;
}

// All four positions share the same low 16 bits. Their FP8 codes and
// lane agree, so a truncated address can only be caught via the scales.
void replay_wide_positions() {
    using namespace kestrel;
    constexpr std::size_t stride = 65536, length = 4 * stride;
    std::vector<std::uint32_t> table(pageCount(length));
    std::iota(table.rbegin(), table.rend(), 0u);
    std::unordered_map<std::size_t, std::vector<std::uint8_t>> pages;
    std::vector<float> scores(length);
    std::vector<std::uint32_t> expected;
    for (std::uint32_t token = stride - 1; token < length; token += stride) {
        expected.push_back(token);
        scores[token] = 1.f;
        const auto logical = token / kPageTokens;
        auto& page = pages[table.at(logical)];
        page.resize(kPageBytes);
        for (std::size_t layer = 0; layer < kLayers; ++layer)
            store_row(page, logical, layer, token, length, marker(token + layer * length));
    }
    auto verify = [&](std::size_t layer, std::size_t width) {
        const auto ranked = select_dsa_positions(scores, length - 1, width);
        if (ranked.size() != width || !std::equal(ranked.begin(), ranked.end(), expected.begin()))
            throw std::runtime_error("wide position tie lost");
        const auto rows = dsa_rows(layer, length, ranked, table, table.size());
        for (std::size_t i = 0; i < width; ++i) {
            const auto token = expected[i];
            const auto& address = rows.at(i);
            // load_row recalculates offsets from the token. Verify the
            // six offsets actually returned to the selected-row reader.
            const auto lane = 16 * layer + 15;
            const std::array<std::size_t, 6> offsets{
                lane * 256, 32768 + lane * 256, 65536 + lane * 128,
                81920 + lane * 4, 82432 + lane * 4, 82944 + lane * 4};
            if (address.offsets != offsets || address.page != table.at(token / kPageTokens))
                throw std::runtime_error("wide selected row address mismatch");
            const auto actual = load_row(pages.at(address.page), token / kPageTokens,
                                         layer, token, length);
            const auto want = marker(token + layer * length);
            if (actual.k != want.k || actual.v != want.v || actual.dsa != want.dsa)
                throw std::runtime_error("aliased long-context FP8 row");
        }
    };
    for (std::size_t layer = 0; layer < kLayers; ++layer) verify(layer, expected.size());

    // Rotate all four physical pages. A stale address still resolves to a
    // valid lane, but misses a fault on the relocated last layer and row.
    for (std::size_t i = 1; i < expected.size(); ++i) {
        auto& a = table.at(expected[i - 1] / kPageTokens);
        auto& b = table.at(expected[i] / kPageTokens);
        std::swap(pages.at(a), pages.at(b));
        std::swap(a, b);
    }
    auto& tail = pages.at(table.back());
    const auto offset = locate(kLayers - 1, length - 1, length).offsets[5];
    float saved;
    std::memcpy(&saved, tail.data() + offset, sizeof saved);
    std::memset(tail.data() + offset, 0, sizeof saved);
    verify(kLayers - 1, expected.size() - 1);
    try {
        verify(kLayers - 1, expected.size());
        throw std::runtime_error("relocated tail scale error missed");
    } catch (const std::invalid_argument&) {}
    // A one-ULP promotion moves the damaged row from outside the
    // cutoff to rank zero. Even a single selected row must now fail.
    scores.back() = std::nextafter(1.f, 2.f);
    std::rotate(expected.begin(), expected.end() - 1, expected.end());
    verify(kLayers - 2, 1);
    try {
        verify(kLayers - 1, 1);
        throw std::runtime_error("promoted damaged winner accepted");
    } catch (const std::invalid_argument&) {}
    std::memcpy(tail.data() + offset, &saved, sizeof saved);
    verify(kLayers - 1, 1);
    for (std::size_t layer = 0; layer < kLayers; ++layer) verify(layer, expected.size());
    scores.back() = 1.f;
    std::rotate(expected.begin(), expected.begin() + 1, expected.end());
    for (std::size_t layer = 0; layer < kLayers; ++layer) verify(layer, expected.size());
}

// Map two logical pages onto one physical page. Distinct selected
// lanes may coexist, but the same lane must fail in either rank order.
void replay_shared_page() {
    using namespace kestrel;
    constexpr auto len = 2 * kPageTokens;
    constexpr std::array<std::uint32_t, 2> table{0, 0};
    std::vector<std::uint8_t> page(kPageBytes);
    std::array<std::uint32_t, 2> tokens{0, len - 1};
    // Populate all layers before the first read so an overlapping
    // K/V/DSA or scale plane cannot hide behind immediate readback.
    for (std::size_t layer = 0; layer < kLayers; ++layer)
        for (auto token : tokens)
            store_row(page, token / kPageTokens, layer, token, len, marker(layer * len + token));
    for (int pass = 0; pass < 2; ++pass) {
        auto conflict = tokens;
        conflict[pass] = kPageTokens - 1;
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const auto rows = dsa_rows(layer, len, tokens, table, 1);
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                const auto token = tokens[i];
                const auto& row = rows.at(i);
                if (row.page != 0 || row.offsets != locate(layer, token, len).offsets)
                    throw std::runtime_error("distinct lanes on one page mapped incorrectly");
                const auto data = load_row(page, token / kPageTokens, layer, token, len);
                const auto expected = marker(layer * len + token);
                if (data.k != expected.k || data.v != expected.v || data.dsa != expected.dsa)
                    throw std::runtime_error("shared page lost a distinct FP8 row");
            }
            try {
                (void)dsa_rows(layer, len, conflict, table, 1);
                throw std::runtime_error("same lane on one physical page accepted");
            } catch (const std::invalid_argument&) {}
        }
        std::swap(tokens[0], tokens[1]);
    }
}

// Fail a two-row chunk on a new or partially published page. Relocate
// both pages, then retry one row at a time without disturbing the prefix.
void replay_relocated_retry(std::size_t retained, bool move_back = false) {
    using namespace kestrel;
    const auto committed = kPageTokens + retained;
    const auto len = committed + 2;
    KvSlot slot(len);
    const auto key = slot.reset({1, 0, 1, 1});
    std::array<std::uint32_t, 2> table{0, 1};
    std::vector<std::vector<std::uint8_t>> pages(2, std::vector<std::uint8_t>(kPageBytes));
    std::vector<float> scores(len);
    auto finish = [](PrefillChunk c, std::uint64_t delta) { return delta + c.count; };
    auto dirty_from = committed;
    std::size_t stop_layer = retained ? 1 : kLayers / 2;
    auto write = [&](std::size_t layer, std::size_t token, Placement p) {
        const bool dirty = token >= dirty_from;
        const auto value = (token + (dirty ? len : 0)) * kLayers + layer;
        store_row(pages.at(table.at(p.page)), p.page, layer, token, len, marker(value));
        scores[token] = dirty ? 100.f : float(token);
        return !(dirty && token == len - 1 && layer == stop_layer);
    };
    auto verify = [&](std::size_t count) {
        const auto view = slot.read(key);
        if (view.size() != count || view.delta() != count || view.table().size() != pageCount(count))
            throw std::runtime_error("relocated retry published the wrong prefix");
        const auto ranked = view.select(scores, count - 1);
        // Reverse only committed scores. The cancelled tail keeps its
        // winning values, even when it shares the same physical page.
        auto reversed = scores;
        for (std::size_t i = 0; i < count; ++i) reversed[i] = -scores[i];
        const auto oldest = view.select(reversed, count - 1);
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const auto rows = dsa_rows(layer, count, ranked, table, pages.size());
            const auto reverse_rows = dsa_rows(layer, count, oldest, table, pages.size());
            for (std::size_t rank = 0; rank < count; ++rank) {
                const auto token = count - 1 - rank;
                const auto logical = token / kPageTokens;
                const auto& p = rows.at(rank);
                const auto& back = reverse_rows.at(token);
                if (oldest.at(token) != token || back.page != p.page || back.offsets != p.offsets)
                    throw std::runtime_error("reversing rank order changed a relocated row");
                if (ranked.at(rank) != token || p.page != table[logical] ||
                    p.offsets != view.row(layer, token).offsets)
                    throw std::runtime_error("retry used an old page mapping or score");
                const auto row = load_row(pages.at(p.page), logical, layer, token, count);
                const auto expected = marker(token * kLayers + layer);
                if (row.k != expected.k || row.v != expected.v || row.dsa != expected.dsa)
                    throw std::runtime_error("retry retained a dirty row on the relocated page");
            }
        }
    };
    const auto first = retained ? committed : 0;
    if (first && !slot.prefill(key, 0, first, 2, kPageTokens, finish, write))
        throw std::runtime_error("partial second page rejected");
    if (slot.prefill(key, first, len - first, 0, kPageTokens, finish, write) ||
        scores[committed] != 100.f || scores.back() != 100.f)
        throw std::runtime_error("second page write failure missed");
    verify(committed);
    auto relocate = [&] {
        std::swap(pages[0], pages[1]);
        std::swap(table[0], table[1]);
    };
    relocate();
    verify(committed);
    if (retained) {
        // The same failure with a smaller chunk now commits just the first
        // row. The dirty final row still shares its physical page.
        dirty_from = len - 1;
        if (slot.prefill(key, committed, 2, 0, 1, finish, write))
            throw std::runtime_error("relocated cancellation ignored");
        verify(len - 1);
    }
    if (move_back) {
        // Finish every layer on the relocated page but lose the Delta
        // update. Moving the dirty page back must not publish this row.
        struct DeltaFailure {};
        const auto last = len - 1;
        std::size_t written = 0;
        auto track = [&](std::size_t layer, std::size_t token, Placement p) {
            if (token != last || layer != written++)
                throw std::runtime_error("relocated retry skipped a layer");
            return write(layer, token, p);
        };
        stop_layer = kLayers;
        try {
            (void)slot.prefill(key, last, 1, 0, 1,
                [&](PrefillChunk c, std::uint64_t d) -> std::uint64_t {
                    if (c.position != last || c.count != 1 || d != last || written != kLayers)
                        throw std::runtime_error("premature Delta update after relocation");
                    throw DeltaFailure{};
                }, track);
            throw std::runtime_error("relocated Delta failure ignored");
        } catch (const DeltaFailure&) {}
        verify(last);
        relocate();
        verify(last);
        written = 0;
        stop_layer = kLayers - 1;
        if (slot.append(key, last, 1, len, track) || written != kLayers)
            throw std::runtime_error("last-layer cancellation lost after moving back");
        verify(last);
    }
    dirty_from = len;
    for (auto token = retained ? len - 1 : committed; token < len; ++token) {
        if (!slot.append(key, token, 1, token + 1, write))
            throw std::runtime_error("relocated row retry rejected");
        verify(token + 1);
    }
}

// The final two places start on the old page. Signed zeros from the
// next page tie them, then two higher scores evict them one at a time.
void replay_cutoff(std::size_t length, std::span<const std::uint32_t> table) {
    using namespace kestrel;
    const auto mid = length / 2, end = mid + kPageTokens;
    constexpr auto fixed = kDsaTopK - 2;
    std::vector<float> reference(length, -1.f), staged(length, 4.f);
    std::fill_n(reference.begin(), fixed, 2.f);
    for (auto t = mid - 2; t < end; ++t) reference[t] = t % 2 ? -0.f : 0.f;
    reference[mid + 7] = reference[end - 1] = 1.f;
    KvSlot slot(length), sequential(length);
    const auto key = slot.reset({1, 0, 1, 1});
    const auto reference_key = sequential.reset(key.identity);
    for (std::size_t token = 0; token < end; ++token)
        if (!sequential.append(reference_key, token, 1, token + 1,
                               [](auto, auto, Placement) { return true; }))
            throw std::runtime_error("uninterrupted decode failed");
    auto baseline = sequential.read(reference_key);
    auto fill = [&](std::size_t first, std::size_t chunk, std::size_t dirty, std::size_t stop) {
        return slot.prefill(key, first, end - first, 1, chunk,
            [](PrefillChunk c, std::uint64_t delta) { return delta + c.count; },
            [&](std::size_t layer, std::size_t token, Placement) {
                if (layer == 0) staged[token] = token >= dirty ? 4.f : reference[token];
                return token != stop || layer != 6;
            });
    };
    auto verify = [&](std::size_t committed) {
        auto reader = slot.read(key);
        if (reader.size() != committed || reader.delta() != committed ||
            reader.table().size() != pageCount(committed))
            throw std::runtime_error("tied prefill published a partial chunk");
        std::vector<std::uint32_t> expected(kDsaTopK);
        std::iota(expected.begin(), expected.begin() + fixed, 0u);
        for (auto query = mid - 1; query < committed; ++query) {
            expected[fixed] = query < mid + 7 ? mid - 2 : mid + 7;
            expected.back() = query < mid + 7 ? mid - 1 : mid - 2;
            if (query == end - 1) expected.back() = end - 1;
            const auto ranked = reader.select(staged, query);
            if (ranked != expected || baseline.select(reference, query) != expected)
                throw std::runtime_error("tied prefill evicted the wrong position");
            // The page holding an eventual winner is only partially
            // committed on retry. Map using just the published table prefix.
            const auto rows = dsa_rows(7, committed, ranked,
                                       table.first(reader.table().size()), table.size());
            if (rows.size() != expected.size())
                throw std::runtime_error("tied prefill lost a selected row");
            for (std::size_t rank = 0; rank < expected.size(); ++rank) {
                const auto logical = baseline.row(7, expected[rank]);
                if (rows[rank].page != table[logical.page] ||
                    rows[rank].offsets != logical.offsets)
                    throw std::runtime_error("tied prefill read a different physical row");
            }
        }
    };
    // Interrupt in the first chunk on a new page, then in a chunk
    // containing the first real eviction on that same partially visible page.
    if (fill(0, 7, mid, mid + 3)) throw std::runtime_error("first chunk not cancelled");
    verify(mid);
    if (fill(mid, 3, mid + 6, mid + 8)) throw std::runtime_error("second chunk not cancelled");
    verify(mid + 6);
    // A submitted attention read still owns the partially filled page.
    // Do not overwrite its staged high scores even if a poll throws.
    const auto before = staged;
    struct PollFailure {};
    int polls = 0;
    slot.submit_read(key, [&](const KvSlot::Reader& pending) {
        const auto ranked = pending.select(staged, mid + 5);
        if (pending.size() != mid + 6 || pending.delta() != pending.size() ||
            ranked != baseline.select(reference, mid + 5))
            throw std::runtime_error("submitted read included cancelled scores");
    }, [&] {
        if (++polls == 2) throw PollFailure{};
        return polls == 3;
    }, 7);
    auto blocked_retry = [&] {
        try {
            (void)fill(mid + 6, 5, end, end);
            throw std::runtime_error("retry started with a pending page read");
        } catch (const std::logic_error&) {}
        if (staged != before) throw std::runtime_error("blocked retry overwrote scores");
    };
    try {
        (void)slot.drain_read(key, 6);
        throw std::runtime_error("wrong layer drained the page read");
    } catch (const std::invalid_argument&) {}
    if (polls || slot.drain_read(key, 7))
        throw std::runtime_error("early page completion");
    blocked_retry();
    try {
        (void)slot.drain_read(key, 7);
        throw std::runtime_error("page poll failure lost");
    } catch (const PollFailure&) {}
    blocked_retry();
    if (!slot.drain_read(key, 7) || polls != 3)
        throw std::runtime_error("page completion lost after poll failure");
    // Publish the first eviction, then fail Delta after staging a second
    // winner. Neither its score nor the poisoned rows may enter the prefix.
    struct DeltaFailure {};
    const auto retry = mid + 11;
    try {
        (void)slot.prefill(key, mid + 6, end - (mid + 6), 1, 5,
            [&](PrefillChunk c, std::uint64_t delta) {
                if (delta != c.position || c.count != 5)
                    throw std::runtime_error("cutoff Delta advanced before KV");
                if (c.position == retry) throw DeltaFailure{};
                return delta + c.count;
            },
            [&](std::size_t layer, std::size_t token, Placement) {
                if (layer == 0) staged[token] = token < retry ? reference[token] : 4.f;
                return true;
            });
        throw std::runtime_error("cutoff Delta failure lost");
    } catch (const DeltaFailure&) {}
    verify(retry);
    // Change the split so the second winner is now a one-row chunk.
    // A cancellation there must keep all four successfully retried ties.
    if (fill(retry, 2, end - 1, end - 1))
        throw std::runtime_error("cutoff winner published on cancellation");
    verify(end - 1);
    {
        auto prefix = slot.read(key);
        if (staged[end - 1] != 4.f)
            throw std::runtime_error("cancelled cutoff score not staged");
        try {
            (void)prefix.select(staged, end - 1);
            throw std::runtime_error("unpublished cutoff winner visible");
        } catch (const std::out_of_range&) {}
    }
    if (!fill(end - 1, 1, end, end)) throw std::runtime_error("tied prefill retry failed");
    verify(end);

    // Revisit the last query on the old page with its own scores.
    // Later values in that buffer were never produced for this query.
    auto previous = reference;
    previous[mid - 1] = 3.f;
    std::fill(previous.begin() + mid, previous.end(), std::numeric_limits<float>::quiet_NaN());
    auto reader = slot.read(key);
    for (auto query : {end - 1, mid - 1, mid, mid - 1, mid + 7, mid - 1, end - 1}) {
        const bool old = query < mid;
        const auto ranked = reader.select(old ? previous : staged, query);
        if (old) {
            if (ranked.size() != kDsaTopK || ranked.front() != mid - 1 || ranked.back() != mid - 2)
                throw std::runtime_error("new query scores replaced the old page winners");
            for (std::size_t i = 0; i < fixed; ++i)
                if (ranked[i + 1] != i) throw std::runtime_error("old page tie order changed");
        } else if (ranked != baseline.select(reference, query)) {
            throw std::runtime_error("old query survived an advance to the next page");
        }
        const auto rows = dsa_rows(7, query + 1, ranked, table.first(pageCount(query + 1)), table.size());
        for (std::size_t rank = 0; rank < ranked.size(); ++rank) {
            const auto logical = baseline.row(7, ranked[rank]);
            if (rows.at(rank).page != table[logical.page] || rows.at(rank).offsets != logical.offsets)
                throw std::runtime_error("interleaved query reused a stale placement");
        }
    }
}

// Check the wire image independently of locate(), store_row() and
// load_row(). Matching bugs in the page writer and reader could otherwise
// cancel out. marker() sets one signed peak per vector and three
// distinct scales. Every other byte must be positive zero.
bool matches_marker(std::span<const std::uint8_t> page, std::size_t token) {
    constexpr std::size_t slots = 8 * 16;
    constexpr auto scales = slots * (256 + 256 + 128);
    if (page.size() != scales + 3 * slots * sizeof(float))
        throw std::runtime_error("unexpected sparse page size");
    const auto slot = 5 * 16 + token % 16;
    std::array<std::uint8_t, 256> k{}, v{};
    std::array<std::uint8_t, 128> dsa{};
    k.front() = dsa[token % 128] = 0x7e;
    v.back() = 0xfe;
    for (std::size_t plane = 0; plane < 3; ++plane) {
        float scale;
        std::memcpy(&scale, page.data() + scales + (plane * slots + slot) * sizeof(float),
                    sizeof(float));
        if (scale != float(token + 1) / float(1u << plane)) return false;
    }
    return std::equal(k.begin(), k.end(), page.begin() + slot * 256) &&
           std::equal(v.begin(), v.end(), page.begin() + (slots + slot) * 256) &&
           std::equal(dsa.begin(), dsa.end(), page.begin() + slots * 512 + slot * 128);
}

// A torn page-table swap leaves both logical pages mapped to the same
// physical page. Place the only conflicting lane at the very last rank.
void replay_torn_swap(std::size_t visible, std::span<const std::uint32_t> order,
                      std::span<const std::uint32_t> mapping,
                      std::uint32_t first, std::uint32_t last) {
    using namespace kestrel;
    const auto a = first / kPageTokens, b = last / kPageTokens;
    std::vector<std::uint32_t> ranked{first};
    for (auto token : order) {
        if (token / kPageTokens != a && token / kPageTokens != b)
            ranked.push_back(token);
        if (ranked.size() == kDsaTopK - 1) break;
    }
    if (ranked.size() != kDsaTopK - 1) throw std::runtime_error("short torn swap fixture");
    std::vector<std::uint32_t> torn(mapping.begin(), mapping.end());
    torn[b] = torn[a];
    const auto prefix = dsa_rows(5, visible, ranked, torn, torn.size());
    ranked.push_back(last);
    try {
        (void)dsa_rows(5, visible, ranked, torn, torn.size());
        throw std::runtime_error("physical collision at last rank accepted");
    } catch (const std::invalid_argument&) {}
    // Keep the shared page but move the final rank by just one lane.
    // The other 2,047 selections and all six offsets must remain valid.
    ranked.back() = last ^ 1u;
    const auto adjacent = dsa_rows(5, visible, ranked, torn, torn.size());
    if (adjacent.size() != kDsaTopK || adjacent.back().page != mapping[a] ||
        adjacent.back().offsets != locate(5, ranked.back(), visible).offsets ||
        adjacent.back().offsets == adjacent.front().offsets)
        throw std::runtime_error("adjacent lane of shared page mapped incorrectly");
    ranked.back() = last;
    const auto retried = dsa_rows(5, visible, ranked, mapping, mapping.size());
    if (retried.size() != kDsaTopK || prefix.size() != kDsaTopK - 1 ||
        retried.back().page != mapping[b] || retried.back().offsets != prefix.front().offsets)
        throw std::runtime_error("failed to recover last rank after torn swap");
    for (const auto* rows : {&adjacent, &retried})
        for (std::size_t i = 0; i < prefix.size(); ++i)
            if ((*rows)[i].page != prefix[i].page || (*rows)[i].offsets != prefix[i].offsets)
                throw std::runtime_error("torn swap recovery changed unaffected ranks");
}

// Scatter more than 2,048 contenders across the entire context without
// allocating a full 256K page pool. Equal scores span unrelated pages.
void replay_sparse(const kestrel::KvSlot::Reader& view, std::span<const std::uint32_t> table) {
    using namespace kestrel;
    constexpr std::size_t samples = 160;
    std::vector<float> scores(view.size(), -1.f);
    std::unordered_map<std::uint32_t, std::vector<std::uint8_t>> pages;
    auto store = [&](std::size_t token) {
        const auto logical = token / kPageTokens;
        auto& page = pages[table[logical]];
        page.resize(kPageBytes);
        store_row(page, logical, 5, token, view.size(), marker(token));
    };
    auto sample_start = [&](std::size_t i) {
        return (i * (table.size() - 1) / (samples - 1)) * kPageTokens;
    };
    for (std::size_t i = 0; i < samples; ++i) {
        for (std::size_t lane = 0; lane < kPageTokens; ++lane) {
            const auto token = sample_start(i) + lane;
            if (token >= view.size()) break;
            scores[token] = float((13 * i + 5 * lane) % 17);
            store(token);
        }
    }
    // Guarantee readback of the last valid row even for a single-lane tail.
    if (view.size() % kPageTokens) scores.back() = 17.f;
    // At the halfway queries, fewer than 2,048 sampled rows are visible.
    // Back the earliest low-scoring ties that complete those rankings.
    for (std::size_t token = 0; token < kDsaTopK; ++token)
        if (scores[token] < 0) store(token);
    // Walk back through a sampled page after a full query, then advance
    // again. No later winner may survive in a shorter tied prefix.
    const auto boundary = sample_start(samples / 2);
    const auto partial = boundary + kPageTokens / 2;
    std::vector<std::uint32_t> mapping(table.begin(), table.end());
    int full_reads = 0;
    std::uint32_t promote = 0, displaced = 0;
    std::vector<std::uint32_t> original;
    for (auto visible : {view.size() / 2, partial, view.size(), boundary + kPageTokens,
                         partial, boundary + 1, boundary, partial,
                         view.size(), view.size(), view.size(), view.size(), view.size()}) {
        const int pass = visible == view.size() ? ++full_reads : 0;
        if (pass == 3) scores[promote] = 18.f;  // outrank even a partial tail
        // With the original mapping restored, the repaired challenger
        // must still win by one FP32 step, then lose on an exact tie.
        if (pass == 5) scores[promote] = std::nextafter(scores[displaced], 18.f);
        if (pass == 6) scores[promote] = scores[displaced];
        std::vector<std::uint32_t> order(visible);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(),
            [&](auto a, auto b) { return scores[a] > scores[b]; });
        if (scores[order[kDsaTopK - 1]] != scores[order[kDsaTopK]])
            throw std::runtime_error("sparse fixture lost its cutoff tie");
        // Relocate the last winner and an excluded tie after rewinding
        // and before revisiting the identical full ranking. A cached
        // physical placement now sees different data at the old address.
        if (pass == 2) {
            const auto winner = order[kDsaTopK - 1];
            const auto other = std::find_if(order.begin() + kDsaTopK, order.end(),
                [&](auto t) { return scores[t] == scores[winner] &&
                                     t % kPageTokens == winner % kPageTokens; });
            if (other == order.end()) throw std::runtime_error("missing distinct tied page");
            auto& a = mapping[winner / kPageTokens];
            auto& b = mapping[*other / kPageTokens];
            std::swap(pages.at(a), pages.at(b));
            std::swap(a, b);
            // Fault the relocated cutoff row, leaving its old address
            // intact. A stale address or a partial decode would miss it.
            const auto moved = dsa_rows(5, visible, std::span(order).first(kDsaTopK),
                                        mapping, table.size()).back();
            if (moved.page != a) throw std::runtime_error("stale cutoff address");
            auto& page = pages.at(a);
            const auto lane = 5 * kPageTokens + winner % kPageTokens;
            for (std::size_t plane = 0; plane < 3; ++plane) {
                // A sign flip on a zero passes ordinary float equality.
                // Require the independent wire check to catch it.
                const auto zero = plane == 2 ? (winner + 1) % 128 : 1;
                auto& sign = page.at(moved.offsets[plane] + zero);
                sign ^= 0x80;
                const auto decoded = load_row(page, winner / kPageTokens, 5, winner, visible);
                const auto expected = marker(winner);
                if (decoded.k != expected.k || decoded.v != expected.v ||
                    decoded.dsa != expected.dsa || matches_marker(page, winner))
                    throw std::runtime_error("missed signed zero at relocated cutoff");
                sign ^= 0x80;
                auto& byte = page.at(kPartOffsets[plane] + (lane + 1) * kVecBytes[plane] - 1);
                const auto saved = byte;
                byte = 0x7f;
                try {
                    (void)load_row(pages.at(moved.page), winner / kPageTokens, 5, winner, visible);
                    throw std::runtime_error("accepted corrupt relocated cutoff row");
                } catch (const std::invalid_argument&) {}
                byte = saved;
            }
            // The old address now holds an excluded tie at the exact
            // same offsets. Its bad DSA scale must not invalidate the
            // following full sparse read, even for other lanes on b.
            const auto old = pages.at(b).begin() + kPartOffsets[5] + lane * sizeof(float);
            std::fill_n(old, sizeof(float), 0);
            promote = *other;
            displaced = winner;
            replay_torn_swap(visible, order, mapping, displaced, promote);
            replay_torn_swap(visible, order, mapping, promote, displaced);
        }
        order.resize(kDsaTopK);
        const auto ranked = view.select(scores, visible - 1);
        if (ranked != order) throw std::runtime_error("sparse ranking differs from full sort");
        if (pass == 1) original = ranked;
        if (pass == 5 && (std::find(ranked.begin(), ranked.end(), promote) == ranked.end() ||
                          std::find(ranked.begin(), ranked.end(), displaced) != ranked.end()))
            throw std::runtime_error("lost one-step advantage after page recovery");
        if (pass == 6 && (ranked != original || ranked.back() != displaced))
            throw std::runtime_error("cutoff tie did not restore original ranking");
        if (pass == 4) {
            // Move both valid pages back after verifying the whole
            // repaired ranking. Reusing the previous address would now
            // silently return a different but perfectly valid row.
            const auto logical = promote / kPageTokens;
            auto& a = mapping[logical];
            auto& b = mapping[displaced / kPageTokens];
            const auto old_page = a;
            std::swap(pages.at(a), pages.at(b));
            std::swap(a, b);
            if (!std::equal(mapping.begin(), mapping.end(), table.begin()))
                throw std::runtime_error("reverse relocation did not restore table");
            const auto stale = load_row(pages.at(old_page), logical, 5, promote, visible);
            if (stale.dsa != marker(displaced).dsa || stale.dsa == marker(promote).dsa)
                throw std::runtime_error("missing stale address control after repair");
        }
        const auto rows = dsa_rows(5, visible, ranked,
                                   std::span(mapping).first(pageCount(visible)), table.size());
        if (rows.size() != order.size()) throw std::runtime_error("sparse rank count changed");
        if (pass == 3) {
            // Only promotion makes the damaged lane visible. Repair it
            // in place, then verify the whole new selection below.
            if (ranked.front() != promote) throw std::runtime_error("missing promoted tie");
            const auto logical = promote / kPageTokens;
            auto& page = pages.at(rows.front().page);
            try {
                (void)load_row(page, logical, 5, promote, visible);
                throw std::runtime_error("stale cutoff scale still readable");
            } catch (const std::invalid_argument&) {}
            // A failed repair reaches the last DSA component after staging
            // different K/V codes and scales. It must not publish either
            // plane, touch another lane, or mask the original bad scale.
            const auto before = page;
            auto bad = marker(promote + 1);
            bad.k.front() *= -1;
            bad.v.back() *= -1;
            bad.dsa.back() = std::numeric_limits<float>::quiet_NaN();
            try {
                store_row(page, logical, 5, promote, visible, bad);
                throw std::runtime_error("accepted partial relocated row repair");
            } catch (const std::invalid_argument&) {}
            if (page != before)
                throw std::runtime_error("failed relocated row repair changed page");
            store_row(page, logical, 5, promote, visible, marker(promote));
            // The scale was the only corrupt field. No byte outside
            // that field may change, even in an unselected lane.
            const auto scale = rows.front().offsets[5];
            if (!std::equal(page.begin(), page.begin() + scale, before.begin()) ||
                !std::equal(page.begin() + scale + sizeof(float), page.end(),
                            before.begin() + scale + sizeof(float)))
                throw std::runtime_error("relocated repair changed unrelated bytes");
        }
        for (std::size_t rank = 0; rank < order.size(); ++rank) {
            const auto token = order[rank];
            const auto logical = view.row(5, token);
            const auto& physical = rows[rank];
            if (physical.page != mapping[logical.page] || physical.offsets != logical.offsets)
                throw std::runtime_error("sparse rank mapped to the wrong row");
            const auto& page = pages.at(physical.page);
            if (!matches_marker(page, token))
                throw std::runtime_error("sparse FP8 row bytes or scales changed");
            const auto row = load_row(page, logical.page, 5, token, visible);
            const auto expected = marker(token);
            if (row.k != expected.k || row.v != expected.v || row.dsa != expected.dsa)
                throw std::runtime_error("sparse FP8 row differs from full sort");
        }
    }
}

// A one-lane tail has no published page yet. Longer tails already
// expose the page but must still hide the last row until all layers land.
void replay_tail_failure(std::size_t capacity) {
    using namespace kestrel;
    KvSlot slot(capacity);
    const auto key = slot.reset({1, 0, 1, 1});
    const auto last = capacity - 1;
    if (!slot.prefill(key, 0, last, 1, kPageTokens,
                      [](PrefillChunk c, std::uint64_t d) { return d + c.count; },
                      [](auto, auto, auto) { return true; }))
        throw std::runtime_error("tail prefix rejected");
    std::vector<std::uint8_t> page(kPageBytes);
    for (std::size_t stop = 0; stop <= kLayers; ++stop) {
        std::size_t written = 0;
        const bool committed = slot.append(key, last, 1, capacity,
            [&](std::size_t layer, std::size_t token, Placement p) {
                if (token != last || layer != written++)
                    throw std::runtime_error("tail retry skipped a layer");
                const auto value = stop < kLayers ? layer + kLayers : layer;
                store_row(page, p.page, layer, token, capacity, marker(value));
                return layer != stop;
            });
        const auto view = slot.read(key);
        const auto visible = stop == kLayers ? capacity : last;
        if (committed != (stop == kLayers) || written != std::min(kLayers, stop + 1) ||
            view.size() != visible || view.delta() != visible || view.table().size() != pageCount(visible))
            throw std::runtime_error("tail failure changed the committed prefix");
        if (!committed) {
            try {
                (void)view.row(stop, last);
                throw std::runtime_error("failed layer visible in tail");
            } catch (const std::out_of_range&) {}
        }
    }
    const auto view = slot.read(key);
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        const auto row = load_row(page, view.row(layer, last).page, layer, last, capacity);
        const auto expected = marker(layer);
        if (row.k != expected.k || row.v != expected.v || row.dsa != expected.dsa)
            throw std::runtime_error("stale layer after tail retry");
    }
}

// Abort inside the penultimate page and spend some of the old output
// reservation on a longer prompt. The earlier partial chunk stays committed.
void replay_shorter_reservation(std::size_t capacity) {
    using namespace kestrel;
    const auto boundary = (capacity - 1) / kPageTokens * kPageTokens;
    const auto base = boundary - 4;
    KvSlot slot(capacity);
    const auto key = slot.reset({1, 0, 1, 1});
    auto finish = [](PrefillChunk c, std::uint64_t d) { return d + c.count; };
    std::vector<float> scores(capacity);
    if (!slot.prefill(key, 0, base, capacity - base, kPageTokens, finish,
                      [](auto, auto, auto) { return true; }))
        throw std::runtime_error("initial reservation rejected");
    if (slot.prefill(key, base, 3, capacity - base - 3, 3, finish,
            [&](auto layer, auto token, Placement) {
                scores[token] = 100.f;
                return token != base + 2 || layer != kLayers - 1;
            }))
        throw std::runtime_error("aborted prompt committed");
    {
        const auto view = slot.read(key);
        if (view.size() != base || view.delta() != base || view.select(scores, base - 1).front() != 0)
            throw std::runtime_error("aborted prompt leaked a winner");
    }
    std::vector<std::uint8_t> tail(kPageBytes);
    auto rewrite = [&](auto layer, auto token, Placement p) {
        if (token == boundary)
            store_row(tail, p.page, layer, token, capacity, marker(layer));
        if (layer == kLayers - 1) scores[token] = float(token - base + 1);
        return true;
    };
    // The last chunk of the penultimate page commits. Fail the first
    // Delta update on the next page after all its layers have been written.
    struct DeltaFailure {};
    try {
        (void)slot.prefill(key, base, 5, capacity - boundary - 1, 2,
            [&](PrefillChunk c, std::uint64_t d) {
                if (c.position == boundary) {
                    if (d != boundary || c.count != 1 || scores[boundary] != 100.f)
                        throw std::runtime_error("Delta staged before final row write");
                    throw DeltaFailure{};
                }
                return finish(c, d);
            },
            [&](auto layer, auto token, Placement p) {
                if (token == boundary) {
                    store_row(tail, p.page, layer, token, capacity, marker(kLayers + layer));
                    if (layer == kLayers - 1) scores[token] = 100.f;
                    return true;
                }
                return rewrite(layer, token, p);
            });
        throw std::runtime_error("cross-page Delta failure ignored");
    } catch (const DeltaFailure&) {}
    auto verify = [&](std::size_t count) {
        const auto view = slot.read(key);
        if (view.size() != count || view.delta() != count ||
            view.table().size() != pageCount(count) ||
            view.select(scores, count - 1).front() != count - 1)
            throw std::runtime_error("retry kept aborted scores or exposed reserved rows");
        // The failed Delta leaves an entire encoded row in the same lane
        // the retry will reuse, whether by prompt extension or by decode.
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const bool dirty = count == boundary;
            const auto page = dirty ? boundary / kPageTokens : view.row(layer, boundary).page;
            const auto row = load_row(tail, page, layer, boundary, dirty ? capacity : count);
            const auto expected = marker(dirty ? kLayers + layer : layer);
            if (row.k != expected.k || row.v != expected.v || row.dsa != expected.dsa)
                throw std::runtime_error("retry did not replace the rolled-back FP8 lane");
        }
    };
    verify(boundary);
    // Keep one decode row. For a single-lane tail only the decode opens
    // the next page, while longer tails publish it during extended prefill.
    const auto last = capacity - 1;
    if (!slot.prefill(key, boundary, last - boundary, 1, 3, finish, rewrite))
        throw std::runtime_error("extending into reserved page failed");
    verify(last);
    if (!slot.append(key, last, 1, capacity, rewrite))
        throw std::runtime_error("remaining decode reservation lost");
    verify(capacity);
    const auto view = slot.read(key);
    if (view.select(scores, boundary - 1).front() != boundary - 1 ||
        view.row(kLayers - 1, last).page != pageCount(capacity) - 1)
        throw std::runtime_error("cross-page reuse changed earlier selection or final placement");
}

// A replacement slot reuses the same last physical page but has room
// for just one of the two rows left by an interrupted chunk.
void replay_shrunk_tail() {
    using namespace kestrel;
    constexpr auto capacity = kDsaTopK + 2;
    std::vector<std::uint8_t> page(kPageBytes);
    std::vector<float> scores(capacity, 0.f);
    auto finish = [](PrefillChunk c, std::uint64_t delta) { return delta + c.count; };
    {
        KvSlot original(capacity);
        const auto key = original.reset({1, 0, 1, 1});
        if (original.prefill(key, 0, capacity, 0, kPageTokens, finish,
                [&](auto layer, auto token, Placement p) {
                    if (token >= kDsaTopK) {
                        store_row(page, p.page, layer, token, capacity, marker(token + layer));
                        scores[token] = 10.f;
                    }
                    return token != capacity - 1 || layer != kLayers - 1;
                }))
            throw std::runtime_error("last layer interruption ignored");
        const auto reader = original.read(key);
        if (reader.size() != kDsaTopK || reader.delta() != kDsaTopK || scores.back() != 10.f)
            throw std::runtime_error("aborted final page committed");
    }
    KvSlot smaller(capacity - 1);
    const auto key = smaller.reset({1, 0, 1, 1});
    if (!smaller.prefill(key, 0, kDsaTopK, 1, 7, finish, [](auto, auto, auto) { return true; }))
        throw std::runtime_error("narrower prompt rejected");
    auto rewrite = [&](auto layer, auto token, Placement p) {
        store_row(page, p.page, layer, token, capacity - 1, marker(layer));
        scores[token] = 1.f;
        return true;
    };
    try {
        (void)smaller.append(key, kDsaTopK, 2, capacity, rewrite);
        throw std::runtime_error("old reservation accepted by smaller slot");
    } catch (const std::out_of_range&) {}
    if (scores[kDsaTopK] != 10.f || !smaller.append(key, kDsaTopK, 1, capacity - 1, rewrite))
        throw std::runtime_error("smaller slot rewrote an unadmitted row");
    auto verify = [&](const KvSlot::Reader& reader, std::size_t count) {
        if (reader.size() != count || reader.delta() != count || scores[kDsaTopK] != 1.f ||
            (count == capacity && scores.back() != 2.f) ||
            reader.select(scores, count - 1).front() != count - 1)
            throw std::runtime_error("replacement slot leaked the old winner");
        for (auto token = kDsaTopK; token < count; ++token)
            for (std::size_t layer = 0; layer < kLayers; ++layer) {
                const auto logical = reader.row(layer, token);
                const auto row = load_row(page, logical.page, layer, token, count);
                const auto expected = marker((token - kDsaTopK) * kLayers + layer);
                if (row.k != expected.k || row.v != expected.v || row.dsa != expected.dsa)
                    throw std::runtime_error("replacement slot reused stale FP8 data");
            }
        if (count == capacity) return;
        if (scores.back() != 10.f) throw std::runtime_error("missing dirty score");
        // The old lane is intact on a mapped page. Even a previously
        // selected address must be checked against the new committed size.
        constexpr std::uint32_t stale = capacity - 1;
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const auto old = load_row(page, stale / kPageTokens, layer, stale, capacity);
            const auto expected = marker(stale + layer);
            if (old.k != expected.k || old.v != expected.v || old.dsa != expected.dsa)
                throw std::runtime_error("stale lane was not preserved for the read probe");
            try {
                (void)reader.row(layer, stale);
                throw std::runtime_error("old address visible on the partial page");
            } catch (const std::out_of_range&) {}
            try {
                (void)dsa_rows(layer, reader.size(), std::array{stale}, reader.table(),
                               reader.table().size());
                throw std::runtime_error("old selection visible on the partial page");
            } catch (const std::invalid_argument&) {}
        }
        try {
            (void)reader.select(scores, capacity - 1);
            throw std::runtime_error("old tail score visible after shrinking");
        } catch (const std::out_of_range&) {}
    };
    verify(smaller.read(key), capacity - 1);

    // Restore capacity but leave the old final lane reserved. Its dirty
    // winner must remain invisible until decode rewrites all eight layers.
    KvSlot larger(capacity);
    const auto next = larger.reset(key.identity);
    if (!larger.prefill(next, 0, capacity - 1, 1, 5, finish,
            [&](auto layer, auto token, Placement p) {
                return token < kDsaTopK || rewrite(layer, token, p);
            }))
        throw std::runtime_error("restored capacity rejected the shorter prompt");
    verify(larger.read(next), capacity - 1);
    if (!larger.append(next, capacity - 1, 1, capacity,
            [&](auto layer, auto token, Placement p) {
                store_row(page, p.page, layer, token, capacity, marker(kLayers + layer));
                scores[token] = 2.f;
                return true;
            }))
        throw std::runtime_error("reserved row rejected after restoring capacity");
    verify(larger.read(next), capacity);
}

// Reattach the original score pool after an intervening generation.
// Neither pointer equality nor an identical prefix can revive the old key.
void replay_pool_return() {
    using namespace kestrel;
    constexpr auto len = kDsaTopK + 1;
    auto pool = std::make_shared<std::vector<float>>(len);
    auto other = std::make_shared<std::vector<float>>(len);
    KvSlot slot(len);
    const auto first = slot.reset({1, 0, 1, 1}, pool);
    const auto seed = [](auto, auto, Placement) { return true; };
    if (!slot.append(first, 0, kDsaTopK, 71, seed))
        throw std::runtime_error("initial prefix rejected");
    const auto second = slot.reset(first.identity, other);
    const auto key = slot.reset(first.identity, pool);
    if (!slot.append(key, 0, kDsaTopK, 71, seed))
        throw std::runtime_error("reattached prefix rejected");
    struct DeltaFailure {};
    for (unsigned attempt = 0; attempt < 3; ++attempt) {
        for (auto stale : {first, second}) {
            try {
                (void)slot.read(stale, pool.get());
                throw std::runtime_error("old key read the reattached score pool");
            } catch (const std::invalid_argument&) {}
        }
        try {
            const bool done = slot.prefill(key, kDsaTopK, 1, 0, 1,
                [&](PrefillChunk, std::uint64_t previous) {
                    if (previous != 71) throw std::runtime_error("failed Delta survived retry");
                    if (attempt < 2) throw DeltaFailure{};
                    return previous + 1;
                },
                [&](auto layer, auto token, Placement) {
                    if (layer == kLayers - 1) pool->at(token) = float(3 - attempt);
                    return true;
                });
            if (!done || attempt != 2) throw std::runtime_error("missing Delta rejection");
        } catch (const DeltaFailure&) {
            if (attempt == 2) throw;
        }
        const auto view = slot.read(key, pool.get());
        const auto count = attempt == 2 ? len : kDsaTopK;
        if (view.size() != count || view.table().size() != pageCount(count) ||
            view.delta() != (attempt == 2 ? 72u : 71u) || pool->back() != float(3 - attempt) ||
            view.select(*pool, count - 1).front() != (attempt == 2 ? kDsaTopK : 0))
            throw std::runtime_error("reattached pool published a failed Delta or stale winner");
    }
}

// The last lane of the prefix is committed separately from the next two
// rows. Fail Delta after both rows have scores, then retry one at a time.
void replay_split_delta() {
    using namespace kestrel;
    constexpr auto len = kDsaTopK + 2;
    KvSlot slot(len);
    const auto old = slot.reset({1, 0, 1, 1});
    if (!slot.append(old, 0, kDsaTopK, 71, [](auto, auto, Placement) { return true; }))
        throw std::runtime_error("old selection prefix rejected");
    slot.submit_read(old, [](const auto&) {}, [] { return true; }, kLayers - 1);
    if (!slot.drain_read(old, kLayers - 1))
        throw std::runtime_error("old selection did not drain");
    const auto key = slot.reset(old.identity);
    std::vector<float> scores(len, 0.f);
    if (!slot.append(key, 0, kDsaTopK - 1, 70, [](auto, auto, Placement) { return true; }))
        throw std::runtime_error("split Delta prefix rejected");
    struct DeltaFailure {};
    try {
        slot.prefill(key, kDsaTopK - 1, 3, 0, 3,
            [](PrefillChunk c, std::uint64_t d) {
                if (c.position == kDsaTopK && c.count == 2 && d == 71) throw DeltaFailure{};
                return d + c.count;
            },
            [&](auto layer, auto token, Placement) {
                if (layer == kLayers - 1 && token >= kDsaTopK) scores[token] = 99.f;
                return true;
            });
        throw std::runtime_error("missing second-page Delta failure");
    } catch (const DeltaFailure&) {}
    if (scores[kDsaTopK] != 99.f || scores.back() != 99.f)
        throw std::runtime_error("second-page scores not staged before Delta");
    std::vector<std::uint32_t> expected(kDsaTopK);
    std::iota(expected.begin(), expected.end(), 0u);
    for (std::size_t count = kDsaTopK; count <= len; ++count) {
        if (count > kDsaTopK && !slot.append(key, count - 1, 1, 71 + count - kDsaTopK,
                [&](auto layer, auto token, Placement) {
                    if (layer == kLayers - 1) scores[token] = count == len ? 1.f : -1.f;
                    return true;
                }))
            throw std::runtime_error("single-row Delta retry rejected");
        if (count == len) {
            expected.pop_back();
            expected.insert(expected.begin(), len - 1);
        }
        // A retry whose prompt alone fits but whose output no longer
        // does must fail before touching any of the dirty tail rows.
        for (auto output : {std::size_t{1}, std::numeric_limits<std::size_t>::max()}) {
            try {
                slot.prefill(key, count, len - count, output, 1,
                    [](PrefillChunk, std::uint64_t) -> std::uint64_t {
                        throw std::runtime_error("oversized retry staged Delta");
                    },
                    [](auto, auto, Placement) -> bool {
                        throw std::runtime_error("oversized retry wrote KV");
                    });
                throw std::runtime_error("oversized split retry accepted");
            } catch (const std::out_of_range&) {}
        }
        // Between retries an asynchronous read of the last layer pins
        // the current selection, even after its first completion poll.
        if (count < len) {
            struct PollFailure {};
            unsigned polls = 0;
            slot.submit_read(key, [&](const KvSlot::Reader& active) {
                if (active.select(scores, count - 1) != expected)
                    throw std::runtime_error("in-flight selection included a dirty score");
            }, [&] {
                if (++polls == 2) throw PollFailure{};
                return polls == 3;
            }, kLayers - 1);
            if (slot.drain_read(key, kLayers - 1))
                throw std::runtime_error("pending split selection drained early");
            auto check_pinned = [&] {
                try {
                    slot.append(key, count, 1, 99, [](auto, auto, Placement) -> bool {
                        throw std::runtime_error("retry overwrote pinned scores");
                    });
                    throw std::runtime_error("retry entered a pinned slot");
                } catch (const std::logic_error&) {}
            };
            check_pinned();
            try {
                (void)slot.drain_read(key, kLayers - 1);
                throw std::runtime_error("split selection lost its completion error");
            } catch (const PollFailure&) {}
            // A failed poll must not turn the layer tag into a wildcard.
            // Neither a whole-stream completion nor any sibling can retry it.
            for (std::size_t other = 0; other < kLayers - 1; ++other) {
                try {
                    (void)slot.drain_read(key, other);
                    throw std::runtime_error("wrong layer consumed the split retry");
                } catch (const std::invalid_argument&) {}
            }
            try {
                (void)slot.drain_read(key);
                throw std::runtime_error("untagged poll consumed the split retry");
            } catch (const std::invalid_argument&) {}
            if (polls != 2) throw std::runtime_error("wrong layer polled split selection");
            check_pinned();
            // A delayed duplicate from the previous generation has the
            // same layer and identity. It must not consume the ready poll.
            try {
                (void)slot.drain_read(old, kLayers - 1);
                throw std::runtime_error("stale completion drained the new selection");
            } catch (const std::invalid_argument&) {}
            if (polls != 2 || slot.read(key).select(scores, count - 1) != expected)
                throw std::runtime_error("stale completion changed selected scores");
            check_pinned();
            if (!slot.drain_read(key, kLayers - 1) || polls != 3)
                throw std::runtime_error("ready split selection did not drain");
        }
        const auto view = slot.read(key);
        if (view.size() != count || view.delta() != 71 + count - kDsaTopK ||
            view.table().size() != pageCount(count) || view.select(scores, count - 1) != expected)
            throw std::runtime_error("split retry published stale scores or Delta");
    }
}

// One decode row evicts a different absolute position in each layer.
// Stage it through the very last layer before aborting. Retry must
// rewrite even the earlier layers before their new winners are visible.
void replay_layer_evictions() {
    using namespace kestrel;
    constexpr auto capacity = kDsaTopK + 1;
    constexpr std::array<std::uint32_t, kLayers> losers{0, 15, 16, 511, 512, 1023, 1024, 2047};
    KvSlot slot(capacity);
    const auto key = slot.reset({1, 0, 1, 1});
    std::vector<std::uint32_t> table(pageCount(capacity));
    std::iota(table.rbegin(), table.rend(), 0u);
    std::vector<std::uint8_t> pool(table.size() * kPageBytes);
    auto page = [&](std::size_t physical) {
        return std::span(pool).subspan(physical * kPageBytes, kPageBytes);
    };
    std::size_t stop = kLayers;
    std::size_t attempt = 0;
    auto write = [&](std::size_t layer, std::size_t token, Placement logical) {
        const auto tag = (token + attempt * capacity) * kLayers + layer;
        store_row(page(table.at(logical.page)), logical.page, layer, token, capacity, marker(tag));
        return layer != stop;
    };
    auto verify = [&](std::size_t count) {
        const auto reader = slot.read(key);
        if (reader.size() != count || reader.delta() != count ||
            reader.table().size() != pageCount(count))
            throw std::runtime_error("layer eviction exposed unpublished KV");
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            std::vector<float> scores(capacity, 0.f);
            scores[losers[layer]] = -1.f;
            scores.back() = 1.f;
            auto ids = reader.select(scores, count - 1);
            if (ids.size() != kDsaTopK ||
                (count == capacity ? ids.front() != kDsaTopK : ids.back() != losers[layer]))
                throw std::runtime_error("wrong layer-specific winner or loser");
            if (count == capacity) {
                // The new score has been published, but a replay of the
                // preceding query must still select the displaced row.
                scores.back() = std::numeric_limits<float>::quiet_NaN();
                try {
                    (void)reader.select(scores, count - 1);
                    throw std::runtime_error("invalid winning score survived the cutoff");
                } catch (const std::invalid_argument&) {}
                const auto prior = reader.select(scores, kDsaTopK - 1);
                if (prior.size() != kDsaTopK || prior.back() != losers[layer])
                    throw std::runtime_error("later score displaced a historical selection");
                for (std::size_t i = 0; i + 1 < prior.size(); ++i)
                    if (prior[i] != i + (i >= losers[layer]))
                        throw std::runtime_error("historical tie order changed after retry");
                scores.back() = 1.f;
                // Checking just the returned IDs would miss -Inf at the
                // evicted position. Reject it even if the winner is valid.
                scores[losers[layer]] = -std::numeric_limits<float>::infinity();
                try {
                    (void)reader.select(scores, count - 1);
                    throw std::runtime_error("invalid evicted score survived the cutoff");
                } catch (const std::invalid_argument&) {}
                scores[losers[layer]] = -1.f;
                if (reader.select(scores, count - 1) != ids)
                    throw std::runtime_error("historical query changed the current ranking");
            }
            std::sort(ids.begin(), ids.end());
            const auto rows = dsa_rows(layer, count, ids,
                                       std::span(table).first(reader.table().size()), table.size());
            for (std::size_t i = 0; i < kDsaTopK; ++i) {
                const auto token = i + (count == capacity && i >= losers[layer]);
                if (ids[i] != token || rows.at(i).page != table.at(token / kPageTokens))
                    throw std::runtime_error("wrong causal selection after layer retry");
                // load_row recomputes its own offsets. Check the actual
                // addresses supplied by dsa_rows before decoding the data.
                const auto lane = layer * kPageTokens + token % kPageTokens;
                for (std::size_t part = 0; part < kPartOffsets.size(); ++part)
                    if (rows[i].offsets[part] != kPartOffsets[part] + lane * kVecBytes[part])
                        throw std::runtime_error("selected FP8 plane pointed to a different lane");
                const auto row = load_row(page(rows[i].page), token / kPageTokens,
                                          layer, token, count);
                const auto expected = marker(token * kLayers + layer);
                if (row.k != expected.k || row.v != expected.v || row.dsa != expected.dsa)
                    throw std::runtime_error("stale selected FP8 row after layer retry");
            }
        }
    };
    if (!slot.append(key, 0, kDsaTopK, kDsaTopK, write))
        throw std::runtime_error("layer eviction prefill failed");
    // Successive rejections leave three different attempts on the same
    // physical row. Only a complete rewrite may publish it to readers.
    std::array<std::size_t, kLayers> staged_attempt{};
    for (auto last : {kLayers - 1, kLayers / 2, std::size_t{0}}) {
        stop = last;
        ++attempt;
        if (slot.append(key, kDsaTopK, 1, capacity, write))
            throw std::runtime_error("aborted layer eviction accepted");
        std::fill_n(staged_attempt.begin(), stop + 1, attempt);
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const auto staged = load_row(page(table.back()), kDsaTopK / kPageTokens,
                                         layer, kDsaTopK, capacity);
            const auto dirty = marker((kDsaTopK + staged_attempt[layer] * capacity) * kLayers + layer);
            if (staged.k != dirty.k || staged.v != dirty.v || staged.dsa != dirty.dsa)
                throw std::runtime_error("aborted decode staged the wrong FP8 layers");
        }
        verify(kDsaTopK);
    }
    stop = kLayers;
    attempt = 0;
    if (!slot.append(key, kDsaTopK, 1, capacity, write))
        throw std::runtime_error("layer eviction retry rejected");
    verify(capacity);
}

// Reuse the last page of a 2,049-token prompt plus its reserved decode
// row. The old scores beat every new score until each rewrite completes.
void replay_reset_boundary() {
    using namespace kestrel;
    constexpr auto prompt = kDsaTopK + 1, capacity = prompt + 1;
    KvSlot slot(capacity);
    auto key = slot.reset({1, 0, 1, 1});
    std::vector<float> scores(capacity);
    std::vector<std::uint8_t> page(kPageBytes);
    bool old = true, interrupt = false;
    auto finish = [](PrefillChunk c, std::uint64_t delta) { return delta + c.count; };
    auto write = [&](std::size_t layer, std::size_t token, Placement p) {
        if (token >= kDsaTopK) {
            const auto value = token * kLayers + layer + (old ? 0 : interrupt ? 2 : 1);
            store_row(page, p.page, layer, token, capacity, marker(value));
            if (interrupt && layer == kLayers / 2) return false;
        }
        if (layer == kLayers - 1)
            scores[token] = old ? float(token + 1) : -float(token);
        return true;
    };
    if (!slot.prefill(key, 0, prompt, 1, 7, finish, write) ||
        !slot.append(key, prompt, 1, capacity, write) ||
        slot.read(key).select(scores, prompt).front() != prompt)
        throw std::runtime_error("old decode winner missing");
    const auto previous = key;
    key = slot.reset(key.identity);
    old = false;
    interrupt = true;
    if (slot.prefill(key, 0, prompt, 1, 11, finish, write))
        throw std::runtime_error("interrupted reset published its final page");
    std::vector<std::uint32_t> order(kDsaTopK);
    std::iota(order.begin(), order.end(), 0u);
    auto verify = [&](std::size_t count) {
        const auto reader = slot.read(key);
        if (reader.size() != count || reader.delta() != count ||
            reader.table().size() != pageCount(count) || reader.select(scores, count - 1) != order)
            throw std::runtime_error("old prefix score leaked across reset");
        if (count > kDsaTopK) {
            // Every score is required even when the visible tail loses.
            // Rewinding to the exact supplied width must still work.
            for (auto width = kDsaTopK; width < count; ++width) {
                const auto partial = std::span(scores).first(width);
                try {
                    (void)reader.select(partial, count - 1);
                    throw std::runtime_error("truncated losing scores accepted after reset");
                } catch (const std::out_of_range&) {}
                if (reader.select(partial, width - 1) != order ||
                    reader.select(std::span(scores).first(count), count - 1) != order)
                    throw std::runtime_error("missing scores changed retry ranking");
            }
        }
        if (count < capacity) {
            if (scores[count] != float(count + 1)) throw std::runtime_error("missing stale score");
            try {
                (void)reader.select(scores, count);
                throw std::runtime_error("old score visible beyond committed length");
            } catch (const std::out_of_range&) {}
        }
        // Both rewritten rows now fall outside the top 2,048. Inspect
        // the backing data too so an unchanged ranking cannot hide them.
        for (auto token = kDsaTopK; token < count; ++token) {
            for (std::size_t layer = 0; layer < kLayers; ++layer) {
                const auto row = load_row(page, reader.row(layer, token).page, layer, token, count);
                const auto expected = marker(token * kLayers + layer + 1);
                if (row.k != expected.k || row.v != expected.v || row.dsa != expected.dsa)
                    throw std::runtime_error("stale reset page after boundary retry");
            }
        }
    };
    verify(kDsaTopK);
    interrupt = false;
    // A delayed retry from the old sequence has the same identity,
    // starting position and capacity as the live request. It must not
    // touch the shared page, even after the new prompt has committed.
    auto reject_old = [&](std::size_t count) {
        const auto saved = page;
        try {
            (void)slot.append(previous, count, 1, count + 1, write);
            throw std::runtime_error("delayed append survived reset");
        } catch (const std::invalid_argument&) {}
        if (page != saved) throw std::runtime_error("stale append rewrote reset page");
        verify(count);
    };
    reject_old(kDsaTopK);
    if (!slot.prefill(key, kDsaTopK, 1, 1, 1, finish, write))
        throw std::runtime_error("reset prefill retry rejected");
    verify(prompt);
    reject_old(prompt);
    interrupt = true;
    if (slot.append(key, prompt, 1, capacity, write))
        throw std::runtime_error("cancelled decode survived reset");
    verify(prompt);
    reject_old(prompt);
    interrupt = false;
    // The prompt's last row and the cancelled decode share a page.
    // A partial attention launch may still be reading that page even
    // when submission throws. Pin it until the completion reports ready.
    const auto saved = page;
    struct LaunchFailure {};
    unsigned polls = 0;
    // The completion owns the only remaining copy of the selection
    // buffer after submission unwinds. Its lifetime ends at drain, not
    // at the next reset of the (longer-lived) backing page.
    auto pending = std::make_shared<std::vector<std::uint32_t>>();
    std::weak_ptr<std::vector<std::uint32_t>> scratch = pending;
    try {
        slot.submit_read(key, [&](const KvSlot::Reader& active) {
            const auto selected = scratch.lock();
            if (!selected) throw std::runtime_error("missing launch scratch");
            *selected = active.select(scores, prompt - 1);
            if (active.size() != prompt || *selected != order)
                throw std::runtime_error("partial launch saw the cancelled decode");
            throw LaunchFailure{};
        }, [&, held = std::move(pending)] {
            if (*held != order) throw std::runtime_error("pending selection changed");
            return ++polls == 2;
        }, kLayers / 2);
        throw std::runtime_error("partial launch failure lost");
    } catch (const LaunchFailure&) {}
    if (scratch.expired() || slot.drain_read(key, kLayers / 2) || scratch.expired())
        throw std::runtime_error("cancelled page drained before completion");
    try {
        (void)slot.append(key, prompt, 1, capacity, write);
        throw std::runtime_error("decode overwrote the pending shared page");
    } catch (const std::logic_error&) {}
    try {
        (void)slot.reset(key.identity);
        throw std::runtime_error("reset retired the pending shared page");
    } catch (const std::logic_error&) {}
    if (page != saved || polls != 1)
        throw std::runtime_error("blocked retry changed the pending page or completion");
    verify(prompt);
    if (!slot.drain_read(key, kLayers / 2) || polls != 2 || !scratch.expired())
        throw std::runtime_error("partial launch completion lost");
    // Now that the stream is idle, only the generation prevents a late
    // submission from pinning this same page on behalf of the old prompt.
    try {
        slot.submit_read(previous, [](const auto&) {
            throw std::runtime_error("old launch read the new prompt");
        }, []() -> bool {
            throw std::runtime_error("old completion replaced the live poll");
        }, kLayers / 2);
        throw std::runtime_error("stale launch accepted after drain");
    } catch (const std::invalid_argument&) {}
    slot.submit_read(key, [&](const KvSlot::Reader& active) {
        if (active.delta() != prompt || active.select(scores, prompt - 1) != order)
            throw std::runtime_error("replacement launch lost the committed prefix");
    }, [&] { return ++polls == 3; }, kLayers / 2);
    if (!slot.drain_read(key, kLayers / 2) || polls != 3 || page != saved)
        throw std::runtime_error("old submission disturbed the replacement launch");
    if (!slot.append(key, prompt, 1, capacity, write))
        throw std::runtime_error("reset decode rejected");
    verify(capacity);
}
}

int main(int argc, char** argv) {
    using namespace std;
    if (argc != 1) {
        if (argc != 2 || string_view(argv[1]) != "--local-pair") {
            cerr << "usage: " << argv[0] << " [--local-pair]\n";
            return 2;
        }
        try {
            // The final singleton replaces the last retained FP64 winner.
            replay_precision_pair(3073, 2047, true);
            return 0;
        } catch (const bench::IndexRankMismatch& e) {
            cerr << e.diagnostic() << '\n';
        } catch (const exception& e) {
            cerr << e.what() << '\n';
        }
        return 1;
    }
    bool ok = true;
    auto fail = [&](const char* msg) { cout << "FAIL: " << msg << '\n'; ok = false; };

    replay_shared_page();
    replay_query_features();
    replay_precision_pair(45, 25);
    replay_precision_pair(1025, 1023);
    replay_precision_pair(3073, 2047);
    replay_missing_rank();
    replay_wide_positions();
    for (size_t retained : {0u, 1u, 7u, 14u}) {
        replay_relocated_retry(retained);
        if (retained) replay_relocated_retry(retained, true);
    }
    replay_shrunk_tail();
    replay_pool_return();
    replay_split_delta();
    replay_layer_evictions();
    replay_reset_boundary();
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

        // Back the rows of the independent ranking, not those returned by
        // the selector. Poison each interrupted marker before retrying.
        vector<bool> needed(len);
        for (auto token : want) needed[token] = true;
        const size_t resume = len - kestrel::kPageTokens;
        const array<size_t, 3> probes{0, resume / 2, resume - 1};
        for (auto token : probes) needed[token] = true;
        unordered_map<size_t, vector<uint8_t>> sparse;
        kestrel::KvSlot slot(len);
        const auto key = slot.reset({1, 0, 1, 1});
        size_t writes = 0;
        auto fill = [&](size_t first, size_t output, size_t stop, size_t chunk) {
            return slot.prefill(key, first, len - first, output, chunk,
                [](kestrel::PrefillChunk chunk, uint64_t delta) { return delta + chunk.count; },
                [&](size_t layer, size_t token, kestrel::Placement p) {
                    ++writes;
                    if (layer != 7 || !needed[token]) return true;
                    auto& page = sparse[table.at(p.page)];
                    page.resize(kestrel::kPageBytes);
                    const bool abort = token == stop;
                    kestrel::store_row(page, p.page, layer, token, len, marker(abort ? len : token));
                    return !abort;
                });
        };
        // All three stops are ranked. Retry the first and middle pages
        // with a different chunk limit and verify the same complete ranking.
        if (fill(0, 0, 0, 1)) fail("first page not cancelled");
        {
            auto view = slot.read(key);
            if (view.size() || view.delta() || !view.table().empty())
                fail("first cancelled row exposed");
        }
        if (fill(0, 0, mid, 7)) fail("middle page not cancelled");
        {
            auto view = slot.read(key);
            if (view.size() != mid || view.delta() != mid || view.table().size() != pages / 2 ||
                view.select(scores, mid - 1) != kestrel::select_dsa_positions(scores, mid - 1))
                fail("middle cancellation changed published history");
        }
        if (fill(mid, 0, len - 1, kestrel::kPageTokens)) fail("interrupted final page committed");
        auto prefix_ranking = [&] {
            auto view = slot.read(key);
            if (view.size() != resume || view.delta() != resume || view.table().size() != pages - 1)
                fail("uncommitted page or Delta exposed");
            for (size_t i = 0; i < view.table().size(); ++i)
                if (view.table()[i] != i) fail("committed slot mapping changed");
            return view.select(scores, resume - 1);
        };
        const auto ranking = prefix_ranking();
        if (ranking != kestrel::select_dsa_positions(scores, resume - 1))
            fail("interrupted history changed");
        {
            const auto snapshot = sparse;
            const auto before = writes;
            try {
                (void)fill(resume, 1, len, 7); // final page fits, reserved output does not
                fail("over-budget prefill accepted");
            } catch (const out_of_range&) {
                if (writes != before || sparse != snapshot || prefix_ranking() != ranking)
                    fail("rejected prefill changed KV or ranking");
            }
            // The published middle and tail are not top-k winners. Check
            // their decoded planes too, before a successful retry can mask
            // damage or expose the poisoned final page.
            auto prefix = slot.read(key);
            for (auto token : probes) {
                const auto p = prefix.row(7, token);
                const auto physical = table.at(prefix.table()[p.page]);
                const auto data = kestrel::load_row(sparse.at(physical), p.page, 7, token, prefix.size());
                const auto expected = marker(token);
                if (data.k != expected.k || data.v != expected.v || data.dsa != expected.dsa)
                    fail("rejected prefill corrupted a committed FP8 row");
            }
            try {
                (void)prefix.row(7, resume);
                fail("rejected prefill exposed the aborted page");
            } catch (const out_of_range&) {}
        }
        // Two partial rows through layer 7 plus the full retried final page.
        if (!fill(resume, 0, len, 7) ||
            writes != (len + kestrel::kPageTokens) * kestrel::kLayers + 2 * 8)
            fail("final page not fully replayed");
        auto view = slot.read(key);
        if (view.size() != len || view.delta() != len || view.table().size() != pages ||
            view.select(scores, len - 1) != want)
            fail("resumed history changed");
        // Even inside the last committed page, validation follows the
        // causal query, not the end of the page or the top-k cutoff.
        auto corrupt = scores;
        for (const auto pos : {resume, resume + kestrel::kPageTokens / 2, len - 1}) {
            const auto prior = view.select(scores, pos - 1);
            using limits = numeric_limits<float>;
            for (float bad : {limits::quiet_NaN(), limits::infinity(), -limits::infinity()}) {
                corrupt[pos] = bad;
                if (view.select(corrupt, pos - 1) != prior)
                    fail("future nonfinite score changed the ranked prefix");
                for (auto query : {pos, len - 1}) {
                    try {
                        (void)view.select(corrupt, query);
                        fail("visible nonfinite score accepted on the last page");
                    } catch (const invalid_argument&) {}
                    if (pos == len - 1) break;
                }
                // Rewind on the same reader, leaving the invalid score
                // in place. Even the winner on the middle page must
                // disappear when the causal query crosses that page.
                if (view.select(corrupt, pos - 1) != prior ||
                    view.select(corrupt, mid - 1) != kestrel::select_dsa_positions(scores, mid - 1) ||
                    view.select(corrupt, pos - 1) != prior)
                    fail("rejected final score poisoned a rewound prefix");
            }
            corrupt[pos] = scores[pos];
            if (view.select(corrupt, len - 1) != want)
                fail("repaired final page lost the original ranking");
        }
        // Recompute from an empty slot one token at a time. Only encode
        // the three cancelled rows, using a separate scratch page. Compare
        // as soon as each is visible, before the next probe can be ranked.
        kestrel::KvSlot recomputed(len);
        const auto fresh_key = recomputed.reset(key.identity);
        vector<uint8_t> scratch(kestrel::kPageBytes);
        for (size_t token = 0; token < len; ++token) {
            const bool probe = token == 0 || token == mid || token == len - 1;
            if (!recomputed.append(fresh_key, token, 1, token + 1,
                    [&](size_t layer, size_t t, kestrel::Placement p) {
                        if (probe && layer == 7)
                            kestrel::store_row(scratch, p.page, layer, t, len, marker(t));
                        return true;
                    }))
                fail("sequential recomputation rejected");
            if (!probe && token < resume) continue;
            auto fresh = recomputed.read(fresh_key);
            // The retried final page committed in chunks of 7, 7, 2.
            // Compare all entries, including unranked pages, after each
            // single-row publication. A shared last page grants no access
            // to its still-unwritten suffix.
            if (token >= resume) {
                const auto one = fresh.table(), batched = view.table();
                if (fresh.size() != token + 1 || fresh.delta() != token + 1 ||
                    !equal(one.begin(), one.end(), batched.begin(), batched.end()))
                    fail("final page table or Delta diverged on sequential commit");
                if (token + 1 < len) {
                    try {
                        (void)fresh.row(7, token + 1);
                        fail("sequential commit exposed the next row on the final page");
                    } catch (const out_of_range&) {}
                }
            }
            if (!probe) continue;
            const auto rank = fresh.select(scores, token);
            if (fresh.size() != token + 1 || fresh.delta() != token + 1 ||
                rank != view.select(scores, token) ||
                rank.at(token == 0 ? 0 : token == mid ? 1 : 2) != token)
                fail("retained prefix differs from sequential recomputation");
            const auto p = fresh.row(7, token);
            const auto page = table.at(view.table()[p.page]);
            const auto a = kestrel::load_row(scratch, p.page, 7, token, fresh.size());
            const auto b = kestrel::load_row(sparse.at(page), p.page, 7, token, view.size());
            if (a.k != b.k || a.v != b.v || a.dsa != b.dsa)
                fail("retried FP8 row differs from sequential recomputation");
        }
        replay_cutoff(len, table);
        replay_sparse(view, table);
        for (size_t lanes : {1u, 8u, 15u}) {
            const auto capacity = resume + lanes;
            replay_tail_failure(capacity);
            replay_shorter_reservation(capacity);
            kestrel::KvSlot short_pool(capacity);
            const auto id = short_pool.reset(key.identity);
            if (!short_pool.prefill(id, 0, capacity, 0, 7,
                    [](kestrel::PrefillChunk c, uint64_t d) { return d + c.count; },
                    [](auto, auto, auto) { return true; }))
                fail("partial final page rejected");
            auto tail = short_pool.read(id);
            if (tail.size() != capacity || tail.delta() != capacity || tail.table().size() != pages)
                fail("partial final page published the wrong length");
            replay_sparse(tail, table);
            try {
                (void)tail.row(5, capacity);
                fail("unused lane in partial final page exposed");
            } catch (const out_of_range&) {}
        }
        // Leave exactly one place for the last lane and its neighbour
        // across a page boundary. Either sign of zero must win by age.
        vector<float> tied(len, -1.f);
        fill_n(tied.begin(), kestrel::kDsaTopK - 1, 1.f);
        vector<uint32_t> tie_order(kestrel::kDsaTopK);
        iota(tie_order.begin(), tie_order.end(), 0u);
        for (float first : {-0.f, 0.f}) {
            tied[resume - 1] = first;
            for (float second : {-first, numeric_limits<float>::min(),
                                 -numeric_limits<float>::min()}) {
                tied[resume] = second;
                tie_order.back() = static_cast<uint32_t>(second > first ? resume : resume - 1);
                if (view.select(tied, resume) != tie_order || view.select(tied, len - 1) != tie_order)
                    fail("signed-zero cutoff selected the wrong page");
            }
        }
        // Reserve the last position of the penultimate page and all of
        // the final page for decode. Reserved rows must stay unpublished.
        const size_t output = kestrel::kPageTokens + 1;
        const size_t prompt = len - output;
        kestrel::KvSlot split(len);
        const auto split_key = split.reset(key.identity);
        // Keep layer 7 for the original prefill. Layer 6 in the same
        // shuffled pool backs all potential winners of the decode replay.
        auto stage = [&](size_t token, kestrel::Placement p, size_t value) {
            auto& page = sparse[table.at(p.page)];
            page.resize(kestrel::kPageBytes);
            kestrel::store_row(page, p.page, 6, token, len, marker(value));
        };
        auto matches = [&](kestrel::Placement physical, size_t token, size_t value, size_t size) {
            const auto logical = view.row(6, token);
            const auto data = kestrel::load_row(sparse.at(physical.page), logical.page, 6, token, size);
            const auto ref = marker(value);
            return physical.page == table[logical.page] && physical.offsets == logical.offsets &&
                   data.k == ref.k && data.v == ref.v && data.dsa == ref.dsa;
        };
        size_t written = 0;
        auto write = [&](size_t layer, size_t token, kestrel::Placement p) {
            if (token != written / kestrel::kLayers || layer != written % kestrel::kLayers ||
                p.page != token / kestrel::kPageTokens)
                fail("prompt/decode position changed");
            if (layer == 6 && (token < kestrel::kDsaTopK || token >= prompt))
                stage(token, p, token);
            ++written;
            return true;
        };
        if (!split.prefill(split_key, 0, prompt, output, 11,
                           [](kestrel::PrefillChunk c, uint64_t d) { return d + c.count; }, write))
            fail("cross-page reservation rejected");
        {
            auto prefix = split.read(split_key);
            if (written != prompt * kestrel::kLayers || prefix.size() != prompt ||
                prefix.delta() != prompt || prefix.table().size() != pages - 1 ||
                prefix.select(scores, prompt - 1) != view.select(scores, prompt - 1))
                fail("reserved decode rows exposed");
        }
        // Force a different winner on every decode step. The full prefill
        // already carries all future winners, including those on a new page.
        vector<float> rising(len, 0.f);
        for (size_t token = prompt; token < len; ++token)
            rising[token] = float(token - prompt + 1);
        for (size_t token = prompt; token < len; ++token) {
            // Keep the boundary cancellations, then alternate cancellation
            // and a last-layer exception inside the final page.
            {
                const float old = scores[token];
                const bool throws = token > resume && token != len - 1 && (token - resume) % 2;
                struct DecodeFailure {};
                try {
                    const bool committed = split.append(split_key, token, 1, token + 1,
                        [&](size_t layer, size_t pos, kestrel::Placement p) {
                            scores.at(pos) = 100.f;
                            if (layer == 6) stage(pos, p, len);
                            if (throws && layer == kestrel::kLayers - 1) throw DecodeFailure{};
                            return throws || layer != 6;
                        });
                    if (committed || throws) fail("failed decode returned the wrong status");
                } catch (const DecodeFailure&) {
                    if (!throws) fail("unexpected decode exception");
                }
                auto pending = split.read(split_key);
                if (pending.size() != token || pending.delta() != token ||
                    pending.table().size() != kestrel::pageCount(token) ||
                    pending.select(scores, token - 1) != view.select(scores, token - 1))
                    fail("decode cancellation changed history");
                try {
                    (void)pending.select(scores, token);
                    fail("uncommitted decode score visible");
                } catch (const out_of_range&) {}
                scores[token] = old;
            }
            if (!split.append(split_key, token, 1, token + 1, write))
                fail("reserved decode append rejected");
            auto step = split.read(split_key);
            if (step.delta() != token + 1 || step.select(scores, token) != view.select(scores, token))
                fail("per-step ranked history mismatch");
            const auto ranks = step.select(rising, token);
            if (ranks.size() != kestrel::kDsaTopK || ranks != view.select(rising, token))
                fail("decode and chunked prefill disagree on rising scores");
            const auto rows = kestrel::dsa_rows(7, step.size(), ranks, step.table(), pages);
            const auto mapped = kestrel::dsa_rows(6, step.size(), ranks,
                span(table).first(step.table().size()), pages);
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto winners = token - prompt + 1;
                const auto expected = i < winners ? token - i : i - winners;
                const auto row = view.row(7, expected);
                if (ranks[i] != expected || rows[i].page != row.page ||
                    rows[i].offsets != row.offsets) {
                    fail("decode evicted the wrong ranked row or read the wrong page");
                    break;
                }
                if (!matches(mapped.at(i), expected, expected, step.size())) {
                    fail("shuffled decode FP8 row differs after retry");
                    break;
                }
            }
        }
        {
            auto decoded = split.read(split_key);
            if (written != len * kestrel::kLayers || decoded.delta() != len ||
                decoded.table().size() != pages || decoded.select(scores, len - 1) != want)
                fail("decode ranking differs from resumed prefill");
        }
        // Reuse the full slot for a shorter prompt with a different winner.
        // The former middle and final pages still carry higher scores.
        const auto next = split.reset(split_key.identity);
        try {
            (void)split.read(split_key);
            fail("previous generation still readable");
        } catch (const invalid_argument&) {}
        constexpr size_t shorter = kestrel::kDsaTopK + 1;
        auto reused = scores;
        if (!split.prefill(next, 0, shorter, 1, 5,
                [](kestrel::PrefillChunk c, uint64_t delta) { return delta + c.count; },
                [&](size_t layer, size_t token, kestrel::Placement p) {
                    // Change all three scales and shift the nonzero DSA lane
                    // to expose stale codes as well as stale scales.
                    if (layer == 6) stage(token, p, len + 1 + token);
                    if (layer == 7) reused.at(token) = token == shorter - 1 ? 0.5f : -1.f;
                    return true;
                }))
            fail("shorter prompt rejected after reset");
        vector<uint32_t> reset_order(kestrel::kDsaTopK);
        reset_order[0] = shorter - 1;
        iota(reset_order.begin() + 1, reset_order.end(), 0u);
        auto verify_reset = [&](size_t size, const vector<uint32_t>& order) {
            auto fresh = split.read(next);
            const auto ranks = fresh.select(reused, size - 1);
            if (fresh.size() != size || fresh.delta() != size ||
                fresh.table().size() != kestrel::pageCount(size) ||
                ranks != order || fresh.select(reused, shorter - 1) != reset_order)
                fail("long prompt leaked into the next ranking");
            const auto rows = kestrel::dsa_rows(6, size, ranks,
                span(table).first(fresh.table().size()), pages);
            for (size_t rank = 0; rank < order.size(); ++rank) {
                const auto pos = order[rank];
                if (!matches(rows.at(rank), pos, len + 1 + pos, size)) {
                    fail("stale FP8 row after resetting the decode pool");
                    break;
                }
            }
        };
        verify_reset(shorter, reset_order);
        // Grow back across the former middle and final winners. The last
        // score stays dirty until decode consumes the single reserved row.
        size_t extended = 0;
        auto extend = [&](size_t layer, size_t token, kestrel::Placement p) {
            ++extended;
            if (layer == 6 && (token == mid + 1 || token >= len - 2))
                stage(token, p, len + 1 + token);
            if (layer == 7) {
                float score = -1.f;
                if (token == mid + 1) score = 1.f;
                if (token == len - 2) score = 2.f;
                if (token == len - 1) score = 3.f;
                reused.at(token) = score;
            }
            return true;
        };
        if (!split.prefill(next, shorter, len - shorter - 1, 1, 13,
                [](kestrel::PrefillChunk c, uint64_t delta) { return delta + c.count; }, extend))
            fail("regrowth rejected after reset");
        vector<uint32_t> grown{static_cast<uint32_t>(len - 2), mid + 1};
        grown.insert(grown.end(), reset_order.begin(), reset_order.end() - 2);
        verify_reset(len - 1, grown);
        try {
            (void)split.append(next, len - 1, 2, len + 1, extend);
            fail("over-budget decode accepted after regrowth");
        } catch (const out_of_range&) {}
        if (reused.back() != 1.f || extended != (len - shorter - 1) * kestrel::kLayers)
            fail("rejected decode overwrote the reserved row");
        verify_reset(len - 1, grown);
        if (!split.append(next, len - 1, 1, len, extend))
            fail("last reserved decode rejected after regrowth");
        grown.pop_back();
        grown.insert(grown.begin(), static_cast<uint32_t>(len - 1));
        verify_reset(len, grown);
        // Relocate the same encoded pages without rewriting any rows.
        // In particular, the last winner now lives on physical page zero.
        vector<span<const uint8_t>> forward(pages);
        for (const auto token : want) {
            const auto logical = token / kestrel::kPageTokens;
            forward[logical] = sparse.at(table[logical]);
        }
        const vector<span<const uint8_t>> backward(forward.rbegin(), forward.rend());
        const vector<uint32_t> reversed(view.table().rbegin(), view.table().rend());
        const auto direct = kestrel::dsa_rows(7, len, selected, view.table(), pages);
        const auto reverse = kestrel::dsa_rows(7, len, selected, reversed, pages);
        if (direct.size() != want.size() || reverse.size() != want.size())
            fail("page relocation changed rank count");
        for (size_t rank = 0; order_ok && map_ok && rank < want.size(); ++rank) {
            const auto token = selected[rank];
            const auto logical = kestrel::locate(7, token, len);
            const auto& physical = placements[rank];
            if (physical.offsets != logical.offsets) fail("FP8 plane offsets");
            const auto row = kestrel::load_row(sparse.at(physical.page), logical.page, 7, token, len);
            const auto expected = marker(want[rank]);
            if (row.k != expected.k || row.v != expected.v || row.dsa != expected.dsa)
                fail("ranked FP8 retrieval after page retry");
            const auto& a = direct.at(rank);
            const auto& b = reverse.at(rank);
            if (a.page != logical.page || b.page != pages - 1 - logical.page ||
                a.offsets != logical.offsets || b.offsets != logical.offsets ||
                forward.at(a.page).data() != sparse.at(physical.page).data() ||
                backward.at(b.page).data() != sparse.at(physical.page).data())
                fail("page relocation changed the selected FP8 row");
        }

        // Exchange just the two middle pages, then undo it. The unranked
        // probe before mid must move too. First and last stay in place.
        const array<uint32_t, 4> check{0, mid, static_cast<uint32_t>(probes[1]),
                                       static_cast<uint32_t>(len - 1)};
        const auto left = pages / 2 - 1, right = pages / 2;
        forward[left] = sparse.at(table[left]);
        vector<uint32_t> relocated(view.table().begin(), view.table().end());
        for (bool moved : {true, false}) {
            swap(relocated[left], relocated[right]);
            swap(forward[left], forward[right]);
            const auto rows = kestrel::dsa_rows(7, len, check, relocated, pages);
            for (size_t i = 0; i < check.size(); ++i) {
                const auto pos = check[i];
                const size_t logical = pos / kestrel::kPageTokens;
                const size_t target = moved && i == 1 ? left : moved && i == 2 ? right : logical;
                const auto& p = rows.at(i);
                if (p.page != target || p.offsets != kestrel::locate(7, pos, len).offsets)
                    fail("middle page swap changed a selected address");
                const auto row = kestrel::load_row(forward.at(p.page), logical, 7, pos, len);
                const auto expected = marker(pos);
                if (row.k != expected.k || row.v != expected.v || row.dsa != expected.dsa)
                    fail("middle page swap lost a selected FP8 row");
            }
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

        // A damaged page is invisible until one of its rows wins a slot.
        // The same query and table must work again once that winner is evicted.
        bad_table = table;
        // The in-range alias collides with token 15 only when the final
        // token also wins. Both use the last lane of their logical page.
        for (auto damaged : {static_cast<uint32_t>(pages), table.front()}) {
            bad_table.back() = damaged;
            scores.back() = 0.f;
            const auto cutoff = view.select(scores, len - 1);
            if (cutoff.back() != kestrel::kDsaTopK - 2 ||
                kestrel::dsa_rows(7, len, cutoff, bad_table, pages).size() != cutoff.size())
                fail("unused physical page affected cutoff");
            scores.back() = 1.f;
            const auto admitted = view.select(scores, len - 1);
            if (admitted != want) fail("physical page collision needs both winners");
            try {
                (void)kestrel::dsa_rows(7, len, admitted, bad_table, pages);
                fail("newly selected invalid physical page accepted");
            } catch (const invalid_argument&) {}
            scores.back() = 0.f;
            const auto replay = view.select(scores, len - 1);
            const auto restored = kestrel::dsa_rows(7, len, replay, bad_table, pages);
            if (replay != cutoff || restored.back().page != table[cutoff.back() / kestrel::kPageTokens])
                fail("evicted physical page changed cutoff");
        }
    }

    cout << (ok ? "PASS\n" : "FAILED\n");
    return ok ? 0 : 1;
}
