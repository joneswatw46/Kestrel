#include "kv_page_codec.hpp"
#include "kv_slot.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace kestrel;

void check(bool ok) {
    if (!ok) throw std::runtime_error("paged prefill replay mismatch");
}

// Each position has an exact FP32 scale and one nonzero FP8 code per
// plane. Reading every lane detects stale partial writes after cancellation.
KvRow fixture(std::size_t layer, std::size_t token) {
    KvRow row;
    const float peak = 448.f * float(1 + token * kLayers + layer);
    row.k[token % 256] = peak;
    row.v[255 - layer] = -peak / 2;
    row.dsa[(token + layer) % 128] = peak / 4;
    return row;
}
} // namespace

int main() {
    constexpr std::size_t prompt = 2049, capacity = prompt + 1;
    KvSlot slot(capacity);
    auto key = slot.reset({1, 0, 1, 1});
    std::vector<std::uint8_t> bytes(totalPageBytes(capacity), 0xa5);
    auto page = [&](std::size_t n) {
        return std::span(bytes).subspan(n * kPageBytes, kPageBytes);
    };
    auto finish = [](PrefillChunk chunk, std::uint64_t previous) {
        check(chunk.position == previous);
        return previous + chunk.count;
    };
    // Use the single nonzero DSA lane in layer zero as a synthetic score.
    // The uninterrupted run commits whole pages and never reads encoded data.
    KvSlot baseline(capacity);
    auto reference_key = baseline.reset(key.identity);
    std::vector<float> reference(prompt);
    check(baseline.prefill(reference_key, 0, prompt, 1, kPageTokens, finish,
        [&](std::size_t layer, std::size_t token, Placement) {
            if (layer == 0) reference[token] = fixture(0, token).dsa[token % 128];
            return true;
        }));
    auto uninterrupted = baseline.read(reference_key);
    std::vector<float> scores(prompt);
    auto fill = [&](std::size_t first, std::size_t end, bool interrupt) {
        return slot.prefill(key, first, end - first, 1, 7, finish,
            [&](std::size_t layer, std::size_t token, Placement p) {
                auto row = fixture(layer, token);
                if (interrupt && token == 2048) {
                    row.k.fill(-448);
                    row.dsa.fill(-448);
                }
                store_row(page(p.page), p.page, layer, token, capacity, row);
                if (layer == 0)
                    scores[token] = load_row(page(p.page), p.page, layer, token, capacity)
                                        .dsa[token % 128];
                return !(interrupt && token == 2048 && layer == 6);
            });
    };
    // First run a different sequence with the same identity and length,
    // using all the same physical pages. Its inverse scores select the
    // earliest 2048 tokens. Reset must hide them before the first rewrite.
    const auto old = key;
    check(slot.prefill(old, 0, prompt, 1, 13, finish,
        [&](std::size_t layer, std::size_t token, Placement p) {
            const auto source = 2 * prompt - token;
            store_row(page(p.page), p.page, layer, token, capacity, fixture(layer, source));
            if (layer == 0)
                scores[token] = load_row(page(p.page), p.page, layer, token, capacity)
                                    .dsa[source % 128];
            return true;
        }));
    {
        auto selected = slot.read(old).select(scores, prompt - 1);
        check(selected.size() == kDsaTopK);
        for (std::size_t i = 0; i < selected.size(); ++i) check(selected[i] == i);
    }
    key = slot.reset(old.identity);
    check(!slot.read(key).size() && !slot.read(key).delta());
    try {
        (void)slot.read(old);
        check(false);
    } catch (const std::invalid_argument&) {}
    // Fail twice before publishing the first page, then exercise the same
    // request through the writer and Delta failures on its final page.
    // The shorter second attempt leaves the first attempt's tail intact.
    for (std::size_t count : {kPageTokens, std::size_t{3}}) {
        std::size_t writes = 0;
        check(!slot.prefill(key, 0, prompt, 1, count,
            [](PrefillChunk, std::uint64_t) -> std::uint64_t {
                throw std::runtime_error("Delta ran after first chunk cancellation");
            },
            [&](std::size_t layer, std::size_t token, Placement p) {
                check(token == writes / kLayers && layer == writes % kLayers);
                store_row(page(p.page), p.page, layer, token, capacity,
                          fixture(layer, token + count));
                scores[token] = std::numeric_limits<float>::quiet_NaN();
                return ++writes != count * kLayers;
            }));
        auto empty = slot.read(key);
        check(writes == count * kLayers && !empty.size() && !empty.delta() && empty.table().empty());
        try {
            (void)empty.select(reference, 0);
            check(false);
        } catch (const std::out_of_range&) {}
    }
    // A writer can throw after staging a whole chunk inside a published
    // page. Retry with a different split, overwriting all three FP8 planes
    // and the nonfinite scores before the affected rows enter the ranking.
    constexpr std::size_t start = 2039, dirty = 6;
    check(fill(0, start, false));
    struct WriteFailure {};
    try {
        (void)slot.prefill(key, start, prompt - start, 1, dirty, finish,
            [&](std::size_t layer, std::size_t token, Placement p) {
                const auto poison = fixture(layer, token + 1);
                store_row(page(p.page), p.page, layer, token, capacity, poison);
                scores[token] = std::numeric_limits<float>::quiet_NaN();
                if (token == start + dirty - 1 && layer == kLayers - 1)
                    throw WriteFailure{};
                return true;
            });
        check(false);
    } catch (const WriteFailure&) {}
    {
        auto prefix = slot.read(key);
        check(prefix.size() == start && prefix.delta() == start);
        check(prefix.select(scores, start - 1) == uninterrupted.select(reference, start - 1));
        try {
            (void)prefix.row(0, start);
            check(false);
        } catch (const std::out_of_range&) {}
    }
    // Stop one row before the page and ranking boundary. The next row
    // shares a physical page but must not be selectable until it commits.
    check(fill(start, 2047, false));
    {
        auto prefix = slot.read(key);
        check(prefix.size() == 2047 && prefix.delta() == 2047 && prefix.table().size() == 128);
        check(prefix.select(scores, 2046) == uninterrupted.select(reference, 2046));
        try {
            (void)prefix.select(reference, 2047);
            check(false);
        } catch (const std::out_of_range&) {}
    }
    check(!fill(2047, prompt, true));
    {
        auto prefix = slot.read(key);
        check(prefix.size() == 2048 && prefix.delta() == 2048);
        check(prefix.table().size() == 128);
        check(scores.back() == -448);
        // The unpublished page was reused from the inverted request.
        // Layers 0..6 were staged, but layer 7 must still be the old row.
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const auto row = load_row(page(128), 128, layer, 2048, capacity);
            auto expected = fixture(layer, layer == 7 ? 2 * prompt - 2048 : 2048);
            if (layer < 7) {
                expected.k.fill(-448);
                expected.dsa.fill(-448);
            }
            check(row.k == expected.k && row.v == expected.v && row.dsa == expected.dsa);
            try {
                (void)prefix.row(layer, 2048);
                check(false);
            } catch (const std::out_of_range&) {}
        }
        check(prefix.select(scores, 2047) == uninterrupted.select(reference, 2047));
    }
    // A failed Delta update after the last KV write must not publish the
    // page, even when the newly staged score would win the entire ranking.
    struct DeltaFailure {};
    std::size_t staged = 0;
    try {
        (void)slot.prefill(key, 2048, 1, 1, 1,
            [&](PrefillChunk c, std::uint64_t previous) -> std::uint64_t {
                check(c.position == 2048 && c.count == 1 && previous == 2048);
                check(staged == kLayers);
                throw DeltaFailure{};
            },
            [&](std::size_t layer, std::size_t token, Placement p) {
                const auto poison = fixture(layer, token + 256);
                store_row(page(p.page), p.page, layer, token, capacity, poison);
                if (layer == 0) scores[token] = poison.dsa[token % 128];
                ++staged;
                return true;
            });
        check(false);
    } catch (const DeltaFailure&) {}
    {
        auto prefix = slot.read(key);
        check(scores.back() > reference.back());
        // Delta failed only after the eighth poisoned layer arrived.
        // Verify the retry below really replaces all planes and scales.
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const auto row = load_row(page(128), 128, layer, 2048, capacity);
            const auto poison = fixture(layer, 2048 + 256);
            check(row.k == poison.k && row.v == poison.v && row.dsa == poison.dsa);
        }
        check(prefix.size() == 2048 && prefix.delta() == 2048 && prefix.table().size() == 128);
        check(prefix.select(scores, 2047) == uninterrupted.select(reference, 2047));
        try {
            (void)prefix.row(0, 2048);
            check(false);
        } catch (const std::out_of_range&) {}
    }
    // After the failed Delta, only one prompt and one output row fit.
    // Reject excessive output before touching even the unpublished page.
    const auto tail = page(128);
    const std::vector<std::uint8_t> dirty_page(tail.begin(), tail.end());
    const auto dirty_score = scores.back();
    for (auto output : {std::size_t{2}, std::numeric_limits<std::size_t>::max()}) {
        try {
            (void)slot.prefill(key, 2048, 1, output, 1, finish,
                [](std::size_t, std::size_t, Placement) -> bool {
                    throw std::runtime_error("over-limit retry reached writer");
                });
            check(false);
        } catch (const std::out_of_range&) {}
        auto prefix = slot.read(key);
        check(prefix.size() == 2048 && prefix.delta() == 2048 && prefix.table().size() == 128);
        check(prefix.select(scores, 2047) == uninterrupted.select(reference, 2047));
        check(scores.back() == dirty_score && std::equal(tail.begin(), tail.end(), dirty_page.begin()));
    }
    check(fill(2048, prompt, false));
    {
        auto prefix = slot.read(key);
        check(prefix.size() == prompt && prefix.delta() == prompt && prefix.table().size() == 129);
        check(prefix.delta() == uninterrupted.delta() && scores == reference);
        std::vector<std::uint8_t> expected(dirty_page);
        for (std::size_t layer = 0; layer < kLayers; ++layer)
            store_row(expected, 128, layer, 2048, capacity, fixture(layer, 2048));
        check(std::equal(tail.begin(), tail.end(), expected.begin()));
    }
    // Decode shares the prompt's last page. Cancel after staging all
    // layers, then overwrite the same lane before it can win the top-k.
    auto decode = [&](bool cancel) {
        return slot.append(key, prompt, 1, capacity,
            [&](std::size_t layer, std::size_t token, Placement p) {
                check(token == prompt && p.page == 128);
                store_row(page(p.page), p.page, layer, token, capacity,
                          fixture(layer, cancel ? token + 256 : token));
                return !cancel || layer != kLayers - 1;
            });
    };
    check(!decode(true));
    // The backend score buffer includes the cancelled candidate. It would
    // outrank every prompt row if the reader trusted buffer length alone.
    scores.push_back(load_row(tail, 128, 0, prompt, capacity).dsa[prompt % 128]);
    check(scores.back() > reference.back());
    {
        auto prefix = slot.read(key);
        check(prefix.size() == prompt && prefix.delta() == prompt);
        check(prefix.select(scores, prompt - 1) == uninterrupted.select(reference, prompt - 1));
        try {
            (void)prefix.select(scores, prompt);
            check(false);
        } catch (const std::out_of_range&) {}
        try {
            (void)prefix.row(0, prompt);
            check(false);
        } catch (const std::out_of_range&) {}
    }
    // Retry the cancelled lane with a bad final element in each plane.
    // An encoder may already have computed the other scales, but the
    // physical page must retain every byte until the whole row is valid.
    const std::vector<std::uint8_t> cancelled(tail.begin(), tail.end());
    // The previous generation reached exactly this same decode position.
    // A delayed retry carries an otherwise valid range and Delta handle.
    try {
        (void)slot.append(old, prompt, 1, capacity,
            [](std::size_t, std::size_t, Placement) -> bool {
                throw std::runtime_error("stale decode reached FP8 writer");
            });
        check(false);
    } catch (const std::invalid_argument&) {}
    check(std::equal(tail.begin(), tail.end(), cancelled.begin()));
    for (int plane = 0; plane < 3; ++plane) {
        bool attempted = false;
        try {
            (void)slot.append(key, prompt, 1, capacity,
                [&](std::size_t layer, std::size_t token, Placement p) {
                    check(layer == 0 && token == prompt && p.page == 128);
                    auto row = fixture(layer, token);
                    auto& last = plane == 0 ? row.k.back() :
                                 plane == 1 ? row.v.back() : row.dsa.back();
                    last = std::numeric_limits<float>::quiet_NaN();
                    attempted = true;
                    store_row(tail, p.page, layer, token, capacity, row);
                    return true;
                });
            check(false);
        } catch (const std::invalid_argument&) {}
        check(attempted && std::equal(tail.begin(), tail.end(), cancelled.begin()));
        auto prefix = slot.read(key);
        check(prefix.size() == prompt && prefix.delta() == prompt);
        check(prefix.select(scores, prompt - 1) == uninterrupted.select(reference, prompt - 1));
    }
    // A layer can queue the last committed page before submission
    // fails. A decode retry shares that page and must wait for its poll.
    struct SubmitFailure {};
    int polls = 0;
    try {
        slot.submit_read(key, [&](const KvSlot::Reader& pending) {
            check(pending.table().back() == 128);
            check(pending.select(scores, prompt - 1) == uninterrupted.select(reference, prompt - 1));
            throw SubmitFailure{};
        }, [&] { return ++polls == 2; }, kLayers - 1);
        check(false);
    } catch (const SubmitFailure&) {}
    // A delayed completion from the cancelled generation or from any
    // other layer must not poll the live request or release the page.
    try {
        (void)slot.drain_read(old, kLayers - 1);
        check(false);
    } catch (const std::invalid_argument&) {}
    for (std::size_t layer = 0; layer < kLayers - 1; ++layer) {
        try {
            (void)slot.drain_read(key, layer);
            check(false);
        } catch (const std::invalid_argument&) {}
    }
    check(polls == 0 && std::equal(tail.begin(), tail.end(), cancelled.begin()));
    for (int attempt = 0; attempt < 2; ++attempt) {
        try {
            (void)decode(false);
            check(false);
        } catch (const std::logic_error&) {}
        check(std::equal(tail.begin(), tail.end(), cancelled.begin()));
        check(slot.drain_read(key, kLayers - 1) == (attempt == 1));
    }
    // A late encoder failure is different from cancellation after eight
    // successful writes. The failed layer must retain its previous bytes.
    auto staged_page = cancelled;
    for (std::size_t plane = 0; plane < 3; ++plane) {
        const auto poison = prompt + 512 + plane;
        std::size_t attempts = 0;
        try {
            (void)slot.append(key, prompt, 1, capacity,
                [&](std::size_t layer, std::size_t token, Placement p) {
                    check(layer == attempts++ && token == prompt && p.page == 128);
                    auto row = fixture(layer, poison);
                    if (layer == kLayers - 1) {
                        auto& last = plane == 0 ? row.k.back() :
                                     plane == 1 ? row.v.back() : row.dsa.back();
                        last = std::numeric_limits<float>::infinity();
                    }
                    store_row(tail, p.page, layer, token, capacity, row);
                    return true;
                });
            check(false);
        } catch (const std::invalid_argument&) {}
        for (std::size_t layer = 0; layer < kLayers - 1; ++layer)
            store_row(staged_page, 128, layer, prompt, capacity, fixture(layer, poison));
        check(attempts == kLayers && std::equal(tail.begin(), tail.end(), staged_page.begin()));
        auto prefix = slot.read(key);
        check(prefix.size() == prompt && prefix.delta() == prompt);
        check(prefix.select(scores, prompt - 1) == uninterrupted.select(reference, prompt - 1));
    }
    check(decode(false));
    for (std::size_t layer = 0; layer < kLayers; ++layer)
        store_row(staged_page, 128, layer, prompt, capacity, fixture(layer, prompt));
    check(std::equal(tail.begin(), tail.end(), staged_page.begin()));
    scores.back() = load_row(tail, 128, 0, prompt, capacity).dsa[prompt % 128];
    check(scores.back() == fixture(0, prompt).dsa[prompt % 128]);
    auto view = slot.read(key);
    check(view.size() == capacity && view.delta() == capacity && view.table().size() == 129);
    auto decoded = view.select(scores, prompt);
    check(decoded.size() == kDsaTopK);
    for (std::size_t rank = 0; rank < decoded.size(); ++rank)
        check(decoded[rank] == prompt - rank);
    // Three candidates straddle the physical page boundary. After the
    // retry, change only the decoded score to break their signed-zero tie.
    // It may displace row 2047 for decode but never for the prior query.
    std::vector<float> tied(capacity, 1.f);
    tied[2047] = -0.f;
    tied[2048] = tied[prompt] = 0.f;
    const auto before = view.select(tied, prompt - 1);
    check(before.size() == kDsaTopK && view.select(tied, prompt) == before);
    for (std::size_t rank = 0; rank < before.size(); ++rank) check(before[rank] == rank);
    tied[prompt] = std::numeric_limits<float>::min();
    const auto after = view.select(tied, prompt);
    check(after.size() == kDsaTopK && after.back() == prompt);
    check(std::equal(before.begin(), before.end() - 1, after.begin()));
    check(view.select(tied, prompt - 1) == before);
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        const auto row = load_row(tail, 128, layer, prompt, capacity);
        const auto expected = fixture(layer, prompt);
        check(row.k == expected.k && row.v == expected.v && row.dsa == expected.dsa);
    }
    for (std::size_t t = 0; t < prompt; ++t) {
        // Later rows score higher. Any leak across the causal boundary wins
        // outright, even when the query is in the middle of a committed page.
        const auto selected = view.select(scores, t);
        check(selected == uninterrupted.select(reference, t));
        check(selected.size() == std::min(t + 1, kDsaTopK));
        for (std::size_t rank = 0; rank < selected.size(); ++rank)
            check(selected[rank] == t - rank);
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            const auto p = view.row(layer, t);
            const auto row = load_row(page(view.table()[p.page]), p.page, layer, t, prompt);
            const auto expected = fixture(layer, t);
            check(row.k == expected.k && row.v == expected.v && row.dsa == expected.dsa);
        }
    }
}
