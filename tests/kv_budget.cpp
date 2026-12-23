#include "kv_budget.hpp"
#include "indexer_key.hpp"
#include "kv_scratch.hpp"
#include "kv_page_codec.hpp"
#include "dsa_select.hpp"
#include "rank_replay_fixture.hpp"
#include "index_mismatch_fixture.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>

using namespace kestrel;

namespace {
bool same_budget(const DeviceBudget& a, const DeviceBudget& b) {
    return a.weights == b.weights && a.adapter == b.adapter &&
           a.workspace == b.workspace && a.reserve == b.reserve &&
           a.required() == b.required();
}
}

int main() {
    bool ok = true;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) { std::cerr << "FAIL: " << msg << "\n"; ok = false; }
    };
    auto oor = [&](auto fn) {
        try { fn(); return false; }
        catch (const std::out_of_range&) { return true; }
        catch (...) { return false; }
    };
    auto ovf = [&](auto fn) {
        try { fn(); return false; }
        catch (const std::overflow_error&) { return true; }
        catch (...) { return false; }
    };

    const std::uint64_t weights = 63283852200ULL;
    const std::uint64_t adapter = 0ULL;
    const std::uint64_t nonkv = 136757280ULL - 67108864ULL;
    const std::uint64_t reserve = 256ULL * 1024ULL * 1024ULL;
    const std::uint64_t scratch = 8192ULL;
    DeviceBudget base{weights, adapter, nonkv, reserve};

    {
        // Synthetic cancellation at the 8K probe's first failing coordinates.
        // The original activation values are not part of this fixture.
        bench::IndexReadback audit;
        bench::IndexQuery query{};
        query[0] = query[2] = 448.f;
        query[1] = 0x1p-9f;
        query[512] = 1;
        bench::round_index_query(query);
        bench::IndexHeads heads{1};
        std::vector<float> scores(1763);
        for (std::size_t i = 0; i < scores.size(); ++i)
            audit.append(3, i, fixture::index_mismatch_key(i));
        scores[908] = std::bit_cast<float>(0x2fcee117u); // tree reduction
        const auto order = select_dsa_positions(scores, 1762);
        try {
            audit.check_rank(3, query, scores, order, &heads, order);
            check(false, "accepted nonsequential dot");
        } catch (const bench::IndexScoreMismatch& mismatch) {
            struct Pool {
                std::array<std::uint32_t, 111> map{};
                std::vector<std::uint8_t> bytes = std::vector<std::uint8_t>(kPageBytes);
                auto table() { return std::span(map); }
                auto page(std::size_t n) {
                    if (n != 9) throw std::runtime_error("wrong physical page");
                    return std::span(bytes);
                }
            } pool;
            pool.map[56] = 9;
            auto* key = pool.bytes.data() + 73216;
            key[0] = 126; key[1] = 1; key[2] = 254;
            const float scale = 1.f / 448;
            std::memcpy(pool.bytes.data() + 83184, &scale, sizeof(scale));
            auto copy = [](void* dst, const void* src, std::size_t n) { std::memcpy(dst, src, n); };
            const std::string prefix = "resident index mismatch slot=3 query=1762 position=908"
                " expected_bits=0x2fcee13d actual_bits=0x2fcee117 page=56 physical=";
            check(mismatch.diagnostic(pool, copy) == prefix + "9 key=match scale=match",
                  "missing first score bits");
            key[127] ^= 1;
            pool.bytes[83184] ^= 1;
            check(mismatch.diagnostic(pool, copy) == prefix + "9 key_byte=127 scale=mismatch",
                  "wrong page diagnostic");
            pool.map[56] = 111;
            check(mismatch.diagnostic(pool, copy) == prefix + "111 invalid page", "bad page followed");
            pool.map[56] = 3;
            check(mismatch.diagnostic(pool, copy) == prefix + "3 page readback failed: wrong physical page",
                  "lost first score on readback error");
        }
        check(audit.verified_scores == 0, "advanced score count on mismatch");
        scores[908] = std::bit_cast<float>(0x2fcee13du);
        audit.check_rank(3, query, scores, order, &heads, order);
        check(audit.verified_scores == 1763, "score retry not counted");
    }
    {
        bench::IndexReadback audit;
        std::array<float, 128> key{1};
        audit.append(0, 0, key);
        bench::IndexQuery query{};
        bench::IndexHeads heads{1, -1. / 3};
        query[0] = query[512] = 1;
        query[128] = 3;
        query[513] = float(heads[1]);
        bench::round_index_query(query);
        std::array<std::uint32_t, 1> ids{};
        audit.check_rank(0, query, std::array<float, 1>{0}, ids, &heads, ids);
        check(audit.verified_scores == 1, "signed heads contracted");
    }
    {
        // Distinct features at both ends of the four query slices. Negating
        // the key switches which heads survive ReLU before signed mixing.
        bench::IndexReadback audit;
        std::array<float, 128> key{};
        key[0] = 1; key[31] = 2; key[86] = 3; key[127] = 4;
        key[65] = 448; // unit scale
        audit.append(0, 0, key);
        for (auto& x : key) x = -x;
        audit.append(0, 1, key);
        bench::IndexQuery query{};
        query[0] = -1;
        query[128 + 31] = 1;
        query[256 + 86] = 2;
        query[384 + 127] = 1;
        const bench::IndexHeads heads{1, -2, 3, -4};
        std::copy(heads.begin(), heads.end(), query.begin() + 512);
        bench::round_index_query(query);
        // (-1, 2, 6, 4) -> -4 + 18 - 16. The opposite row keeps just 1.
        const std::array scores{float(-2. / std::sqrt(512.)), float(1. / std::sqrt(512.))};
        const std::array<std::uint32_t, 2> ids{1, 0};
        audit.check_rank(0, query, scores, ids);
        audit.check_rank(0, query, scores, ids, &heads, ids);
        check(audit.verified_scores == 4, "four-head ranking incomplete");
    }

    {
        // One full group and a three-row tail. Each row has the same
        // encoded key but a different scale. Repair failures in order.
        bench::IndexReadback audit;
        bench::IndexQuery query{};
        query[127] = query[512] = 1;
        const bench::IndexHeads heads{1};
        std::array<float, 7> scores{};
        std::array<std::uint32_t, 7> ids{6, 5, 4, 3, 2, 1, 0};
        for (std::size_t i = 0; i < scores.size(); ++i) {
            std::array<float, 128> key{};
            key.back() = 448.f * (i + 1);
            audit.append(0, i, key);
        }
        for (std::size_t i = 0; i < scores.size(); ++i) {
            const auto expected = float(448. * (i + 1) / std::sqrt(512.));
            try {
                audit.check_rank(0, query, scores, ids, &heads, ids);
                check(false, "accepted wrong score in grouped replay");
            } catch (const bench::IndexScoreMismatch& e) {
                check(e.position == i && e.expected == expected && e.scale == i + 1,
                      "wrong first row or scale in grouped replay");
            }
            scores[i] = expected;
        }
        audit.check_rank(0, query, scores, ids, &heads, ids);
        check(audit.verified_scores == scores.size(), "grouped retry advanced scores twice");
    }

    {
        // A new high-precision head wins in the final row, either inside
        // the ranking or just outside the first 2048 retained positions.
        for (std::size_t count : {3u, 2049u}) {
            bench::IndexReadback audit;
            std::vector<float> scores(count, float(2. / std::sqrt(512.)));
            for (std::size_t i = 0; i < count; ++i) {
                std::array<float, 128> key{};
                key[i == count - 1 ? 1 : 0] = i < count - 2 ? 2.f : 1.f;
                audit.append(0, i, key);
            }
            scores[count - 2] = scores.back() = float(1. / std::sqrt(512.));
            auto ids = select_dsa_positions(scores, count - 1);
            std::array<double, 516> projected{};
            projected[0] = projected[129] = projected[512] = 1.;
            projected[513] = 1. + 0x1p-26;
            projected[515] = -0.;
            bench::IndexQuery query{};
            auto heads = bench::selected_query(projected, query);
            bench::round_index_query(query);
            check(query[513] == 1.f && heads[1] == projected[513] && std::signbit(heads[3]),
                  "lost projection before selection");
            // The original FP32 rank-only diagnostic still accepts its tie.
            audit.check_rank(0, query, scores, ids);
            auto reject = [&](const std::string& why) {
                try { audit.check_rank(0, query, scores, ids, &heads); check(false, "bad FP64 rank"); }
                catch (const std::runtime_error& e) {
                    check(e.what() == "resident index mismatch slot=0 query=" +
                          std::to_string(count - 1) + why, "wrong FP64 first difference");
                }
                check(audit.verified_scores == count, "failed FP64 replay advanced scores");
            };
            heads[3] = 0.;
            reject(" word=515");
            heads[3] = -0.;
            heads[2] = std::numeric_limits<double>::infinity();
            reject(" word=514");
            heads[2] = 0.;
            std::swap(ids[0], ids[1]);
            reject(" rank=0");
            std::swap(ids[0], ids[1]);
            reject(" fp64_rank=" + std::to_string(count - 2));
            // One more bit puts the new winner one FP32 ULP ahead.
            heads[1] = 1. + 0x1p-25;
            reject(" position=" + std::to_string(count - 1));
            scores.back() = std::nextafter(scores.back(), std::numeric_limits<float>::infinity());
            ids = select_dsa_positions(scores, count - 1);
            check(ids[count - 2] == count - 1, "last row not selected");
            audit.check_rank(0, query, scores, ids, &heads);
            check(audit.verified_scores == 2 * count, "failed FP64 retry");
            const auto before = query;
            projected[515] = std::nextafter(double(std::numeric_limits<float>::max()),
                                             std::numeric_limits<double>::infinity());
            try { bench::selected_query(projected, query); check(false, "accepted excess head"); }
            catch (const std::runtime_error&) { check(query == before, "partially updated query"); }
        }
    }

    {
        // Query 44 first diverges at rank 25 when the last key wins an
        // FP32 tie. At the eviction boundary it replaces the final member.
        for (std::size_t count : {45u, 2049u}) {
            const std::size_t first = count == 45 ? 25 : 2047;
            bench::IndexReadback audit;
            bench::IndexHeads heads{1., 1. + 0x1p-26};
            bench::IndexQuery query{};
            query[0] = query[129] = query[512] = query[513] = 1.f;
            std::vector<float> scores(count);
            for (std::size_t i = 0; i < count; ++i) {
                std::array<float, 128> key{};
                key[127] = 448.f;  // unit scale
                key[i == count - 1 ? 1 : 0] = i < first ? 2.f : 1.f;
                scores[i] = float((i < first ? 2. : 1.) / std::sqrt(512.));
                audit.append(0, i, key);
            }
            std::vector<std::uint32_t> ids(std::min(count, kDsaTopK));
            std::iota(ids.begin(), ids.end(), 0u);
            auto exact = ids;
            exact.insert(exact.begin() + first, std::uint32_t(count - 1));
            exact.pop_back();
            auto reject = [&](const auto& supplied, const std::string& why) {
                try {
                    audit.check_rank(0, query, scores, ids, &heads, supplied);
                    check(false, "accepted corrupt paired ranking");
                } catch (const std::runtime_error& e) {
                    check(std::string_view(e.what()).find(why) != std::string_view::npos,
                          "wrong paired ranking first difference");
                }
                check(!audit.verified_scores, "failed paired ranking advanced scores");
            };
            reject(ids, " fp64_rank=" + std::to_string(first));
            auto bad = exact;
            std::swap(bad[1], bad[3]);
            bad.back() = count;
            reject(bad, " fp64_rank=1");
            bad = exact;
            bad.pop_back();
            reject(bad, " fp64_rank=" + std::to_string(bad.size()) + " expected=");
            bad = exact;
            bad.push_back(0);
            reject(bad, " fp64_rank=" + std::to_string(ids.size()) + " expected=");
            std::swap(ids[0], ids[1]);
            reject(exact, " rank=0");
            std::swap(ids[0], ids[1]);
            const auto saved = scores.back();
            scores.back() = std::numeric_limits<float>::infinity();
            reject(exact, " position=" + std::to_string(count - 1));
            scores.back() = saved;
            audit.check_rank(0, query, scores, ids, &heads, exact);
            check(audit.verified_scores == count, "paired ranking retry failed");
        }
    }

    {
        // A missing query and a repeated query at the same position leave
        // the total score count unchanged. Verify each layer before reuse.
        bench::IndexReadback audit(true);
        bench::IndexQuery query{};
        KvRow row{};
        std::vector<std::uint8_t> page(kPageBytes);
        for (std::size_t layer = 0; layer < kLayers; ++layer)
            for (std::size_t t = 0; t < kPageTokens; ++t)
                store_row(page, 0, layer, t, kPageTokens, row);
        auto copy = [&](std::size_t, auto out) { std::copy(page.begin(), page.end(), out.begin()); };
        auto reject = [&](auto fn, std::size_t layer) {
            const auto scores = audit.verified_scores, rows = audit.verified_rows;
            try { fn(); check(false, "accepted missing or duplicate rank"); }
            catch (const std::runtime_error& e) {
                check(std::string_view(e.what()).starts_with(
                    "resident rank coverage slot=" + std::to_string(layer) + " "),
                    "wrong rank coverage slot");
            }
            check(scores == audit.verified_scores && rows == audit.verified_rows,
                  "rank coverage failure advanced counters");
        };
        std::size_t rows = 0, scores = 0;
        for (std::size_t missing = 0; missing < kLayers; ++missing) {
            for (const std::size_t length : {17u, 1u}) {
                const auto events = rank_schedule(length, length - 1, missing);
                for (std::size_t t = 0; t < length; ++t) {
                    for (std::size_t l = 0; l < kLayers; ++l) audit.append(l, t, row.dsa);
                    std::vector<float> zeros(t + 1);
                    std::vector<std::uint32_t> ids(t + 1);
                    std::iota(ids.begin(), ids.end(), 0u);
                    auto rank = [&](std::size_t l) { audit.check_rank(l, query, zeros, ids); };
                    std::array<bool, kLayers> seen{};
                    for (std::size_t i = 0; i < kLayers; ++i) {
                        auto [l, token] = events.at(t * kLayers + i);
                        check(token == t, "unexpected rank fixture position");
                        if (seen.at(l))
                            reject([&] { rank(l); }, (missing + 1) % kLayers);
                        else rank(l);
                        seen[l] = true;
                    }
                    if (t + 1 == length) {
                        reject([&] { audit.append(missing, length, row.dsa); }, missing);
                        reject([&] { audit.finish(copy); }, missing);
                        rank(missing);
                    }
                    scores += (t + 1) * kLayers;
                }
                audit.finish(copy);
                rows += length;
                check(audit.verified_rows == rows && audit.verified_scores == scores,
                      "rank coverage lost after reset");
            }
        }
    }

    {
        bench::IndexReadback audit;
        std::array<std::vector<std::uint8_t>, 2> pages;
        for (auto& p : pages) p.resize(kPageBytes);
        auto copy = [&](std::size_t n, std::span<std::uint8_t> out) {
            std::copy(pages.at(n).begin(), pages.at(n).end(), out.begin());
        };
        auto rejects = [&](const std::string& expected) {
            try { audit.finish(copy); check(false, "accepted invalid index page"); }
            catch (const std::runtime_error& e) { check(e.what() == expected, "index first difference"); }
        };
        for (std::size_t token = 0; token < 17; ++token) {
            for (std::size_t layer = 0; layer < kLayers; ++layer) {
                KvRow row;
                row.dsa[0] = -0.f;
                row.dsa[1 + layer] = 448.f;
                row.dsa.back() = float(token);
                store_row(pages[token / 16], token / 16, layer, token, 17, row);
                audit.append(layer, token, row.dsa);
                if (token == 16 && layer + 1 < kLayers)
                    rejects("incomplete resident index layers slot=" + std::to_string(layer + 1) +
                            " token=16 expected=17");
            }
        }
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            auto loc = locate(layer, 16, 17);
            bench::IndexQuery query{};
            query[127] = 1;
            query[128 + 1 + layer] = -1;
            query[512] = -2;
            query[513] = 3;
            bench::round_index_query(query);
            std::array<float, 17> scores;
            std::array<std::uint32_t, 17> ids;
            for (unsigned i = 0; i < 17; ++i) {
                scores[i] = float(-2. * i / std::sqrt(512.));
                ids[i] = i;
            }
            auto bad_rank = [&](const std::string& reason) {
                try { audit.check_rank(layer, query, scores, ids); check(false, "accepted wrong rank"); }
                catch (const std::runtime_error& e) {
                    check(e.what() == "resident index mismatch slot=" + std::to_string(layer) +
                          " query=16" + reason, "resident rank first difference");
                }
            };
            std::swap(ids[15], ids[16]);
            scores[16] = std::numeric_limits<float>::infinity();
            bad_rank(" position=16");
            scores[16] = float(-32. / std::sqrt(512.));
            bad_rank(" rank=15");
            std::swap(ids[15], ids[16]);
            audit.check_rank(layer, query, scores, ids);
            check(audit.verified_scores == 17 * (layer + 1), "invalid score count");
            auto prefix = "resident index mismatch slot=" + std::to_string(layer) + " token=16";
            auto& code = pages[1][loc.offsets[2] + 127];
            auto& scale = pages[1][loc.offsets[5]];
            code ^= 1;
            rejects(prefix + " byte=127");
            code ^= 1;
            scale ^= 1;
            rejects(prefix + " scale");
            scale ^= 1;
        }
        check(!audit.verified_rows, "published incomplete index readback");
        audit.finish(copy);
        audit.finish(copy);
        check(audit.verified_rows == 17, "index readback counted twice");
        // A lagging first slot is the gap even when all other slots agree.
        for (std::size_t l = kLayers; l-- > 0;) {
            KvRow row;
            store_row(pages[0], 0, l, 0, 1, row);
            audit.append(l, 0, row.dsa);
            if (l) rejects("incomplete resident index layers slot=0 token=0 expected=1");
        }
        audit.finish(copy);
        check(audit.verified_rows == 18, "index readback reset");
    }
    {
        bench::IndexReadback audit;
        bench::IndexQuery q{};
        q[0] = q[512] = 1.f;
        std::vector<float> scores(kDsaTopK + 1);
        std::vector<std::uint32_t> ids(kDsaTopK);
        // A new winner on the next page displaces position 2047 on ties.
        for (std::size_t t = 0; t < scores.size(); ++t) {
            std::array<float, 128> key{};
            if (t == kDsaTopK) key[0] = 448.f;
            audit.append(0, t, key);
        }
        scores.back() = float(448. / std::sqrt(512.));
        ids[0] = kDsaTopK;
        std::iota(ids.begin() + 1, ids.end(), 0u);
        auto rejected = [&](std::string_view why) {
            try { audit.check_rank(0, q, scores, ids); check(false, "bad sparse rank"); }
            catch (const std::runtime_error& e) {
                check(std::string_view(e.what()).ends_with(why), "wrong sparse rank error");
            }
        };
        // An inactive head can hide a nonfinite dot or weight behind
        // ReLU. Even an unchanged top-k must not advance the audit.
        for (std::size_t word : {128u, 511u, 513u, 515u}) {
            q[word] = word < 512 ? std::numeric_limits<float>::quiet_NaN() :
                                  -std::numeric_limits<float>::infinity();
            rejected("slot=0 query=2048 word=" + std::to_string(word));
            check(audit.verified_scores == 0, "published nonfinite sparse query");
            q[word] = 0;
        }
        // At the first eviction, score count and selected count diverge.
        // A truncated tail must identify which buffer lost a position.
        const auto last_score = scores.back();
        scores.pop_back();
        rejected("incomplete resident index rank slot=0 query=2048 position=2048 expected=2049 actual=2048");
        scores.push_back(last_score);
        const auto last_id = ids.back();
        ids.pop_back();
        rejected("incomplete resident index rank slot=0 query=2048 rank=2047 expected=2048 actual=2047");
        ids.push_back(last_id);
        ids.push_back(kDsaTopK - 1);
        rejected("incomplete resident index rank slot=0 query=2048 rank=2048 expected=2048 actual=2049");
        ids.pop_back();
        check(audit.verified_scores == 0, "published incomplete sparse rank");
        scores[kDsaTopK - 1] = -1.f;
        rejected("position=2047");
        scores[kDsaTopK - 1] = 0.f;
        ++ids.back();
        rejected("rank=2047");
        --ids.back();
        audit.check_rank(0, q, scores, ids);
        check(audit.verified_scores == scores.size(), "incomplete sparse score coverage");
        // Selection does not release the evicted key. A later query can
        // select it again, so the page audit must still catch a bad byte.
        std::vector<std::uint8_t> pages(totalPageBytes(scores.size()));
        for (std::size_t t = 0; t < scores.size(); ++t) {
            const auto page = t / kPageTokens;
            auto bytes = std::span(pages).subspan(page * kPageBytes, kPageBytes);
            for (std::size_t l = 0; l < kLayers; ++l) {
                KvRow row;
                if (t == kDsaTopK) row.dsa[0] = 448.f;
                store_row(bytes, page, l, t, scores.size(), row);
                if (l) audit.append(l, t, row.dsa);
            }
        }
        auto copy_page = [&](std::size_t n, std::span<std::uint8_t> out) {
            std::copy_n(pages.begin() + n * kPageBytes, out.size(), out.begin());
        };
        const auto loc = locate(0, kDsaTopK - 1, scores.size());
        auto& byte = pages[loc.page * kPageBytes + loc.offsets[2] + 127];
        byte ^= 1;
        try { audit.finish(copy_page); check(false, "accepted corrupt evicted key"); }
        catch (const std::runtime_error& e) {
            check(std::string_view(e.what()) == "resident index mismatch slot=0 token=2047 byte=127",
                  "evicted key diagnostic");
        }
        check(audit.verified_rows == 0, "published failed sparse audit");
        byte ^= 1;
        audit.finish(copy_page);
        check(audit.verified_rows == scores.size(), "failed sparse audit retry");

        // Reuse pages for one row, then grow back past the cutoff.
        // The former winner must lose both its score and its rank.
        for (auto length : {std::size_t{1}, scores.size()}) {
            for (std::size_t t = 0; t < length; ++t) {
                auto page = t / kPageTokens;
                auto bytes = std::span(pages).subspan(page * kPageBytes, kPageBytes);
                for (std::size_t l = 0; l < kLayers; ++l) {
                    KvRow row{};
                    store_row(bytes, page, l, t, length, row);
                    audit.append(l, t, row.dsa);
                }
            }
            if (length == 1) {
                const std::uint32_t zero = 0;
                audit.check_rank(0, q, std::span(scores).first(1), std::span(&zero, 1));
            } else {
                rejected("position=2048");
                scores.back() = 0;
                rejected("rank=0");
                std::iota(ids.begin(), ids.end(), 0u);
                audit.check_rank(0, q, scores, ids);
            }
            audit.finish(copy_page);
        }
        check(audit.verified_rows == 2 * scores.size() + 1 &&
              audit.verified_scores == audit.verified_rows, "sparse history reset");
    }
    {
        // The first token on a new page wins on head 0. A feedback
        // query using head 1 must recover the row that just lost.
        bench::IndexReadback audit;
        bench::IndexQuery query{};
        query[0] = query[512] = 1;
        std::vector<float> scores(kDsaTopK + 1);
        std::vector<std::uint32_t> ids(kDsaTopK);
        std::iota(ids.begin() + 1, ids.end(), 0u);
        const auto high = float(448. / std::sqrt(512.));
        for (std::size_t t = 0; t <= kDsaTopK; ++t) {
            std::array<float, 128> key{};
            if (t == kDsaTopK - 1) key[1] = 448.f;
            if (t == kDsaTopK) key[0] = 448.f;
            audit.append(7, t, key);
        }
        scores.back() = high;
        ids.front() = kDsaTopK;
        audit.check_rank(7, query, scores, ids);

        audit.append(7, kDsaTopK + 1, std::array<float, 128>{});
        query.fill(0);
        query[129] = query[513] = 1;
        scores.assign(kDsaTopK + 2, 0.f);
        auto reject_stale = [&](const char* first) {
            try { audit.check_rank(7, query, scores, ids); check(false, "accepted stale feedback"); }
            catch (const std::runtime_error& e) {
                check(e.what() == std::string("resident index mismatch slot=7 query=2049 ") + first,
                      "wrong feedback first difference");
            }
            check(audit.verified_scores == kDsaTopK + 1, "failed feedback advanced scores");
        };
        reject_stale("position=2047");
        scores[kDsaTopK - 1] = high;
        reject_stale("rank=0");
        ids.front() = kDsaTopK - 1;
        audit.check_rank(7, query, scores, ids);
        check(audit.verified_scores == 2049 + 2050, "evicted position not recovered");
    }
    const std::string key_prefix = "layers.12.attention.indexer.";
    std::map<std::string, Tensor> keys{
        {key_prefix + "wk.weight", {"a", "BF16", {128, 3072}, 0, 786432, {}}},
        {key_prefix + "k_norm.weight", {"a", "BF16", {128}, 786432, 256, {}}},
        {key_prefix + "k_norm.bias", {"a", "BF16", {128}, 786688, 256, {}}}};
    check(bench::indexer_key_bytes(keys, key_prefix) == 786944, "standalone WK and K norm");
    {
        std::string pattern(72, 'M');
        std::array<std::string, kLayers> expected;
        std::map<std::string, Tensor> resident;
        for (std::size_t i = 0; i < kLayers; ++i) {
            const auto source = 5 + i * 8;
            pattern[source] = '*';
            expected[i] = "layers." + std::to_string(source) + ".attention.indexer.";
            for (const auto& [name, tensor] : keys)
                resident.emplace(expected[i] + name.substr(key_prefix.size()), tensor);
        }
        check(bench::resident_key_prefixes(resident, pattern) == expected, "resident key slot order");
        check(oor([&] { bench::resident_key_prefixes(resident, pattern + "*"); }), "extra indexer");
        try {
            bench::resident_key_prefixes(resident, pattern.substr(0, 61));
            check(false, "missing indexer");
        } catch (const std::invalid_argument&) {}
        for (const auto& [name, tensor] : resident) {
            auto incomplete = resident;
            incomplete.erase(name);
            check(oor([&] { bench::resident_key_prefixes(incomplete, pattern); }), "incomplete indexer");
        }
    }
    for (auto& [name, tensor] : keys) {
        const auto valid = tensor;
        auto reject = [&] {
            try {
                (void)bench::indexer_key_bytes(keys, key_prefix);
                check(false, "invalid key tensor accepted");
            } catch (const std::runtime_error& e) {
                check(std::string(e.what()).ends_with(name), "wrong key tensor");
            }
            tensor = valid;
        };
        if (tensor.shape.size() == 2) std::swap(tensor.shape[0], tensor.shape[1]);
        else tensor.shape.push_back(1);
        reject();
        tensor.dtype = "F16";
        reject();
        --tensor.size;
        reject();
        tensor.scale = "unexpected";
        reject();
        auto incomplete = keys;
        incomplete.erase(name);
        check(oor([&] { bench::indexer_key_bytes(incomplete, key_prefix); }), "missing key tensor");
    }

    const auto scales = key_prefix + "wq_b.qscale_weight";
    std::map<std::string, Tensor> queries{
        {key_prefix + "q_input_norm.weight", {"a", "BF16", {3072}, 0, 6144, {}}},
        {key_prefix + "q_input_norm.bias", {"a", "BF16", {3072}, 6144, 6144, {}}},
        {key_prefix + "weights_proj.weight", {"a", "BF16", {4, 3072}, 12288, 24576, {}}},
        {key_prefix + "wq_b.weight", {"a", "BF16", {512, 3072}, 36864, 3145728, scales}},
        {scales, {"a", "F32", {512, 96}, 3182592, 196608, {}}}};
    check(bench::indexer_query_bytes(queries, key_prefix) == 3379200, "four-head query");
    for (auto& [name, tensor] : queries) {
        const auto valid = tensor;
        auto reject = [&] {
            try {
                (void)bench::indexer_query_bytes(queries, key_prefix);
                check(false, "invalid query tensor accepted");
            } catch (const std::runtime_error& e) {
                check(std::string(e.what()).ends_with(name), "wrong query tensor");
            }
            tensor = valid;
        };
        if (tensor.shape.size() == 2) std::swap(tensor.shape[0], tensor.shape[1]);
        else tensor.shape.push_back(1);
        reject();
        tensor.dtype = name == scales ? "BF16" : "F32";
        reject();
        --tensor.size;
        reject();
        tensor.scale = "layers.13.attention.indexer.wq_b.qscale_weight";
        reject();
        auto incomplete = queries;
        incomplete.erase(name);
        check(oor([&] { bench::indexer_query_bytes(incomplete, key_prefix); }), "missing query tensor");
    }

    auto capture = [&]<std::size_t N>(bench::IndexerRows<N> rows) {
        auto reject = [&](auto fn) {
            try { fn(); check(false, "accepted invalid indexer history"); }
            catch (const std::runtime_error&) {}
        };
        std::vector<float> row(N, 1.f);
        reject([&] { rows.bytes(0); });
        reject([&] { rows.append(1, row); });
        reject([&] { rows.append(0, {}); });
        row.back() = std::numeric_limits<float>::infinity();
        reject([&] { rows.append(0, row); });
        row.back() = 1.f;
        for (std::size_t i = 0; i < 2048; ++i) rows.append(i, row);
        reject([&] { rows.append(2048, row); });
        reject([&] { rows.bytes(2049); });
        reject([&] { rows.bytes(2047); });
        check(rows.bytes(2048) == 8192 * N, "trace capacity after rejection");
    };
    capture(bench::IndexerRows<3072>{});
    capture(bench::IndexerRows<128>{});
    capture(bench::IndexerRows<516>{});
    capture(bench::IndexerRows<98>{});
    {
        auto expect = [&](const std::vector<int>& ids, std::size_t count, bool step, bool fits) {
            try {
                bench::check_projection_capacity(ids, count, step);
                check(fits, "accepted oversized projection before load");
            } catch (const std::invalid_argument&) {
                check(!fits, "rejected valid projection before load");
            }
        };
        for (bool step : {false, true}) {
            expect(std::vector<int>(256, 1), 1, step, true);
            expect(std::vector<int>(257, 1), 1, step, false);
            for (int prompt : {127, 128, 129}) {
                std::vector<int> replay(2 * prompt + 1, 1);
                replay[prompt] = -1;
                // Even two first-token cancellations must capture both prompts.
                expect(replay, 2, step, step ? prompt <= 128 : prompt <= 127);
                expect(replay, 1, step, prompt <= 128);
            }
        }
        expect({1, -1, 2, -1, 3, 4}, 85, false, true);
        expect({1, -1, 2, -1, 3, 4}, 86, false, false);
        expect({1}, std::numeric_limits<std::size_t>::max(), false, false);
    }
    {
        bench::IndexerRows<bench::projection_words> trace;
        std::vector<float> x(3072, 1), k(128, 2), q(516, 3);
        for (unsigned i = 0; i < 15 * kLayers; ++i) {
            const auto slot = i % kLayers;
            auto reject = [&](auto layer) {
                try { bench::append_projection(trace, layer, x, k, q); check(false, "bad projection"); }
                catch (const std::runtime_error&) {}
            };
            reject((slot + 1) % kLayers);
            q.back() = std::numeric_limits<float>::infinity();
            reject(slot);
            q.back() = float(i);
            bench::append_projection(trace, slot, x, k, q);
            auto* row = trace.values.data() + i * bench::projection_words;
            check(row[3071] == 1 && row[3072] == 2 && row[3199] == 2 &&
                  row[3200] == 3 && row[3715] == i, "projection capture boundaries");
        }
        check(trace.bytes(120) == 1783680, "step projection trace length");
    }

    auto expected = [&](std::size_t cap) {
        const std::uint64_t pages = (static_cast<std::uint64_t>(cap) + 15ULL) / 16ULL;
        const std::uint64_t page_bytes = pages * 83456ULL;
        const std::uint64_t table_bytes = ((pages * 4ULL) + 255ULL) / 256ULL * 256ULL;
        return DeviceBudget{weights, adapter, nonkv + page_bytes + table_bytes + scratch, reserve};
    };

    for (std::size_t cap : {std::size_t(1), std::size_t(16), std::size_t(17),
                            std::size_t(1024), std::size_t(1025), std::size_t(262144)}) {
        DeviceBudget got = paged_budget(base, cap, scratch);
        DeviceBudget exp = expected(cap);
        check(same_budget(got, exp), "independent page formula mismatch");
        const std::uint64_t need = exp.required();
        got.check_resident_capacity(need);
        bool rejected_minus_one = false;
        try { got.check_resident_capacity(need - 1ULL); }
        catch (const std::runtime_error&) { rejected_minus_one = true; }
        check(rejected_minus_one, "capacity minus one rejected");
        got.check_resident_capacity(need);
    }

    // Match the resident prefix with one live K/V projection row per layer.
    // The paged path replaces the contiguous history, not those projections.
    const PrefixWorkspace prefix{247'296, 256, 35'424, 0};
    const auto resident = resident_budget<double>(
        weights, prefix.required<double>(32, 8, 1), 28, 120, reserve);
    check(resident.workspace == nonkv + 32'768, "single projection row per layer");

    // Measure the same layout compiled into the device path. SelectedKvScratch embeds
    // ShortKvScratch and adds mapped rows and a validity flag. The ranked
    // input IDs and the publication flag are separate device allocations.
    constexpr auto attention = sizeof(device::ShortKvScratch);
    constexpr auto ids = kDsaTopK * sizeof(std::uint32_t);
    constexpr auto selected = sizeof(device::SelectedKvScratch);
    static_assert(sizeof(device::SelectedKvScratch::rows) == ids);
    static_assert(device::selected_kv_scratch_bytes == ids + selected + sizeof(int));
    check(paged_budget(resident, 9, attention + sizeof(int)).workspace == 69'781'348,
          "short resident FP8 control");

    {
        // Compare with the two original transfers. The signed mixing weights
        // must retain their double precision even when the query tail rounds.
        bench::IndexQuery query{};
        for (std::size_t i = 0; i < 512; ++i) query[i] = float(i) - 255.f;
        query[0] = -0.f;
        const bench::IndexHeads heads{0x1.0000000000001p0, -1. / 3, -0., 0x1.fffffffffffffp-1};
        std::copy(heads.begin(), heads.end(), query.begin() + 512);
        const auto packed = device::SelectedQuery::pack(query, heads);
        std::array<std::byte, 2080> expected_bytes;
        static_assert(sizeof(packed) == expected_bytes.size());
        std::memcpy(expected_bytes.data(), query.data(), 2048);
        std::memcpy(expected_bytes.data() + 2048, heads.data(), 32);
        check(std::memcmp(&packed, expected_bytes.data(), expected_bytes.size()) == 0,
              "selected query changed a projected value or head");
    }
    {
        // Only the verdict and populated prefix may cross the scratch boundary.
        device::SelectedKvScratch source{};
        source.valid = 1;
        const auto bytes = std::as_bytes(std::span(&source, 1))
                               .subspan(offsetof(device::SelectedKvScratch, valid));
        static_assert(sizeof(device::SelectedRank) == 8196);
        for (std::size_t keep = 1; keep <= kDsaTopK; ++keep) {
            // The FP64 audit still needs rank order before attention reorders IDs.
            for (std::size_t i = 0; i < keep; ++i) source.rows[i] = keep - 1 - i;
            if (keep == kDsaTopK) source.rows[0] = kMaxTokens - 1;
            const auto length = device::SelectedRank::bytes(keep);
            if (length != 4 + 4 * keep) {
                check(false, "incorrect selected rank transfer length");
                break;
            }
            device::SelectedRank packet;
            std::memset(&packet, 0xff, sizeof(packet));
            std::memcpy(&packet, bytes.data(), length);
            const auto ids = packet.checked_rows(keep);
            check(ids.size() == keep && ids.data() == packet.rows &&
                      std::equal(ids.begin(), ids.end(), source.rows),
                  "selected rank changed the returned prefix");
            check(keep == kDsaTopK || packet.rows[keep] == UINT32_MAX, "selected rank clobbered suffix");
        }
        device::SelectedRank good;
        std::memcpy(&good, bytes.data(), sizeof(good));
        for (auto invalid : {std::size_t{0}, kDsaTopK + 1, std::numeric_limits<std::size_t>::max()}) {
            check(oor([&] { (void)device::SelectedRank::bytes(invalid); }), "invalid transfer size");
            check(oor([&] { (void)good.checked_rows(invalid); }), "accepted invalid rank length");
        }
        // A failed tile can leave plausible IDs from the last successful tile.
        for (int verdict : {0, -1, 2}) {
            source.valid = verdict;
            device::SelectedRank packet;
            std::memcpy(&packet, bytes.data(), sizeof(packet));
            try {
                (void)packet.checked_rows(kDsaTopK);
                check(false, "accepted stale selected rank");
            } catch (const std::runtime_error& error) {
                check(std::string_view(error.what()) == "resident FP64 DSA selection rejected",
                      "wrong selected rank rejection");
            }
        }
    }

    // Each 64th page fills a 256-byte table block. The next score adds
    // four bytes even when the selected-row workspace stays fixed.
    for (std::size_t n = 1024; n < kMaxTokens; n += 1024) {
        const auto before = paged_budget(resident, n, device::selected_kv_scratch_bytes);
        const auto after = paged_budget(resident, n + 1, device::selected_kv_scratch_bytes);
        check(after.required() - before.required() == 83'456 + 256,
              "new page and aligned table block");
        const auto peak = [&](std::size_t length) {
            return paged_budget(resident, length, device::scored_kv_scratch_bytes(length)).required();
        };
        check(peak(n) - peak(n - 1) == sizeof(float), "last score in full table block");
        check(peak(n + 1) - peak(n) == 83'456 + 256 + sizeof(float),
              "new page, table block and visible score");
    }

    // One shared table and one selected-attention workspace for all eight
    // layers. Keep the selected-only control and budget the extra live
    // scorer arrays independently. Neither case includes indexer projection.
    struct Case {
        std::size_t tokens;
        std::uint64_t pages, table, required, scored_scratch, scored_required;
    };
    constexpr Case cases[] = {
        {  8 * 1024,    42'729'472,  2'048, 63'664'733'200,    67'672, 63'664'768'032},
        { 32 * 1024,   170'917'888,  8'192, 63'792'927'760,   165'976, 63'793'060'896},
        {128 * 1024,   683'671'552, 32'768, 64'305'706'000,   559'192, 64'306'232'352},
        {256 * 1024, 1'367'343'104, 65'536, 64'989'410'320, 1'083'480, 64'990'460'960},
    };
    for (const auto& [tokens, pages, table, required, scored_scratch, scored_required] : cases) {
        const auto got = paged_budget(resident, tokens, device::selected_kv_scratch_bytes);
        check(totalPageBytes(tokens) == pages && pageTableBytes(tokens) == table,
              "long KV page pool and aligned table");
        check(got.required() == required, "selected attention peak with reserve");
        bool rejected = false;
        try { got.check_resident_capacity(required - 1); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "selected attention capacity minus one rejected");
        got.check_resident_capacity(required);

        const auto scratch_bytes = device::scored_kv_scratch_bytes(tokens);
        check(scratch_bytes == scored_scratch, "four-head query, signed weights and visible scores");
        const auto scored = paged_budget(resident, tokens, scratch_bytes);
        check(scored.required() == scored_required, "scored attention peak with reserve");
        // Rewind without shrinking the physical page pool. Only the
        // visible scores change. Resident weights already include WK.
        for (std::size_t visible : {tokens, std::size_t{2049}, std::size_t{2048},
                                    std::size_t{1}, tokens}) {
            const auto replay = paged_budget(resident, tokens, device::scored_kv_scratch_bytes(visible));
            check(replay.weights == resident.weights &&
                  replay.required() == scored_required - (tokens - visible) * sizeof(float),
                  "shortened query charged for stale scores or duplicate WK");
        }
        rejected = false;
        try { scored.check_resident_capacity(scored_required - 1); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "scored attention capacity minus one rejected");
        scored.check_resident_capacity(scored_required);
    }
    for (auto n : {std::size_t{0}, kMaxTokens + 1, std::numeric_limits<std::size_t>::max()})
        check(oor([&] { device::scored_kv_scratch_bytes(n); }), "invalid score length rejected");
    check(device::scored_kv_scratch_bytes(1) == 34'908, "one visible score after rejection");

    DeviceBudget empty{0ULL, 0ULL, 0ULL, 0ULL};
    check(oor([&] { paged_budget(empty, 0, scratch); }), "zero capacity rejected");
    check(oor([&] { paged_budget(empty, static_cast<std::size_t>(kMaxTokens) + 1, scratch); }),
          "over-limit capacity rejected");

    DeviceBudget ws_over{0ULL, 0ULL, std::numeric_limits<std::uint64_t>::max() - 1000ULL, 0ULL};
    check(ovf([&] { paged_budget(ws_over, 16, 0); }), "workspace overflow rejected");

    DeviceBudget total_over{std::numeric_limits<std::uint64_t>::max(), 0ULL, 0ULL, 0ULL};
    check(ovf([&] { paged_budget(total_over, 16, 0); }), "total overflow rejected");

    DeviceBudget retry_base{weights, adapter, nonkv, reserve};
    check(oor([&] { paged_budget(retry_base, 0, scratch); }), "reject before retry");
    DeviceBudget retry_got = paged_budget(retry_base, 1024, scratch);
    check(same_budget(retry_got, expected(1024)), "retry after rejection mismatch");

    if (!ok) return 1;
    std::cout << "PASS\n";
    return 0;
}
