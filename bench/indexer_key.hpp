#pragma once

#include "checkpoint.hpp"
#include "dsa_select.hpp"
#include "fp8_kv.hpp"
#include "indexer_query.hpp"
#include "kv_page.hpp"
#include "tp1.hpp"

#include <bit>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <string_view>
#ifdef __CUDACC__
#include "l4_rank.cuh"
#endif

namespace bench {
using IndexHeads = std::array<double, 4>;

// Keep what() stable for offline callers. Only a failed row needs another
// device read to distinguish changed storage from a score discrepancy.
struct IndexScoreMismatch : std::runtime_error {
    std::size_t layer, position;
    float expected, actual, scale;
    std::array<std::uint8_t, 128> codes;

    IndexScoreMismatch(std::size_t slot, std::size_t token, std::size_t pos,
                       float ref, float got, float multiplier,
                       const std::array<std::uint8_t, 128>& key)
        : std::runtime_error("resident index mismatch slot=" + std::to_string(slot) +
              " query=" + std::to_string(token) + " position=" + std::to_string(pos)),
          layer(slot), position(pos), expected(ref), actual(got), scale(multiplier), codes(key) {}

    template<class Pool, class Copy>
    std::string diagnostic(Pool& pool, Copy copy) const {
        std::ostringstream text;
        text << what() << std::hex << " expected_bits=0x" << std::bit_cast<std::uint32_t>(expected)
             << " actual_bits=0x" << std::bit_cast<std::uint32_t>(actual) << std::dec;
        try {
            const auto loc = kestrel::locate(layer, position, position + 1);
            std::uint32_t physical;
            const auto table = pool.table();
            if (loc.page >= table.size()) return text.str() + " missing page";
            copy(&physical, table.data() + loc.page, sizeof(physical));
            text << " page=" << loc.page << " physical=" << physical;
            if (physical >= table.size()) return text.str() + " invalid page";
            const auto page = pool.page(physical);
            std::array<std::uint8_t, 128> device_codes;
            float device_scale;
            copy(device_codes.data(), page.data() + loc.offsets[2], device_codes.size());
            copy(&device_scale, page.data() + loc.offsets[5], sizeof(device_scale));
            const auto diff = std::mismatch(codes.begin(), codes.end(), device_codes.begin());
            if (diff.first != codes.end()) text << " key_byte=" << diff.first - codes.begin();
            else text << " key=match";
            text << " scale=" << (std::memcmp(&scale, &device_scale, sizeof(scale)) ? "mismatch" : "match");
        } catch (const std::exception& e) {
            text << " page readback failed: " << e.what();
        }
        return text.str();
    }
};

// Preserve the offline error contract and keep both positions for the
// resident log. An invalid device position is data, never a host index.
struct IndexRankMismatch : std::runtime_error {
    std::uint32_t expected, actual;

    IndexRankMismatch(std::size_t slot, std::size_t query, const char* field,
                      std::size_t rank, std::uint32_t ref, std::uint32_t got)
        : std::runtime_error("resident index mismatch slot=" + std::to_string(slot) +
              " query=" + std::to_string(query) + field + std::to_string(rank)),
          expected(ref), actual(got) {}

    std::string diagnostic() const {
        return std::string(what()) + " expected_position=" + std::to_string(expected) +
               " actual_position=" + std::to_string(actual);
    }
};

// Q traces retain their original FP32 layout. Keep the signed projection
// before narrowing, while the device query scratch is still available.
inline IndexHeads selected_query(std::span<const double, 516> projected, IndexQuery& query) {
    for (double v : projected)
        if (!std::isfinite(v) || std::abs(v) > std::numeric_limits<float>::max())
            throw std::runtime_error("nonfinite index query");
    std::copy(projected.begin(), projected.end(), query.begin());
    IndexHeads heads;
    std::copy_n(projected.begin() + 512, heads.size(), heads.begin());
    return heads;
}

// Keep only the host reference for the current request. Verify after the
// final write so a later layer overwriting a previous slot is observable.
class IndexReadback {
    struct Entry {
        std::array<std::uint8_t, 128> codes;
        float scale;
    };
    std::array<std::vector<Entry>, kestrel::kLayers> layers;
    // Full resident ranking must verify every causal prefix exactly once.
    // Page-only diagnostics and isolated last-row probes may skip queries.
    bool require_all_ranks;
    std::array<std::size_t, kestrel::kLayers> ranked{};

    // Put the four heads of a feature next to one another. Every visible
    // row reuses these same exact FP32 inputs widened to double.
    using QueryFeatures = std::array<IndexHeads, 128>;

    // Interleave independent rows to reuse each query feature. Keep each
    // dot in feature order, including cancellation at late positions.
    template<std::size_t N>
    static std::array<IndexHeads, N> key_dots(const Entry* rows, const QueryFeatures& query) {
        std::array<IndexHeads, N> dots{};
        for (std::size_t i = 0; i < query.size(); ++i)
            for (std::size_t r = 0; r < N; ++r) {
                // Round the scaled key to FP32 before widening for all four heads.
                const float key = kestrel::fp8_kv_detail::level(rows[r].codes[i]) * rows[r].scale;
                for (std::size_t h = 0; h < dots[r].size(); ++h)
                    dots[r][h] += double(key) * query[i][h];
            }
        // A nonfinite key contaminates every dot, even with a zero query.
        // Finite FP32 inputs cannot overflow a 128-term FP64 dot. Replay
        // only a failed row through the checked decoder for its exact error.
        for (std::size_t r = 0; r < N; ++r)
            if (!(rows[r].scale > 0) || !std::isfinite(dots[r][0])) {
                std::array<float, 128> key;
                kestrel::decode_fp8_kv(rows[r].codes, rows[r].scale, key);
            }
        return dots;
    }

    // Scores are finite and the history is nonempty. A strict order gives
    // K distinct positions. If exactly K-1 visible positions beat the last
    // one, none of them can be missing, including ties across the cutoff.
    template<class Scores>
    static void check_ranks(std::size_t layer, const char* field,
                            const Scores& values, std::span<const std::uint32_t> order) {
        const auto k = std::min(values.size(), kestrel::kDsaTopK);
        auto better = [&](std::uint32_t a, std::uint32_t b) {
            return values[a] == values[b] ? a < b : values[a] > values[b];
        };
        bool sorted = order.size() == k;
        for (std::size_t i = 0; sorted && i < k; ++i)
            sorted = order[i] < values.size() && (!i || better(order[i - 1], order[i]));
        if (sorted) {
            if (k == values.size()) return;
            std::size_t ahead = 0;
            for (std::uint32_t t = 0; t < values.size(); ++t)
                ahead += better(t, order.back());
            if (ahead == k - 1) return;
        }
        // An inversion or a missing winner can displace an earlier rank.
        // Reconstruct the expected prefix for the original first difference.
        std::vector<std::uint32_t> expected(values.size());
        std::iota(expected.begin(), expected.end(), 0u);
        std::partial_sort(expected.begin(), expected.begin() + k, expected.end(), better);
        const auto [ref, got] = std::mismatch(expected.begin(), expected.begin() + k,
                                               order.begin(), order.end());
        // The caller diagnoses an otherwise matching short or long prefix.
        if (ref != expected.begin() + k && got != order.end())
            throw IndexRankMismatch(layer, values.size() - 1, field,
                                    ref - expected.begin(), *ref, *got);
    }

    void require_prefix(std::size_t layer, std::size_t count) const {
        if (require_all_ranks && ranked.at(layer) != count)
            throw std::runtime_error("resident rank coverage slot=" + std::to_string(layer) +
                " expected=" + std::to_string(count) + " verified=" + std::to_string(ranked[layer]));
    }
public:
    explicit IndexReadback(bool require_all = false) : require_all_ranks(require_all) {}

    std::size_t verified_rows = 0;
    std::size_t verified_scores = 0;

    void append(std::size_t layer, std::size_t token, std::span<const float> key) {
        auto& rows = layers.at(layer);
        if (token != rows.size() || token >= kestrel::kMaxTokens)
            throw std::runtime_error("invalid resident index position");
        require_prefix(layer, token);
        Entry ref;
        ref.scale = kestrel::encode_fp8_kv(key, ref.codes);
        rows.push_back(ref);
    }

    // Validate every causal score before accepting the ranking. Use the
    // host-encoded projection, not the same bytes the device just read.
    void check_rank(std::size_t layer, const IndexQuery& query,
                    std::span<const float> scores, std::span<const std::uint32_t> ids,
                    const IndexHeads* heads = nullptr,
                    std::span<const std::uint32_t> exact_ids = {}) {
        const auto& rows = layers.at(layer);
        // Beyond the cutoff, even evicted rows need a score check.
        if (rows.empty())
            throw std::runtime_error("incomplete resident index rank slot=" + std::to_string(layer) +
                                     " empty history");
        auto require_size = [&](const char* what, std::size_t actual, std::size_t expected) {
            if (actual != expected)
                throw std::runtime_error("incomplete resident index rank slot=" + std::to_string(layer) +
                    " query=" + std::to_string(rows.size() - 1) + what +
                    std::to_string(std::min(actual, expected)) + " expected=" +
                    std::to_string(expected) + " actual=" + std::to_string(actual));
        };
        require_size(" position=", scores.size(), rows.size());
        require_size(" rank=", ids.size(), std::min(rows.size(), kestrel::kDsaTopK));
        require_prefix(layer, rows.size() - 1);
        auto fail = [&](const char* what, std::size_t i) {
            throw std::runtime_error("resident index mismatch slot=" + std::to_string(layer) +
                " query=" + std::to_string(rows.size() - 1) + what + std::to_string(i));
        };
        // The device rejects nonfinite inputs even on inactive heads.
        // Checking just the final score misses dots skipped by ReLU.
        for (std::size_t i = 0; i < query.size(); ++i)
            if (!std::isfinite(query[i])) fail(" word=", i);
        if (heads) {
            for (std::size_t h = 0; h < heads->size(); ++h) {
                const auto value = (*heads)[h];
                if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max() ||
                    std::bit_cast<std::uint32_t>(float(value)) != std::bit_cast<std::uint32_t>(query[512 + h]))
                    fail(" word=", 512 + h);
            }
        }
        auto mix = [&](const IndexHeads& dots) {
            double sum = 0;
            for (std::size_t h = 0; h < dots.size(); ++h) {
                if (dots[h] > 0) {
                    // Preserve the FP64 product rounding on hosts that
                    // contract multiply-add by default.
                    const volatile double term = dots[h] * (heads ? (*heads)[h] : query[512 + h]);
                    sum += term;
                }
            }
            return sum / std::sqrt(512.);
        };
        QueryFeatures features;
        for (std::size_t i = 0; i < features.size(); ++i)
            for (std::size_t h = 0; h < features[i].size(); ++h)
                features[i][h] = query[h * features.size() + i];
        auto score = [&](std::size_t t) { return mix(key_dots<1>(&rows[t], features).front()); };
        // Keep the unrounded host score for every candidate, including
        // rows outside the device's FP32 top-k.
        std::vector<double> exact;
        if (!exact_ids.empty()) {
            if (!heads) throw std::runtime_error("missing FP64 resident index heads");
            exact.reserve(rows.size());
        }
        auto check = [&](std::size_t t, double reference) {
            if (!std::isfinite(scores[t]) || scores[t] != float(reference))
                throw IndexScoreMismatch(layer, rows.size() - 1, t, float(reference),
                                         scores[t], rows[t].scale, rows[t].codes);
            if (!exact_ids.empty()) exact.push_back(reference);
        };
        constexpr std::size_t batch = 4;
        std::size_t pos = 0;
#ifdef __CUDACC__
        if (l4::enabled()) {
            static thread_local l4::Buffer reference;
            const auto gpu = reference.scores(rows, query.data(), heads ? heads->data() : nullptr);
            for (; pos < rows.size(); ++pos) {
                if (rows.size() <= 3 || rows.size() == kestrel::kDsaTopK + 1) {
                    if (gpu[pos] != score(pos)) fail(" GPU reference disagrees with CPU row=", pos);
                }
                check(pos, gpu[pos]);
            }
        }
#endif
        for (; pos + batch <= rows.size(); pos += batch) {
            std::array<IndexHeads, batch> dots;
            try {
                dots = key_dots<batch>(&rows[pos], features);
            } catch (const std::invalid_argument&) {
                // Replay this batch one row at a time so a later decode
                // error cannot hide an earlier score mismatch.
                break;
            }
            for (std::size_t r = 0; r < batch; ++r)
                check(pos + r, mix(dots[r]));
        }
        for (; pos < rows.size(); ++pos) check(pos, score(pos));
        check_ranks(layer, " rank=", scores, ids);
        if (!exact_ids.empty()) {
            check_ranks(layer, " fp64_rank=", exact, exact_ids);
            require_size(" fp64_rank=", exact_ids.size(), ids.size());
        } else if (heads) {
            // Rounding is monotone. Only FP32 ties can hide an FP64
            // inversion. Stable ordering puts every omitted cutoff tie
            // after the last retained position. Walk tied runs backwards
            // for the first displaced rank without a second score buffer.
            constexpr double none = -std::numeric_limits<double>::infinity();
            double best = none;
            const auto last = ids.back();
            for (std::size_t t = last + 1; t < scores.size(); ++t)
                if (scores[t] == scores[last]) best = std::max(best, score(t));
            auto first = ids.size();
            for (std::size_t r = ids.size(); r-- > 0;) {
                const auto value = scores[ids[r]];
                if (r + 1 < ids.size() && value != scores[ids[r + 1]]) best = none;
                if (best == none && (!r || value != scores[ids[r - 1]])) continue;
                const auto exact = score(ids[r]);
                if (exact < best) first = r;
                best = std::max(best, exact);
            }
            if (first != ids.size()) fail(" fp64_rank=", first);
        }
        ++ranked[layer];
        verified_scores += rows.size();
    }

    template<class CopyPage>
    void finish(CopyPage copy) {
        // Readback visits token first, then slot. The first shortest
        // history identifies the earliest missing key, even for slot 0.
        const auto [first, longest] = std::minmax_element(layers.begin(), layers.end(),
            [](const auto& a, const auto& b) { return a.size() < b.size(); });
        const auto count = longest->size();
        if (first->size() != count)
            throw std::runtime_error("incomplete resident index layers slot=" +
                std::to_string(first - layers.begin()) + " token=" + std::to_string(first->size()) +
                " expected=" + std::to_string(count));
        if (!count) return;
        for (std::size_t l = 0; l < layers.size(); ++l) require_prefix(l, count);
        std::vector<std::uint8_t> page(kestrel::kPageBytes);
        for (std::size_t t = 0; t < count; ++t) {
            if (t % kestrel::kPageTokens == 0)
                copy(t / kestrel::kPageTokens, std::span<std::uint8_t>(page));
            for (std::size_t l = 0; l < layers.size(); ++l) {
                const auto& ref = layers[l][t];
                const auto offsets = kestrel::locate(l, t, count).offsets;
                const auto* codes = page.data() + offsets[2];
                const auto mismatch = std::mismatch(ref.codes.begin(), ref.codes.end(), codes);
                if (mismatch.first != ref.codes.end() ||
                    std::memcmp(&ref.scale, page.data() + offsets[5], sizeof(float)) != 0)
                    throw std::runtime_error("resident index mismatch slot=" + std::to_string(l) +
                        " token=" + std::to_string(t) + (mismatch.first == ref.codes.end() ?
                        " scale" : " byte=" + std::to_string(mismatch.second - codes)));
            }
        }
        verified_rows += count;
        for (auto& rows : layers) rows.clear();
        ranked.fill(0);
    }
};

// The diagnostic capture follows the prefix limit, independently of KV capacity.
template<std::size_t Columns>
struct IndexerRows {
    std::vector<float> values;

    void append(std::size_t position, const std::vector<float>& row) {
        if (row.size() != Columns || position >= kestrel::kDsaTopK || position * Columns != values.size())
            throw std::runtime_error("invalid indexer trace position");
        for (float value : row)
            if (!std::isfinite(value)) throw std::runtime_error("nonfinite indexer input");
        values.insert(values.end(), row.begin(), row.end());
    }

    std::size_t bytes(std::size_t rows) const {
        if (!rows || rows > kestrel::kDsaTopK || values.size() != rows * Columns)
            throw std::runtime_error("incomplete indexer trace");
        return values.size() * sizeof(float);
    }
};

// Capture the FP32 reader and unrounded K, Q and mixing weights in slot
// order. Position here spans resets, since the verifier compares requests.
constexpr std::size_t projection_words = 3072 + 128 + 516;

// Unlike KV storage, projection rows are not reclaimed at reset. A stepped
// request may cancel at its first prediction, so only its prompt is mandatory.
// IndexerRows::append still checks every row actually fed back after "next".
inline void check_projection_capacity(std::span<const int> tokens, std::size_t predictions,
                                      bool stepped) {
    constexpr auto limit = kestrel::kDsaTopK / kestrel::kLayers;
    const auto feedback = stepped || !predictions ? 0 : predictions - 1;
    auto required = feedback; // One sequence plus one more for each reset.
    for (int token : tokens) {
        const auto extra = token == -1 ? feedback : 1;
        if (required > limit || extra > limit - required)
            throw std::invalid_argument("projection capture exceeds row limit");
        required += extra;
    }
}

inline void append_projection(IndexerRows<projection_words>& trace, std::size_t slot,
                              std::vector<float> reader, std::span<const float> key,
                              std::span<const float> query) {
    const auto row = trace.values.size() / projection_words;
    if (slot != row % kestrel::kLayers || reader.size() != 3072 ||
        key.size() != 128 || query.size() != 516)
        throw std::runtime_error("invalid resident projection layout");
    reader.insert(reader.end(), key.begin(), key.end());
    reader.insert(reader.end(), query.begin(), query.end());
    trace.append(row, reader);
}

// The key branch uses unscaled BF16, unlike the query projection.
// Validate the complete set before opening any of the three ranges.
inline std::uint64_t indexer_key_bytes(const std::map<std::string, kestrel::Tensor>& tensors,
                                       const std::string& prefix) {
    auto bytes = [&](const char* suffix, std::vector<std::uint64_t> shape) {
        const auto name = prefix + suffix;
        const auto& t = tensors.at(name);
        std::uint64_t expected = sizeof(std::uint16_t);
        for (auto extent : shape) expected *= extent;
        if (t.dtype != "BF16" || t.shape != shape || !t.scale.empty() || t.size != expected)
            throw std::runtime_error("invalid indexer key layout: " + name);
        return expected;
    };
    return kestrel::sum_device_bytes({bytes("wk.weight", {128, 3072}),
                                      bytes("k_norm.weight", {128}),
                                      bytes("k_norm.bias", {128})});
}

// Map the page's compact attention slots back to original checkpoint
// layers. These are views of already resident weights, not new allocations.
inline auto resident_key_prefixes(const std::map<std::string, kestrel::Tensor>& tensors,
                                  std::string_view pattern) {
    std::array<std::string, kestrel::kLayers> prefixes;
    std::size_t slot = 0;
    for (std::size_t source = 0; source < pattern.size(); ++source) {
        if (pattern[source] != '*') continue;
        auto& prefix = prefixes.at(slot++);
        prefix = "layers." + std::to_string(source) + ".attention.indexer.";
        indexer_key_bytes(tensors, prefix);
    }
    if (slot != prefixes.size()) throw std::invalid_argument("missing resident indexer slots");
    return prefixes;
}

inline std::uint64_t indexer_query_bytes(const std::map<std::string, kestrel::Tensor>& tensors,
                                         const std::string& prefix) {
    const auto scales = prefix + "wq_b.qscale_weight";
    auto bytes = [&](const char* suffix, std::vector<std::uint64_t> shape,
                     const char* dtype = "BF16", const std::string& scale = {}) {
        const auto name = prefix + suffix;
        const auto& t = tensors.at(name);
        std::uint64_t expected = name == scales ? sizeof(float) : sizeof(std::uint16_t);
        for (auto extent : shape) expected *= extent;
        if (t.dtype != dtype || t.shape != shape || t.size != expected || t.scale != scale)
            throw std::runtime_error("invalid indexer query layout: " + name);
        return expected;
    };
    return kestrel::sum_device_bytes({bytes("q_input_norm.weight", {3072}),
                                      bytes("q_input_norm.bias", {3072}),
                                      bytes("weights_proj.weight", {4, 3072}),
                                      bytes("wq_b.weight", {512, 3072}, "BF16", scales),
                                      bytes("wq_b.qscale_weight", {512, 96}, "F32")});
}
} // namespace bench
