#pragma once

#include "dsa_select.hpp"
#include "kv_page_codec.hpp"
#include <array>
#include <charconv>
#include <cmath>
#include <istream>
#include <string>
#include <string_view>

namespace indexer_test {
// Q is captured before the final per-head dynamic round. Only the last
// query competes against the full prefix. Its four mixing weights stay FP32.
using Query = std::array<float, 516>;

// The last two positions straddle a page and compete for the last
// selected ID. A power-of-two scale rounds 1.05 and 1 to the same key.
inline float cutoff_peak(std::size_t token) {
    return token < kestrel::kDsaTopK - 1 ? 2.f : token == kestrel::kDsaTopK - 1 ? 1.f : 1.05f;
}

inline void check_cutoff(std::span<const float> scores,
                         std::span<const std::uint32_t> ids, bool replaced) {
    using namespace kestrel;
    if (scores.size() != kDsaTopK + 1 || ids.size() != kDsaTopK)
        throw std::runtime_error("wrong cutoff result size");
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const auto peak = i == kDsaTopK && !replaced ? 1.f : cutoff_peak(i);
        // Only component zero contributes. The peak always encodes to 448.
        const float key = (peak / 448.f) * 448.f;
        const auto expected = float(4.0 * key / std::sqrt(512.0));
        if (scores[i] != expected)
            throw std::runtime_error("cutoff score mismatch at position " + std::to_string(i));
    }
    for (std::size_t i = 0; i < ids.size(); ++i)
        if (ids[i] != i + (replaced && i == kDsaTopK - 1))
            throw std::runtime_error("cutoff selection mismatch at rank " + std::to_string(i));
}

inline Query read_last_query(std::istream& input, std::size_t count) {
    if (!count || count > kestrel::kDsaTopK)
        throw std::invalid_argument("invalid query count");
    Query q;
    for (std::size_t t = 0; t < count; ++t) {
        if (!input.read(reinterpret_cast<char*>(q.data()), q.size() * sizeof(float)))
            throw std::runtime_error("incomplete query at token " + std::to_string(t));
        for (float value : q)
            if (!std::isfinite(value))
                throw std::runtime_error("nonfinite query at token " + std::to_string(t));
    }
    if (input.peek() != std::char_traits<char>::eof() || input.bad())
        throw std::runtime_error("invalid query tail");
    for (std::size_t offset = 0; offset < 512; offset += 128) {
        auto head = std::span(q).subspan(offset, 128);
        float peak = 0;
        for (float v : head) peak = std::max(peak, std::abs(v));
        const float ratio = peak / 448.f;
        int exponent;
        const float fraction = std::frexp(ratio, &exponent);
        const float scale = ratio == 0 ? 0 :
            std::max(0x1p-126f, std::ldexp(1.f, exponent - (fraction == .5f)));
        for (auto& v : head) {
            using namespace kestrel::fp8_kv_detail;
            v = scale == 0 ? std::copysign(0.f, v) : decode(encode(v / scale)) * scale;
            if (!std::isfinite(v)) throw std::runtime_error("FP8 query overflow");
        }
    }
    return q;
}

// Raw K and S files contain no length field. Bind both to the original
// prompt count so equal, whole-row truncations cannot pass as a shorter run.
inline std::vector<kestrel::KvRow> read_keys(std::istream& keys, std::istream& scales,
                                             std::string_view count) {
    std::size_t n = 0;
    const auto end = count.data() + count.size();
    const auto parsed = std::from_chars(count.data(), end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !n || n > kestrel::kDsaTopK)
        throw std::invalid_argument("expected 1..2048 indexer rows");
    std::vector<kestrel::KvRow> rows(n);
    for (std::size_t t = 0; t < n; ++t) {
        auto& key = rows[t].dsa;
        std::array<float, 98> s;
        if (!keys.read(reinterpret_cast<char*>(key.data()), sizeof(key)) ||
            !scales.read(reinterpret_cast<char*>(s.data()), sizeof(s)))
            throw std::runtime_error("incomplete indexer capture at token " + std::to_string(t));
        // S[96] is the power-of-two alternative. Only S[97] describes
        // the direct page scale. Q and the alternative are checked by indexer12.py.
        std::array<std::uint8_t, 128> codes;
        if (kestrel::encode_fp8_kv(key, codes) != s.back())
            throw std::runtime_error("indexer page scale mismatch at token " + std::to_string(t));
    }
    if (keys.peek() != std::char_traits<char>::eof() || scales.peek() != std::char_traits<char>::eof()
        || keys.bad() || scales.bad())
        throw std::runtime_error("invalid indexer capture tail");
    return rows;
}
} // namespace indexer_test
