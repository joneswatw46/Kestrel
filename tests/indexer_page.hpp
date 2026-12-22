#pragma once

#include "dsa_select.hpp"
#include "kv_page_codec.hpp"
#include <array>
#include <charconv>
#include <istream>
#include <string>
#include <string_view>

namespace indexer_test {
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
