#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include "kv_page.hpp"
#include "fp8_kv.hpp"

namespace kestrel {
struct KvRow {
    std::array<float, 256> k{}, v{};
    std::array<float, 128> dsa{};
};

inline void store_row(std::span<std::uint8_t> page, std::size_t page_no,
                      std::size_t layer, std::size_t token, std::size_t len,
                      const KvRow& row) {
    if (page.size() != kPageBytes) throw std::invalid_argument("page size");
    auto loc = locate(layer, token, len);
    if (loc.page != page_no) throw std::invalid_argument("page no");

    std::array<std::uint8_t, 256> kb{}, vb{};
    std::array<std::uint8_t, 128> db{};
    float ks = encode_fp8_kv(row.k, kb);
    float vs = encode_fp8_kv(row.v, vb);
    float ds = encode_fp8_kv(row.dsa, db);

    std::memcpy(page.data() + loc.offsets[0], kb.data(), kb.size());
    std::memcpy(page.data() + loc.offsets[1], vb.data(), vb.size());
    std::memcpy(page.data() + loc.offsets[2], db.data(), db.size());
    std::memcpy(page.data() + loc.offsets[3], &ks, sizeof ks);
    std::memcpy(page.data() + loc.offsets[4], &vs, sizeof vs);
    std::memcpy(page.data() + loc.offsets[5], &ds, sizeof ds);
}

inline KvRow load_row(std::span<const std::uint8_t> page, std::size_t page_no,
                      std::size_t layer, std::size_t token, std::size_t len) {
    if (page.size() != kPageBytes) throw std::invalid_argument("page size");
    auto loc = locate(layer, token, len);
    if (loc.page != page_no) throw std::invalid_argument("page no");

    KvRow row{};
    float ks{}, vs{}, ds{};
    std::memcpy(&ks, page.data() + loc.offsets[3], sizeof ks);
    std::memcpy(&vs, page.data() + loc.offsets[4], sizeof vs);
    std::memcpy(&ds, page.data() + loc.offsets[5], sizeof ds);

    decode_fp8_kv(std::span<const std::uint8_t>(page.data() + loc.offsets[0], 256), ks, row.k);
    decode_fp8_kv(std::span<const std::uint8_t>(page.data() + loc.offsets[1], 256), vs, row.v);
    decode_fp8_kv(std::span<const std::uint8_t>(page.data() + loc.offsets[2], 128), ds, row.dsa);
    return row;
}
}
