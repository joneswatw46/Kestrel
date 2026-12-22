// Synthetic cutoff counterexample from indexer12.py. This does not decide
// which scale the model requires. Only the stored index key changes.
#include "dsa_select.hpp"
#include "kv_page_codec.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using namespace kestrel;

void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected DSA key scale or cutoff");
}

constexpr std::size_t length = 2049;
constexpr std::size_t layer = 1;

float peak(std::size_t token) {
    return token < 2047 ? 2.f : token == 2047 ? 1.f : 1.05f;
}

// Independent of the page codec. For these three positive peaks, rounding
// peak/448 up to a power of two gives 1/128 or 1/256. The normalized
// values 256 and 268.8 are both below 272, halfway from E4M3 256 to 288.
float pow2_reference(float value) {
    const float scale = std::exp2(std::ceil(std::log2(value / 448.f)));
    check(value / scale >= 256.f && value / scale < 272.f);
    return 256.f * scale;
}

// Only the first head contributes: query[0] = 2, head weight = 2.
float score(float key) {
    return 4.f * key / std::sqrt(512.f);
}
} // namespace

int main() {
    std::vector<std::uint8_t> storage(totalPageBytes(length));
    auto page = [&](std::size_t i) {
        return std::span(storage).subspan(i * kPageBytes, kPageBytes);
    };
    for (std::size_t t = 0; t < length; ++t) {
        KvRow row;
        row.dsa[0] = peak(t);
        const auto p = t / kPageTokens;
        store_row(page(p), p, layer, t, length, row);
    }

    std::vector<float> reference(length), replay(length);
    for (std::size_t t = 0; t < length; ++t) {
        const auto loc = locate(layer, t, length);
        auto bytes = page(loc.page);
        float scale;
        std::memcpy(&scale, bytes.data() + loc.offsets[5], sizeof scale);
        check(bytes[loc.offsets[2]] == 0x7e && scale == peak(t) / 448.f);
        const auto row = load_row(bytes, loc.page, layer, t, length);
        check(std::abs(row.dsa[0] - peak(t)) < 1e-6f);
        replay[t] = score(row.dsa[0]);
        reference[t] = score(pow2_reference(peak(t)));
    }
    check(reference[2047] == reference[2048] && replay[2047] < replay[2048]);
    const auto tied = select_dsa_positions(reference, 2048);
    const auto distinct = select_dsa_positions(replay, 2048);
    check(tied.size() == 2048 && distinct.size() == 2048);
    for (std::size_t i = 0; i < 2047; ++i) check(tied[i] == i && distinct[i] == i);
    check(tied.back() == 2047 && distinct.back() == 2048);
}
