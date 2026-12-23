// Synthetic cutoff counterexample from indexer12.py. This does not decide
// which scale the model requires. Only the stored index key changes.
#include "dsa_select.hpp"
#include "dsa_score.cuh"
#include "kv_page_codec.hpp"
#include "indexer_page.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
using namespace kestrel;

void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected DSA key scale or cutoff");
}

constexpr std::size_t length = 2049;
constexpr std::size_t layer = 1;

using indexer_test::cutoff_peak;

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
    return float(4.0 * key / std::sqrt(512.0));
}

void capture_test() {
    std::array<float, 128> key{};
    std::array<float, 98> scale{};
    auto bytes = [](const auto& data) {
        return std::string(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    };
    indexer_test::Query query{};
    auto first = bytes(query);
    query[0] = -336.f;
    query[127] = 1.0625f;
    query[128] = 112.f;
    query[256] = -0.f;
    query[511] = 449.f;
    query[512] = -1.0625f;
    query[515] = .123f;
    const auto capture = first + bytes(query);
    std::istringstream stream(capture);
    auto last = indexer_test::read_last_query(stream, 2);
    query[0] = -320.f;
    query[127] = 1.f;
    query[511] = 448.f;
    check(last == query && std::signbit(last[256]));
    auto reject_query = [](std::string raw) {
        std::istringstream bad(raw);
        try { indexer_test::read_last_query(bad, 2); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("accepted invalid query capture");
    };
    reject_query(first);
    reject_query(capture.substr(0, capture.size() - 1));
    reject_query(capture + 'x');
    query[515] = INFINITY;
    reject_query(bytes(query) + first);
    query[515] = NAN;
    reject_query(first + bytes(query));
    scale[97] = 1.f;
    auto keys = bytes(key);
    auto scales = bytes(scale);
    key.back() = -336.f;
    scale[96] = 1.f;
    scale[97] = .75f;
    keys += bytes(key);
    scales += bytes(scale);
    auto read = [](const std::string& k, const std::string& s, const char* count) {
        std::istringstream ks(k), ss(s);
        return indexer_test::read_keys(ks, ss, count);
    };
    const auto rows = read(keys, scales, "2");
    check(rows.size() == 2 && rows[0].dsa.back() == 0 && rows[1].dsa == key);
    auto reject = [&](const std::string& k, const std::string& s, const char* n) {
        try { read(k, s, n); }
        catch (const std::invalid_argument&) { return; }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("accepted invalid indexer capture");
    };
    for (auto n : {"0", "1", "2x", "3", "2049"}) reject(keys, scales, n);
    reject(keys + 'x', scales, "2");
    reject(keys, scales + 'x', "2");
    reject(keys.substr(0, keys.size() - 1), scales, "2");
    reject(keys, scales.substr(0, scales.size() - 1), "2");
    std::swap(scale[96], scale[97]);
    reject(keys, scales.substr(0, scales.size() / 2) + bytes(scale), "2");
}

void head_capture_test() {
    // One active component reproduces the one-ULP score gap in the
    // three-row replay. This is a synthetic weight, not a captured tensor.
    const indexer_test::Heads source{0x1.93daed7c6c914p+6, -0., -1., 1. + 0x1p-25};
    indexer_test::Query q{};
    for (std::size_t h = 0; h < source.size(); ++h) q[512 + h] = float(source[h]);
    auto bytes = [](const indexer_test::Heads& weights) {
        return std::string(reinterpret_cast<const char*>(weights.data()), 4 * sizeof(double));
    };
    std::istringstream input(bytes(source));
    const auto heads = indexer_test::read_heads(input, q);
    check(heads == source && std::signbit(heads[1]));
    check(float(heads[0] / std::sqrt(512.)) == 4.462011337280273f);
    check(float(q[512] / std::sqrt(512.)) == 4.462011814117432f);
    auto reject = [&](std::string raw) {
        std::istringstream bad(raw);
        try { indexer_test::read_heads(bad, q); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("accepted invalid FP64 weights");
    };
    reject(bytes(source).substr(0, 31));
    reject(bytes(source) + 'x');
    auto changed = source;
    changed[1] = 0.;
    reject(bytes(changed));
    for (std::size_t h = 0; h < source.size(); ++h) {
        for (double value : {2., double(NAN), double(INFINITY), -double(INFINITY),
                             0x1p128, -0x1p128}) {
            changed = source;
            changed[h] = value;
            reject(bytes(changed));
        }
    }
}

void signed_heads() {
    using device::kv_detail::add_head;
    for (double weight : {1. / 3., 1. + 0x1p-52}) {
        const double first = weight < 1. ? add_head(0., 1., 1.) : add_head(0., weight, 3.);
        check(add_head(first, -weight, 3.) == 0.);
        check(float(std::fma(-weight, 3., first) / std::sqrt(512.)) != 0.f);
    }
}

void ordered_dot() {
    using device::kv_detail::score_row;
    // All components survive E4M3 round trips. The warp tree used to
    // cancel lanes 0 and 2 before adding the small value from lane 1.
    constexpr float scale = 0x1.000002p0f;
    std::array<float, 128> key{};
    key[0] = 448.f * scale;
    key[1] = 0x1p-9f * scale;
    key[2] = -key[0];
    std::array<std::uint8_t, 128> codes;
    check(encode_fp8_kv(key, codes) == scale);
    std::array<float, 128> decoded;
    decode_fp8_kv(codes, scale, decoded);
    check(key == decoded);
    bench::IndexQuery q{};
    q[0] = q[2] = 448.f;
    q[1] = 0x1p-9f;
    auto rounded = q;
    bench::round_index_query(rounded);
    check(q == rounded);
    const double tree = double(q[1]) * key[1] / std::sqrt(512.);
    const double ordered = 0x1p-18 / std::sqrt(512.);
    check(float(tree) == 0x1.6a09eap-23f && float(ordered) == 0x1.6a09e6p-23f);
    indexer_test::Heads weights{1., 0., 0., 0.};
    auto exact = [&] { return score_row<double>(codes.data(), scale, q.data(), weights.data()); };
    check(exact() == ordered);
    check(score_row<float>(codes.data(), scale, q.data(), weights.data()) == float(ordered));
    check(std::isinf(score_row<float>(codes.data(), 0.f, q.data(), weights.data())));
    weights[3] = NAN;
    check(std::isinf(exact()));
    weights[3] = 0.;
    q[511] = INFINITY;
    check(std::isinf(exact()));
    q[511] = 0.f;
    codes[127] = 0xff;
    check(std::isinf(exact()));
    codes[127] = 0;
    check(exact() == ordered);
}

void query_overflow_retry() {
    for (std::size_t last = 127; last < 512; last += 128) {
        bench::IndexQuery q{};
        q[0] = 1.0625f;
        q[1] = -0.f;
        q[last] = std::numeric_limits<float>::max();
        q[515] = -1.0625f;
        const auto raw = q;
        try {
            bench::round_index_query(q);
            throw std::logic_error("accepted overflowing FP8 query");
        } catch (const std::runtime_error&) {
            check(std::memcmp(raw.data(), q.data(), q.size() * sizeof(float)) == 0);
        }
        q[last] = 0;
        bench::round_index_query(q);
        check(q[0] == 1.f && std::signbit(q[1]) && q[515] == raw[515]);
    }
}
} // namespace

int main() {
    capture_test();
    head_capture_test();
    signed_heads();
    ordered_dot();
    query_overflow_retry();
    std::vector<std::uint8_t> storage(totalPageBytes(length));
    auto page = [&](std::size_t i) {
        return std::span(storage).subspan(i * kPageBytes, kPageBytes);
    };
    for (std::size_t t = 0; t < length; ++t) {
        KvRow row;
        row.dsa[0] = cutoff_peak(t);
        const auto p = t / kPageTokens;
        store_row(page(p), p, layer, t, length, row);
    }

    std::vector<float> reference(length), replay(length);
    for (std::size_t t = 0; t < length; ++t) {
        const auto loc = locate(layer, t, length);
        auto bytes = page(loc.page);
        float scale;
        std::memcpy(&scale, bytes.data() + loc.offsets[5], sizeof scale);
        check(bytes[loc.offsets[2]] == 0x7e && scale == cutoff_peak(t) / 448.f);
        const auto row = load_row(bytes, loc.page, layer, t, length);
        check(std::abs(row.dsa[0] - cutoff_peak(t)) < 1e-6f);
        replay[t] = score(row.dsa[0]);
        reference[t] = score(pow2_reference(cutoff_peak(t)));
    }
    check(reference[2047] == reference[2048] && replay[2047] < replay[2048]);
    const auto tied = select_dsa_positions(reference, 2048);
    const auto distinct = select_dsa_positions(replay, 2048);
    check(tied.size() == 2048 && distinct.size() == 2048);
    for (std::size_t i = 0; i < 2047; ++i) check(tied[i] == i && distinct[i] == i);
    check(tied.back() == 2047 && distinct.back() == 2048);
    indexer_test::check_cutoff(reference, tied, false);
    indexer_test::check_cutoff(replay, distinct, true);
    auto reject = [&](const auto& values, const auto& ids) {
        try { indexer_test::check_cutoff(values, ids, true); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("accepted wrong cutoff result");
    };
    reject(replay, tied);
    reject(reference, distinct);
    reject(std::span(replay).first(2048), distinct);
    reject(replay, std::span(distinct).first(2047));
}
