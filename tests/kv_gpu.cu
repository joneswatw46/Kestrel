#include "kv_page.cuh"
#include "kv_read.cuh"
#include "kv_page_codec.hpp"
#include "kv_storage.cuh"
#include "indexer_page.hpp"
#include "dsa_score.cuh"
#include "dsa_select.cuh"
#include "sm120.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace kestrel;
using device::check;
using device::KvReduction;
enum class InputRow { floats, dense, projected };

// Keep complete CPU mirrors of the touched pages and adjacent guards.
// The pool has a real final page, but no full-length host cache is needed.
template<KvReduction Reduction>
struct Fixture {
    std::map<std::size_t, std::vector<std::uint8_t>> expected;
    device::Buffer k{256 * sizeof(double)}, v{256 * sizeof(double)},
                   dsa{128 * sizeof(double)}, accepted{sizeof(int)};
    device::KvStorage pool;

    explicit Fixture(std::size_t capacity = kMaxTokens)
        : pool(capacity, {0, 0, 0, 256u << 20}) {
        verify_table();
        if (capacity != kMaxTokens) return;
        for (unsigned number : {0u, 1u, 2u, 126u, 127u, 128u, 129u, 16382u, 16383u})
            seed(number);
    }

    void seed(std::size_t number) {
        auto& bytes = expected[number];
        bytes.assign(kPageBytes, static_cast<std::uint8_t>(0xa5 ^ number));
        check(cudaMemcpy(pool.page(number).data(), bytes.data(), kPageBytes, cudaMemcpyHostToDevice));
    }

    void verify_table() {
        const auto table = pool.table();
        const auto count = (pool.capacity() + kPageTokens - 1) / kPageTokens;
        const auto table_bytes = (count * sizeof(std::uint32_t) + kAlign - 1) / kAlign * kAlign;
        if (table.size() != count || pool.pages().size() != count * kPageBytes ||
            pool.allocation_bytes() != pool.pages().size() + table_bytes ||
            (pool.capacity() == kMaxTokens && (count != 16384 || table_bytes != 65536)) ||
            reinterpret_cast<std::uintptr_t>(table.data()) % kAlign ||
            reinterpret_cast<const std::uint8_t*>(table.data()) != pool.pages().data() + pool.pages().size())
            throw std::runtime_error("invalid GPU KV table layout");
        std::vector<std::uint32_t> indices(table.size());
        check(cudaMemcpy(indices.data(), table.data(), table.size_bytes(), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < indices.size(); ++i) {
            auto page = pool.page(i);
            if (indices[i] != i || page.size() != kPageBytes ||
                reinterpret_cast<std::uintptr_t>(page.data()) % kAlign ||
                page.data() != pool.pages().data() + indices[i] * kPageBytes)
                throw std::runtime_error("invalid GPU KV mapping at page " + std::to_string(i));
        }
    }

    void reject_layout(std::size_t size, std::size_t number, std::size_t token) {
        try {
            device::store_kv_row<Reduction>(pool.page(number).first(size), number, 0, token, kMaxTokens,
                                 reinterpret_cast<float*>(k.ptr), reinterpret_cast<float*>(v.ptr),
                                 reinterpret_cast<float*>(dsa.ptr), reinterpret_cast<int*>(accepted.ptr));
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("accepted invalid GPU page layout");
    }

    // Read from the actual destination, without uploading the CPU mirror.
    void verify_previous(std::size_t layer, std::size_t token, const KvRow& old) {
        const auto number = token / kPageTokens;
        // Reuse the completed write's inputs, poisoning all output lanes.
        check(cudaMemset(k.ptr, 0xff, sizeof(old.k)));
        check(cudaMemset(v.ptr, 0xff, sizeof(old.v)));
        check(cudaMemset(dsa.ptr, 0xff, sizeof(old.dsa)));
        check(cudaMemset(accepted.ptr, 0, sizeof(int)));
        device::load_kv_row(pool.page(number), number, layer, token, pool.capacity(),
                            reinterpret_cast<float*>(k.ptr), reinterpret_cast<float*>(v.ptr),
                            reinterpret_cast<float*>(dsa.ptr), reinterpret_cast<int*>(accepted.ptr));
        int status = 0;
        check(cudaMemcpy(&status, accepted.ptr, sizeof(status), cudaMemcpyDeviceToHost));
        if (status != 1) throw std::runtime_error("unreadable KV row at token " + std::to_string(token));
        auto verify = [&](const char* name, const device::Buffer& src, const auto& values) {
            std::array<float, 256> actual;
            check(cudaMemcpy(actual.data(), src.ptr, values.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < values.size(); ++i)
                if (std::memcmp(&actual[i], &values[i], sizeof(float)))
                    throw std::runtime_error("previous KV mismatch at layer " + std::to_string(layer) +
                                             ", token " + std::to_string(token) + ", " + name +
                                             " lane " + std::to_string(i));
        };
        verify("K", k, old.k);
        verify("V", v, old.v);
        verify("DSA", dsa, old.dsa);
    }

    template<InputRow Input = InputRow::floats>
    void write(std::size_t layer, std::size_t token, const KvRow& row, bool valid = true) {
        const auto number = token / kPageTokens;
        KvRow old;
        if (!valid) old = load_row(expected.at(number), number, layer, token, pool.capacity());
        bool cpu = true;
        try {
            store_row(expected.at(number), number, layer, token, pool.capacity(), row);
        } catch (const std::invalid_argument&) {
            cpu = false;
        }
        if (cpu != valid) throw std::runtime_error("unexpected CPU verdict");
        int status = -1;
        check(cudaMemcpy(accepted.ptr, &status, sizeof(status), cudaMemcpyHostToDevice));
        if constexpr (Input != InputRow::floats) {
            auto widen = [](device::Buffer& dst, const auto& src) {
                std::array<double, 256> values;
                std::copy(src.begin(), src.end(), values.begin());
                if constexpr (Input == InputRow::projected) {
                    // Nudge the midpoint, keeping the maximum exactly
                    // 448 so even a faulty double scale would stay 1.
                    for (std::size_t i = 0; i < src.size(); ++i)
                        if (values[i] == 1.0625)
                            values[i] = std::nextafter(values[i], 2.);
                }
                check(cudaMemcpy(dst.ptr, values.data(), src.size() * sizeof(double), cudaMemcpyHostToDevice));
                return reinterpret_cast<const double*>(dst.ptr);
            };
            if constexpr (Input == InputRow::dense)
                device::store_short_kv<Reduction>(pool.page(number), number, layer, token, 2048,
                    widen(k, row.k), widen(v, row.v), reinterpret_cast<int*>(accepted.ptr));
            else
                device::store_projected_kv<Reduction>(pool.page(number), number, layer, token, pool.capacity(),
                    widen(k, row.k), widen(v, row.v), widen(dsa, row.dsa), reinterpret_cast<int*>(accepted.ptr));
        } else {
            auto upload = [](device::Buffer& dst, const auto& src) {
                check(cudaMemcpy(dst.ptr, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
                return reinterpret_cast<const float*>(dst.ptr);
            };
            device::store_kv_row<Reduction>(pool.page(number), number, layer, token, pool.capacity(),
                upload(k, row.k), upload(v, row.v), upload(dsa, row.dsa),
                reinterpret_cast<int*>(accepted.ptr));
        }
        check(cudaMemcpy(&status, accepted.ptr, sizeof(status), cudaMemcpyDeviceToHost));
        if (status != int(valid)) throw std::runtime_error("unexpected GPU verdict");
        std::vector<std::uint8_t> actual(kPageBytes);
        for (const auto& [id, bytes] : expected) {
            check(cudaMemcpy(actual.data(), pool.page(id).data(), kPageBytes, cudaMemcpyDeviceToHost));
            const auto mismatch = std::mismatch(actual.begin(), actual.end(), bytes.begin());
            if (mismatch.first != actual.end())
                throw std::runtime_error("GPU KV mismatch at layer " + std::to_string(layer) +
                                         ", token " + std::to_string(token) + ", page " +
                                         std::to_string(id) + ", byte " +
                                         std::to_string(mismatch.first - actual.begin()));
        }
        if (!valid) verify_previous(layer, token, old);
    }
};

struct Ranking {
    std::vector<float> scores;
    std::vector<std::uint32_t> order;
};

// Rank the last captured query directly against the newly written pages.
// Do not feed host-decoded keys or host scores back into the device.
Ranking rank_pages(device::KvStorage& pool, std::size_t layer, const indexer_test::Query& query,
                   const indexer_test::Heads* weights = nullptr) {
    const auto n = pool.capacity(); // every row in this fixture has been written
    const auto selected = std::min(n, kDsaTopK);
    constexpr std::size_t offset = 512 * sizeof(float);
    static_assert(offset % alignof(double) == 0);
    device::Buffer q(offset + 4 * (weights ? sizeof(double) : sizeof(float))), scores(n * sizeof(float)),
                   ids(selected * sizeof(std::uint32_t)), status(sizeof(int));
    check(cudaMemcpy(q.ptr, query.data(), weights ? offset : query.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    check(cudaMemset(scores.ptr, 0xff, n * sizeof(float)));
    check(cudaMemset(ids.ptr, 0xff, selected * sizeof(std::uint32_t)));
    check(cudaMemset(status.ptr, 0, sizeof(int)));
    auto* heads = reinterpret_cast<const float*>(q.ptr);
    std::span<float> values{reinterpret_cast<float*>(scores.ptr), n};
    if (weights) {
        check(cudaMemcpy(q.ptr + offset, weights->data(), weights->size() * sizeof(double),
                         cudaMemcpyHostToDevice));
        device::score_dsa<double>(pool.pages(), layer, n - 1, pool.table(), {heads, 512},
                                  {reinterpret_cast<const double*>(q.ptr + offset), 4}, values);
    } else {
        device::score_dsa(pool.pages(), layer, n - 1, pool.table(),
                          {heads, 512}, {heads + 512, 4}, values);
    }
    device::select_dsa(values, n - 1, {reinterpret_cast<std::uint32_t*>(ids.ptr), selected},
                       reinterpret_cast<int*>(status.ptr));
    int accepted = 0;
    check(cudaMemcpy(&accepted, status.ptr, sizeof(int), cudaMemcpyDeviceToHost));
    if (accepted != 1) throw std::runtime_error("invalid indexer scores");
    Ranking result;
    result.scores.resize(n);
    result.order.resize(selected);
    check(cudaMemcpy(result.scores.data(), scores.ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(result.order.data(), ids.ptr, selected * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    if (result.order != select_dsa_positions(result.scores, n - 1))
        throw std::runtime_error("indexer device order disagrees with device scores");
    return result;
}

// A fused second term would give row 1 a positive residual and move
// it ahead of row 0. Keep the original double head weights on the GPU.
template<KvReduction Reduction>
void exercise_signed_heads() {
    Fixture<Reduction> f(2);
    f.seed(0);
    KvRow row;
    row.dsa.back() = 448.f;
    f.write(0, 0, row);
    row.dsa[0] = 1.f;
    f.write(0, 1, row);
    indexer_test::Query q{};
    q[0] = 1.f;
    q[128] = 3.f;
    const indexer_test::Heads weights{1., -1. / 3., 0., 0.};
    const auto result = rank_pages(f.pool, 0, q, &weights);
    if (result.scores != std::vector<float>{0.f, 0.f} ||
        result.order != std::vector<std::uint32_t>{0, 1})
        throw std::runtime_error("incorrect signed DSA head cancellation");
}

// Check the same non-associative row in the full FP32 path and in a
// one-element FP64 tile starting at absolute position 1.
template<KvReduction Reduction>
void exercise_ordered_dot() {
    Fixture<Reduction> f(2);
    f.seed(0);
    KvRow row;
    f.write(0, 0, row);
    constexpr float scale = 0x1.000002p0f;
    row.dsa[0] = 448.f * scale;
    row.dsa[1] = 0x1p-9f * scale;
    row.dsa[2] = -row.dsa[0];
    f.write(0, 1, row);
    indexer_test::Query query{};
    query[0] = query[2] = 448.f;
    query[1] = 0x1p-9f;
    const indexer_test::Heads weights{1., 0., 0., 0.};
    const auto result = rank_pages(f.pool, 0, query, &weights);
    const double expected = 0x1p-18 / std::sqrt(512.);
    if (result.scores != std::vector<float>{0.f, float(expected)} ||
        result.order != std::vector<std::uint32_t>{1, 0})
        throw std::runtime_error("incorrect ordered FP32 DSA score");
    device::Buffer q(512 * sizeof(float)), heads(sizeof(weights)), score(sizeof(double));
    check(cudaMemcpy(q.ptr, query.data(), 512 * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(heads.ptr, weights.data(), sizeof(weights), cudaMemcpyHostToDevice));
    device::score_dsa<double, double>(f.pool.pages(), 0, 1, f.pool.table(),
        {reinterpret_cast<const float*>(q.ptr), 512}, {reinterpret_cast<const double*>(heads.ptr), 4},
        {reinterpret_cast<double*>(score.ptr), 1}, nullptr, 1);
    double actual;
    check(cudaMemcpy(&actual, score.ptr, sizeof(actual), cudaMemcpyDeviceToHost));
    if (actual != expected) throw std::runtime_error("incorrect ordered FP64 DSA tile");
}

// Unlike the short capture, the first row on the 129th page must
// displace an older row. Check a tie, a failed overwrite and a retry
// on the same device allocation without uploading a host page image.
template<KvReduction Reduction>
void exercise_cutoff() {
    constexpr std::size_t layer = 1;
    Fixture<Reduction> f(kDsaTopK + 1);
    for (std::size_t t = 0; t <= kDsaTopK; ++t) {
        if (t % kPageTokens == 0) {
            f.expected.clear();
            f.seed(t / kPageTokens);
        }
        KvRow row;
        row.dsa[0] = t == kDsaTopK ? 1.f : indexer_test::cutoff_peak(t);
        f.write(layer, t, row);
    }
    indexer_test::Query q{};
    q[0] = q[512] = 2.f;
    auto verify = [&](bool replaced) {
        f.verify_table();
        auto ranked = rank_pages(f.pool, layer, q);
        indexer_test::check_cutoff(ranked.scores, ranked.order, replaced);
    };
    verify(false);
    KvRow last;
    last.dsa[0] = indexer_test::cutoff_peak(kDsaTopK);
    last.dsa.back() = std::numeric_limits<float>::quiet_NaN();
    f.write(layer, kDsaTopK, last, false);
    verify(false);
    last.dsa.back() = 0.f;
    f.write(layer, kDsaTopK, last);
    verify(true);
    f.verify_table();
    std::cout << "PASS indexer12 synthetic cutoff rows=2049 last=2047,2047,2048 reduction="
              << (Reduction == KvReduction::warp ? "warp" : "shared_tree") << '\n';
}

// The independent Python projection oracle still has to check both files.
// A fresh directory prevents reusing a stale score or replacing an input.
void publish_ranking(const char* output, const Ranking& tree, const Ranking& warp) {
    if (tree.scores != warp.scores || tree.order != warp.order)
        throw std::runtime_error("indexer ranking differs across page reductions");
    const std::filesystem::path dir(output);
    if (!std::filesystem::create_directory(dir))
        throw std::runtime_error("expected a new indexer output directory");
    auto write = [&](const char* name, const auto& data) {
        std::ofstream file(dir / name, std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(data.front()));
        file.close();
    };
    write("scores", tree.scores);
    write("order", tree.order);
    std::cout << "PASS indexer12 device ranking rows=" << tree.order.size() << '\n';
}

// Layer 12 is the second attention layer. Replay its actual normalized
// index keys, with zero dense K/V, independently of the resident model.
template<KvReduction Reduction>
Ranking replay_indexer(const std::vector<KvRow>& rows, const indexer_test::Query* query,
                       const indexer_test::Heads* weights) {
    constexpr std::size_t layer = 1;
    Fixture<Reduction> f(rows.size());
    for (std::size_t t = 0; t < rows.size(); ++t) {
        if (t % kPageTokens == 0) {
            f.expected.clear();
            f.seed(t / kPageTokens);
        }
        f.write(layer, t, rows[t]);
    }
    // Direct page reads bypass the address table. Check the device copy
    // independently, then catch overwrites of earlier physical pages.
    f.verify_table();
    for (std::size_t t = 0; t < rows.size(); ++t) {
        KvRow decoded;
        std::array<std::uint8_t, 128> codes;
        const float scale = encode_fp8_kv(rows[t].dsa, codes);
        decode_fp8_kv(codes, scale, decoded.dsa);
        f.verify_previous(layer, t, decoded);
    }
    f.verify_table();
    Ranking result;
    if (query) {
        result = rank_pages(f.pool, layer, *query, weights);
        f.verify_table();
    }
    std::cout << "PASS indexer12 page rows=" << rows.size() << " reduction="
              << (Reduction == KvReduction::warp ? "warp" : "shared_tree") << '\n';
    return result;
}

// Each variant starts from the same guards and must match the same CPU
// page bytes, including untouched bytes after a rejected write.
template<KvReduction Reduction>
void exercise() {
    Fixture<Reduction> fixture;
    fixture.reject_layout(kPageBytes - 1, 0, 0);
    fixture.reject_layout(kPageBytes, 0, 16);
    fixture.reject_layout(kPageBytes, 1, 15);
    fixture.reject_layout(kPageBytes, 127, 2048);
    fixture.reject_layout(kPageBytes, 128, 2047);
    KvRow row;
    row.v.back() = -0.f;
    fixture.write(0, 0, row);
    for (int i = 0; i < 256; ++i) {
        row.k[i] = float(i - 127) * 0x1p-10f;
        row.v[i] = float(i - 90) * 1.75f;
        if (i < 128) row.dsa[i] = float(i - 45) * .375f;
    }
    row.k.back() = 448.f;
    row.v.front() = -672.f;
    row.dsa.back() = 112.f;
    for (unsigned token : {15u, 16u, 2047u, 2048u}) {
        row.k[128] = float(token) / 16.f;
        fixture.write(7, token, row);
    }
    row.k[128] = -448.f;
    fixture.write(7, 15, row);
    fixture.write(0, 16, row);
    // Preserve the nonzero DSA payload and its scale across dense writes.
    // Move the unique maximum through every warp and both lane boundaries.
    using limits = std::numeric_limits<float>;
    auto dense = row;
    for (unsigned group = 0; group < 8; ++group) {
        dense.k.fill(1.f);
        dense.v.fill(-1.f);
        dense.k[group * 32] = 448.f;
        dense.v[group * 32 + 31] = -896.f;
        fixture.template write<InputRow::dense>(0, 16, dense);
    }
    dense.k.front() = 112.f;
    dense.v.back() = limits::infinity();
    fixture.template write<InputRow::dense>(0, 16, dense, false);
    dense.v.back() = 448.f;
    dense.k[31] = limits::quiet_NaN();
    fixture.template write<InputRow::dense>(0, 16, dense, false);
    dense.k[31] = -224.f;
    fixture.template write<InputRow::dense>(0, 16, dense);
    // A finite peak can fail after reduction. Exercise a scale that rounds
    // to zero, a normalized peak past the last tie, then the tie itself.
    // Cross warp boundaries and keep the same DSA data for both write paths.
    for (bool key : {true, false}) {
        auto edge = dense;
        auto& plane = key ? edge.k : edge.v;
        plane.fill(0.f);
        const auto lane = key ? 32 : 223;
        for (float multiple : {1.f, 465.f, 464.f}) {
            plane[lane] = -multiple * limits::denorm_min();
            const bool valid = multiple == 464.f;
            fixture.write(0, 16, edge, valid);
            auto shorter = edge;
            (key ? shorter.v : shorter.k).front() = 224.f;
            fixture.template write<InputRow::dense>(0, 16, shorter, valid);
        }
    }
    for (unsigned i = 0; i < 128; ++i) {
        row.k[128] = float(i) + .5f;
        fixture.write(i / 16, kMaxTokens - 16 + i % 16, row);
    }

    // Retry the same row with changed K/V and a bad final vector.
    row.k.fill(1.f);
    row.v.fill(-1.f);
    row.dsa.fill(0.f);
    for (float value : {limits::quiet_NaN(), -limits::infinity(), limits::denorm_min(),
                        465.f * limits::denorm_min()}) {
        row.dsa.back() = value;
        fixture.write(7, kMaxTokens - 1, row, false);
    }
    row.dsa.back() = 464.f * limits::denorm_min();
    fixture.write(7, kMaxTokens - 1, row);
    // All three native projections share the same commit. Poison the
    // last component in turn and require the previous physical row.
    for (unsigned t : {15u, 16u, 2047u, 2048u, 262143u}) {
        auto projected = dense;
        // With peak 448, 1.0625 is an E4M3 tie. The extra binary64
        // bit must disappear before the round-to-even decision.
        projected.k[0] = 448.f;
        projected.k[1] = 1.0625f;
        projected.dsa[0] = -0.f;
        projected.dsa.back() = 1.05f;
        fixture.template write<InputRow::projected>(7, t, projected);
        projected.k[0] = 12.f;
        projected.v[0] = -23.f;
        projected.dsa[0] = 34.f;
        for (auto* end : {&projected.k.back(), &projected.v.back(), &projected.dsa.back()}) {
            const float saved = *end;
            *end = limits::quiet_NaN();
            fixture.template write<InputRow::projected>(7, t, projected, false);
            *end = saved;
        }
        fixture.template write<InputRow::projected>(7, t, projected);
    }
    fixture.verify_table();
    cudaFuncAttributes full{}, dense_attr{};
    check(cudaFuncGetAttributes(&full, device::kv_detail::encode_row<3, float, Reduction>));
    check(cudaFuncGetAttributes(&dense_attr, device::kv_detail::encode_row<2, double, Reduction>));
    std::cout << "reduction=" << (Reduction == KvReduction::warp ? "warp" : "shared_tree")
              << " full_static_shared_bytes=" << full.sharedSizeBytes
              << " dense_static_shared_bytes=" << dense_attr.sharedSizeBytes << '\n';
}

struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { cudaEventDestroy(value); }
};

// CUDA events measure a stream of single-row launches, including any
// dispatch gaps. Count only FP8 codes and their FP32 scales as useful
// output. Input reads, status flags and cache traffic are not DRAM metrics.
template<bool Short>
void benchmark() {
    using Input = std::conditional_t<Short, double, float>;
    constexpr std::size_t pages = 8, length = pages * kPageTokens, rows = length * kLayers;
    constexpr auto bytes = kVecBytes[0] + kVecBytes[1] + kVecBytes[3] + kVecBytes[4] +
                           (Short ? 0 : kVecBytes[2] + kVecBytes[5]);
    constexpr unsigned warmup = 2, pairs = 10;
    std::vector<Input> k(rows * 256), v(rows * 256);
    std::vector<float> dsa(Short ? 0 : rows * 128);
    std::vector<std::uint8_t> expected(pages * kPageBytes, 0xa5), actual(expected.size());
    std::vector<int> flags(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        KvRow row;
        for (int j = 0; j < 256; ++j) {
            row.k[j] = (int((r + j) % 257) - 128) * .0625f;
            row.v[j] = (int((r * 7 + j) % 263) - 131) * .125f;
            if (j < 128) row.dsa[j] = (int((r * 11 + j) % 137) - 68) * .25f;
        }
        std::copy(row.k.begin(), row.k.end(), k.begin() + r * 256);
        std::copy(row.v.begin(), row.v.end(), v.begin() + r * 256);
        if constexpr (!Short)
            std::copy(row.dsa.begin(), row.dsa.end(), dsa.begin() + r * 128);
        const auto token = r / kLayers, n = token / kPageTokens;
        auto page = std::span(expected).subspan(n * kPageBytes, kPageBytes);
        store_row(page, n, r % kLayers, token, length, row);
        if constexpr (Short) {
            const auto loc = locate(r % kLayers, token, length);
            for (int plane : {2, 5})
                std::fill_n(page.begin() + loc.offsets[plane], kVecBytes[plane], 0xa5);
        }
    }

    device::Buffer dk{k.size() * sizeof(Input)}, dv{v.size() * sizeof(Input)},
                   dd{Short ? 1 : dsa.size() * sizeof(float)}, pool{expected.size()},
                   accepted{rows * sizeof(int)};
    check(cudaMemcpy(dk.ptr, k.data(), k.size() * sizeof(Input), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dv.ptr, v.data(), v.size() * sizeof(Input), cudaMemcpyHostToDevice));
    if constexpr (!Short)
        check(cudaMemcpy(dd.ptr, dsa.data(), dsa.size() * sizeof(float), cudaMemcpyHostToDevice));
    Event start, end;
    for (unsigned pair = 0; pair < pairs + warmup; ++pair) {
        for (unsigned order = 0; order < 2; ++order) {
            const bool warp = (pair + order) % 2;
            auto dense = warp ? device::store_short_kv<KvReduction::warp> :
                                device::store_short_kv<KvReduction::shared_tree>;
            auto full = warp ? device::store_kv_row<KvReduction::warp> :
                               device::store_kv_row<KvReduction::shared_tree>;
            check(cudaMemset(pool.ptr, 0xa5, expected.size()));
            check(cudaMemset(accepted.ptr, 0, rows * sizeof(int)));
            check(cudaEventRecord(start.value, nullptr));
            for (std::size_t r = 0; r < rows; ++r) {
                const auto token = r / kLayers, n = token / kPageTokens;
                auto page = std::span(pool.ptr + n * kPageBytes, kPageBytes);
                auto key = reinterpret_cast<Input*>(dk.ptr) + r * 256;
                auto val = reinterpret_cast<Input*>(dv.ptr) + r * 256;
                auto ok = reinterpret_cast<int*>(accepted.ptr) + r;
                if constexpr (Short)
                    dense(page, n, r % kLayers, token, length, key, val, ok, nullptr);
                else
                    full(page, n, r % kLayers, token, length, key, val,
                         reinterpret_cast<float*>(dd.ptr) + r * 128, ok, nullptr);
            }
            check(cudaEventRecord(end.value, nullptr));
            check(cudaEventSynchronize(end.value));
            float ms = 0;
            check(cudaEventElapsedTime(&ms, start.value, end.value));
            check(cudaMemcpy(flags.data(), accepted.ptr, rows * sizeof(int), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(actual.data(), pool.ptr, actual.size(), cudaMemcpyDeviceToHost));
            const auto bad = std::find_if(flags.begin(), flags.end(), [](int f) { return f != 1; });
            if (!std::isfinite(ms) || ms <= 0 || actual != expected || bad != flags.end()) {
                std::cerr << "path=" << (Short ? "dense" : "full") << " warp=" << warp
                          << " pair_including_warmup=" << pair << " event_ms=" << ms;
                if (bad != flags.end()) std::cerr << " rejected_row=" << bad - flags.begin();
                if (actual != expected)
                    std::cerr << " first_invalid_byte="
                              << std::mismatch(actual.begin(), actual.end(), expected.begin()).first
                                     - actual.begin();
                std::cerr << '\n';
                throw std::runtime_error("invalid FP8 write benchmark sample");
            }
            if (pair < warmup) continue;
            std::cout << std::setprecision(9) << "kv_write path=" << (Short ? "dense" : "full")
                      << " pair=" << pair - warmup << " order=" << order
                      << " reduction=" << (warp ? "warp" : "shared_tree")
                      << " warmup_pairs=" << warmup << " rows=" << rows
                      << " payload_B_per_row=" << bytes << " event_ms=" << ms
                      << " mean_us_per_row=" << ms * 1000.0 / rows
                      << " payload_B_per_s=" << rows * bytes * 1000.0 / ms << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    const bool replay = (argc == 5 || argc == 7 || argc == 8) && std::string_view(argv[1]) == "--indexer12";
    const bool cutoff = argc == 2 && std::string_view(argv[1]) == "--indexer-cutoff";
    if (!replay && !cutoff && (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--benchmark")))
        throw std::invalid_argument("usage: kestrel-kv-gpu-test [--benchmark | --indexer-cutoff | --indexer12 ROWS K S [Q NEW_DIR [HEADS]]]");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    device::require_sm120(prop.major, prop.minor);
    if (cutoff) {
        exercise_signed_heads<KvReduction::shared_tree>();
        exercise_signed_heads<KvReduction::warp>();
        exercise_ordered_dot<KvReduction::shared_tree>();
        exercise_ordered_dot<KvReduction::warp>();
        exercise_cutoff<KvReduction::shared_tree>();
        exercise_cutoff<KvReduction::warp>();
        return 0;
    }
    if (replay) {
        std::ifstream keys(argv[3], std::ios::binary), scales(argv[4], std::ios::binary);
        const auto rows = indexer_test::read_keys(keys, scales, argv[2]);
        indexer_test::Query query{};
        if (argc >= 7) {
            std::ifstream queries(argv[5], std::ios::binary);
            query = indexer_test::read_last_query(queries, rows.size());
        }
        indexer_test::Heads heads{};
        if (argc == 8) {
            std::ifstream input(argv[7], std::ios::binary);
            heads = indexer_test::read_heads(input, query);
        }
        const auto* last = argc >= 7 ? &query : nullptr;
        const auto* weights = argc == 8 ? &heads : nullptr;
        const auto tree = replay_indexer<KvReduction::shared_tree>(rows, last, weights);
        const auto warp = replay_indexer<KvReduction::warp>(rows, last, weights);
        if (last) publish_ranking(argv[6], tree, warp);
        return 0;
    }
    exercise<KvReduction::shared_tree>();
    exercise<KvReduction::warp>();
    if (argc == 2) {
        benchmark<false>();
        benchmark<true>();
    }
    std::cout << "PASS SM120 FP8 KV/DSA page bytes, rejection and retry\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
