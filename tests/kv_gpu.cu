#include "kv_page.cuh"
#include "kv_page_codec.hpp"
#include "kv_storage.cuh"
#include "sm120.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <limits>
#include <map>
#include <vector>

namespace {
using namespace kestrel;
using device::check;
using device::KvReduction;

// Keep complete CPU mirrors of the touched pages and adjacent guards.
// The pool has a real final page, but no full-length host cache is needed.
template<KvReduction Reduction>
struct Fixture {
    std::map<std::size_t, std::vector<std::uint8_t>> expected;
    device::Buffer k{256 * sizeof(double)}, v{256 * sizeof(double)},
                   dsa{128 * sizeof(float)}, accepted{sizeof(int)};
    device::KvStorage pool{kMaxTokens, {0, 0, 0, 256u << 20}};

    Fixture() {
        verify_table();
        for (unsigned number : {0u, 1u, 2u, 126u, 127u, 128u, 129u, 16382u, 16383u}) {
            auto& bytes = expected[number];
            bytes.assign(kPageBytes, static_cast<std::uint8_t>(0xa5 ^ number));
            check(cudaMemcpy(pool.page(number).data(), bytes.data(), kPageBytes, cudaMemcpyHostToDevice));
        }
    }

    void verify_table() {
        const auto table = pool.table();
        if (table.size() != 16384 || pool.pages().size() != 16384 * kPageBytes ||
            pool.allocation_bytes() != pool.pages().size() + 65536 ||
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

    template<bool Short = false>
    void write(std::size_t layer, std::size_t token, const KvRow& row, bool valid = true) {
        const auto number = token / kPageTokens;
        bool cpu = true;
        try {
            store_row(expected.at(number), number, layer, token, kMaxTokens, row);
        } catch (const std::invalid_argument&) {
            cpu = false;
        }
        if (cpu != valid) throw std::runtime_error("unexpected CPU verdict");
        int status = -1;
        check(cudaMemcpy(accepted.ptr, &status, sizeof(status), cudaMemcpyHostToDevice));
        if constexpr (Short) {
            auto widen = [](device::Buffer& dst, const auto& src) {
                std::array<double, 256> values;
                std::copy(src.begin(), src.end(), values.begin());
                check(cudaMemcpy(dst.ptr, values.data(), sizeof(values), cudaMemcpyHostToDevice));
                return reinterpret_cast<const double*>(dst.ptr);
            };
            device::store_short_kv<Reduction>(pool.page(number), number, layer, token, 2048,
                widen(k, row.k), widen(v, row.v), reinterpret_cast<int*>(accepted.ptr));
        } else {
            auto upload = [](device::Buffer& dst, const auto& src) {
                check(cudaMemcpy(dst.ptr, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
                return reinterpret_cast<const float*>(dst.ptr);
            };
            device::store_kv_row<Reduction>(pool.page(number), number, layer, token, kMaxTokens,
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
    }
};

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
        fixture.template write<true>(0, 16, dense);
    }
    dense.k.front() = 112.f;
    dense.v.back() = limits::infinity();
    fixture.template write<true>(0, 16, dense, false);
    dense.v.back() = 448.f;
    dense.k[31] = limits::quiet_NaN();
    fixture.template write<true>(0, 16, dense, false);
    dense.k[31] = -224.f;
    fixture.template write<true>(0, 16, dense);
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
    fixture.verify_table();
    cudaFuncAttributes full{}, dense_attr{};
    check(cudaFuncGetAttributes(&full, device::kv_detail::encode_row<3, float, Reduction>));
    check(cudaFuncGetAttributes(&dense_attr, device::kv_detail::encode_row<2, double, Reduction>));
    std::cout << "reduction=" << (Reduction == KvReduction::warp ? "warp" : "shared_tree")
              << " full_static_shared_bytes=" << full.sharedSizeBytes
              << " dense_static_shared_bytes=" << dense_attr.sharedSizeBytes << '\n';
}
} // namespace

int main() try {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    device::require_sm120(prop.major, prop.minor);
    exercise<KvReduction::shared_tree>();
    exercise<KvReduction::warp>();
    std::cout << "PASS SM120 FP8 KV/DSA page bytes, rejection and retry\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
