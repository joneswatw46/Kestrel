#include "kv_page.cuh"
#include "kv_page_codec.hpp"
#include "sm120.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using namespace kestrel;
using device::check;

// Retain a complete CPU page between writes so a stray store in another
// layer, scale plane or tail of a rejected row is observable.
struct Fixture {
    std::vector<std::uint8_t> expected = std::vector<std::uint8_t>(kPageBytes, 0xa5);
    device::Buffer page{kPageBytes}, k{256 * sizeof(float)}, v{256 * sizeof(float)},
                   dsa{128 * sizeof(float)}, accepted{sizeof(int)};

    Fixture() {
        check(cudaMemcpy(page.ptr, expected.data(), kPageBytes, cudaMemcpyHostToDevice));
    }

    void reject_layout(std::size_t size, std::size_t number, std::size_t token) {
        try {
            device::store_kv_row({page.ptr, size}, number, 0, token, kMaxTokens,
                                 reinterpret_cast<float*>(k.ptr), reinterpret_cast<float*>(v.ptr),
                                 reinterpret_cast<float*>(dsa.ptr), reinterpret_cast<int*>(accepted.ptr));
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("accepted invalid GPU page layout");
    }

    void write(std::size_t layer, std::size_t token, const KvRow& row, bool valid = true) {
        const auto number = token / kPageTokens;
        bool cpu = true;
        try {
            store_row(expected, number, layer, token, kMaxTokens, row);
        } catch (const std::invalid_argument&) {
            cpu = false;
        }
        if (cpu != valid) throw std::runtime_error("unexpected CPU verdict");
        auto upload = [](device::Buffer& dst, const auto& src) {
            check(cudaMemcpy(dst.ptr, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
            return reinterpret_cast<const float*>(dst.ptr);
        };
        int status = -1;
        check(cudaMemcpy(accepted.ptr, &status, sizeof(status), cudaMemcpyHostToDevice));
        device::store_kv_row({page.ptr, kPageBytes}, number, layer, token, kMaxTokens,
                             upload(k, row.k), upload(v, row.v), upload(dsa, row.dsa),
                             reinterpret_cast<int*>(accepted.ptr));
        check(cudaMemcpy(&status, accepted.ptr, sizeof(status), cudaMemcpyDeviceToHost));
        if (status != int(valid)) throw std::runtime_error("unexpected GPU verdict");
        std::vector<std::uint8_t> actual(kPageBytes);
        check(cudaMemcpy(actual.data(), page.ptr, kPageBytes, cudaMemcpyDeviceToHost));
        const auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
        if (mismatch.first != actual.end())
            throw std::runtime_error("GPU KV mismatch at layer " + std::to_string(layer) +
                                     ", token " + std::to_string(token) + ", byte " +
                                     std::to_string(mismatch.first - actual.begin()));
    }
};
} // namespace

int main() try {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    device::require_sm120(prop.major, prop.minor);
    Fixture fixture;
    fixture.reject_layout(kPageBytes - 1, 0, 0);
    fixture.reject_layout(kPageBytes, 0, 16);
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
    for (unsigned i = 0; i < 128; ++i) {
        row.k[128] = float(i) + .5f;
        fixture.write(i / 16, kMaxTokens - 16 + i % 16, row);
    }

    // Retry the same row with changed K/V and a bad final vector.
    row.k.fill(1.f);
    row.v.fill(-1.f);
    row.dsa.fill(0.f);
    using limits = std::numeric_limits<float>;
    for (float value : {limits::quiet_NaN(), -limits::infinity(), limits::denorm_min(),
                        465.f * limits::denorm_min()}) {
        row.dsa.back() = value;
        fixture.write(7, kMaxTokens - 1, row, false);
    }
    row.dsa.back() = 464.f * limits::denorm_min();
    fixture.write(7, kMaxTokens - 1, row);
    std::cout << "PASS SM120 FP8 KV/DSA page bytes, rejection and retry\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
