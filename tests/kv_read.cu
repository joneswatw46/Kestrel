#include "kv_read.cuh"
#include "kv_page_codec.hpp"
#include "sm120.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using namespace kestrel;
using device::check;

struct Fixture {
    std::vector<std::uint8_t> bytes = std::vector<std::uint8_t>(kPageBytes, 0xa5);
    // Guard both ends and each boundary between outputs.
    using Outputs = std::array<float, 256 + 256 + 128 + 4>;
    device::Buffer page{kPageBytes}, result{sizeof(Outputs)}, accepted{sizeof(int)};

    void launch(std::size_t size, std::size_t number, std::size_t layer, std::size_t token) {
        auto out = reinterpret_cast<float*>(result.ptr);
        device::load_kv_row({page.ptr, size}, number, layer, token, kMaxTokens,
                            out + 1, out + 258, out + 515, reinterpret_cast<int*>(accepted.ptr));
    }

    void reject_layout(std::size_t size, std::size_t number) {
        try {
            launch(size, number, 0, 16);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("accepted invalid read layout");
    }

    void read(std::size_t layer, std::size_t token, bool valid = true) {
        const auto number = token / kPageTokens;
        Outputs expected, actual;
        expected.fill(-12345.f);
        check(cudaMemcpy(page.ptr, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(result.ptr, expected.data(), sizeof(expected), cudaMemcpyHostToDevice));
        int status = -1;
        check(cudaMemcpy(accepted.ptr, &status, sizeof(status), cudaMemcpyHostToDevice));
        try {
            const KvRow row = load_row(bytes, number, layer, token, kMaxTokens);
            if (!valid) throw std::runtime_error("CPU accepted corrupt KV row");
            std::copy(row.k.begin(), row.k.end(), expected.begin() + 1);
            std::copy(row.v.begin(), row.v.end(), expected.begin() + 258);
            std::copy(row.dsa.begin(), row.dsa.end(), expected.begin() + 515);
        } catch (const std::invalid_argument&) {
            if (valid) throw;
        }
        launch(bytes.size(), number, layer, token);
        check(cudaMemcpy(&status, accepted.ptr, sizeof(status), cudaMemcpyDeviceToHost));
        if (status != int(valid)) throw std::runtime_error("unexpected GPU read verdict");
        check(cudaMemcpy(actual.data(), result.ptr, sizeof(actual), cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < actual.size(); ++i)
            if (std::memcmp(&expected[i], &actual[i], sizeof(float)))
                throw std::runtime_error("KV read mismatch at layer " + std::to_string(layer) +
                                         ", token " + std::to_string(token) +
                                         ", output " + std::to_string(i));
    }
};
} // namespace

int main() try {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    device::require_sm120(prop.major, prop.minor);
    Fixture f;
    f.reject_layout(kPageBytes - 1, 1);
    f.reject_layout(kPageBytes, 0);

    KvRow row;
    for (int i = 0; i < 256; ++i) {
        row.k[i] = (i - 108) * .234f;
        row.v[i] = (i - 88) * 9.7f;
        if (i < 128) row.dsa[i] = (i - 77) * .015f;
    }
    for (std::size_t token : {0u, 15u, 16u, 2047u, 2048u, 32767u, 262143u}) {
        const std::size_t layer = token % kLayers;
        store_row(f.bytes, token / kPageTokens, layer, token, kMaxTokens, row);
        f.read(layer, token);
    }

    // Inject every finite E4M3 code, including -0, without using the encoder.
    constexpr std::size_t token = kMaxTokens - 1;
    const auto offsets = locate(7, token, kMaxTokens).offsets;
    for (unsigned i = 0; i < 256; ++i)
        f.bytes[offsets[0] + i] = (i & 127) == 127 ? 126 : i;
    f.read(7, token);
    const auto good = f.bytes;
    using limits = std::numeric_limits<float>;
    for (int p = 0; p < 3; ++p) {
        for (float scale : {0.f, -1.f, limits::infinity(), limits::quiet_NaN(), limits::max()}) {
            // Each test plane includes a magnitude > 1, so FLT_MAX overflows.
            std::memcpy(f.bytes.data() + offsets[p + 3], &scale, sizeof(scale));
            f.read(7, token, false);
            f.bytes = good;
        }
        for (int code : {127, 255}) {
            f.bytes[offsets[p] + kVecBytes[p] - 1] = code;
            f.read(7, token, false);
            f.bytes = good;
        }
    }
    f.read(7, token);
    const float tiny = limits::denorm_min();
    std::memcpy(f.bytes.data() + offsets[3], &tiny, sizeof(tiny));
    f.read(7, token);
    std::cout << "PASS SM120 FP8 KV/DSA read bits, rejection and retry\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
