#include "kv_attention.cuh"
#include "kv_page.cuh"
#include "kv_page_codec.hpp"
#include "sm120.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using namespace kestrel;
using device::check;
constexpr std::size_t layer = 7;
using Context = std::array<double, text::query_width>;

struct Fixture {
    std::vector<std::uint8_t> pages = std::vector<std::uint8_t>(totalPageBytes(text::top_k), 0xff);
    std::vector<double> keys = std::vector<double>(text::top_k * text::head_dim);
    std::vector<double> values = std::vector<double>(keys.size());
    Context q{};
    device::Buffer pool{pages.size()}, query{sizeof(Context)}, result{sizeof(Context)},
                   tmp{sizeof(device::ShortKvScratch)}, accepted{sizeof(int)},
                   dense_k{keys.size() * sizeof(double)}, dense_v{values.size() * sizeof(double)},
                   baseline{sizeof(Context)};

    Fixture() {
        for (int j = 0; j < text::query_width; ++j) q[j] = (j % 43 - 19) / 17.;
        for (int t = 0; t < text::top_k; ++t) {
            KvRow row;
            row.dsa.fill(float(t % 31 + 1)); // detect even a zero-filled DSA overwrite
            for (int j = 0; j < text::head_dim; ++j) {
                row.k[j] = ((t + j * 7) % 41 - 21) * .032f;
                row.v[j] = ((t * 19 + j) % 61 - 27) * .046f;
            }
            const auto n = t / kPageTokens;
            auto page = std::span(pages).subspan(n * kPageBytes, kPageBytes);
            store_row(page, n, layer, t, text::top_k, row);
            const auto host = load_row(page, n, layer, t, text::top_k);
            std::copy(host.k.begin(), host.k.end(), keys.begin() + t * text::head_dim);
            std::copy(host.v.begin(), host.v.end(), values.begin() + t * text::head_dim);
        }
        check(cudaMemcpy(dense_k.ptr, keys.data(), keys.size() * sizeof(double), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dense_v.ptr, values.data(), values.size() * sizeof(double), cudaMemcpyHostToDevice));
        check(cudaMemcpy(query.ptr, q.data(), sizeof(q), cudaMemcpyHostToDevice));
        upload();
    }

    void upload() {
        check(cudaMemcpy(pool.ptr, pages.data(), pages.size(), cudaMemcpyHostToDevice));
    }

    void write(std::size_t token, double tail, bool valid = true) {
        const auto number = token / kPageTokens;
        const auto base = number * kPageBytes;
        std::array<double, text::head_dim> k{}, v{};
        for (int i = 0; i < text::head_dim; ++i) {
            k[i] = (i - 17) / 13.;
            v[i] = (i - 127) / 33.;
        }
        k[0] = -0.;
        v.back() = tail;
        const auto offset = token * text::head_dim;
        auto dk = reinterpret_cast<double*>(dense_k.ptr) + offset;
        auto dv = reinterpret_cast<double*>(dense_v.ptr) + offset;
        check(cudaMemcpy(dk, k.data(), sizeof(k), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dv, v.data(), sizeof(v), cudaMemcpyHostToDevice));
        int verdict = -1;
        check(cudaMemcpy(accepted.ptr, &verdict, sizeof(verdict), cudaMemcpyHostToDevice));
        device::store_short_kv({pool.ptr + base, kPageBytes}, number, layer, token, token + 1,
                               dk, dv, reinterpret_cast<int*>(accepted.ptr));
        check(cudaMemcpy(&verdict, accepted.ptr, sizeof(verdict), cudaMemcpyDeviceToHost));
        if (verdict != int(valid)) throw std::runtime_error("unexpected short KV write verdict");

        auto expected = std::span(pages).subspan(base, kPageBytes);
        const auto loc = locate(layer, token, token + 1);
        if (valid) {
            auto encode = [&](int p, const auto& input) {
                std::array<float, text::head_dim> fp32;
                std::copy(input.begin(), input.end(), fp32.begin());
                const float scale = encode_fp8_kv(fp32, expected.subspan(loc.offsets[p], fp32.size()));
                std::memcpy(expected.data() + loc.offsets[p + 3], &scale, sizeof(scale));
            };
            encode(0, k);
            encode(1, v);
            const auto host = load_row(expected, number, layer, token, token + 1);
            std::copy(host.k.begin(), host.k.end(), keys.begin() + offset);
            std::copy(host.v.begin(), host.v.end(), values.begin() + offset);
        }
        // Keep the full page as the oracle, including every DSA code and scale.
        std::vector<std::uint8_t> actual(kPageBytes);
        check(cudaMemcpy(actual.data(), pool.ptr + base, kPageBytes, cudaMemcpyDeviceToHost));
        if (!std::equal(actual.begin(), actual.end(), expected.begin()))
            throw std::runtime_error("short KV write damaged page at token " + std::to_string(token));
        check(cudaMemcpy(dk, keys.data() + offset, sizeof(k), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dv, values.data() + offset, sizeof(v), cudaMemcpyHostToDevice));
    }

    void reject_write(std::size_t number, std::size_t length) {
        try {
            device::store_short_kv({pool.ptr, kPageBytes}, number, layer, 0, length,
                                   reinterpret_cast<double*>(dense_k.ptr),
                                   reinterpret_cast<double*>(dense_v.ptr),
                                   reinterpret_cast<int*>(accepted.ptr));
        } catch (const std::logic_error&) {
            return;
        }
        throw std::runtime_error("accepted invalid short KV write");
    }

    void launch(std::size_t count, std::size_t bytes, std::size_t slot) {
        device::attend_short_kv({pool.ptr, bytes}, slot, count,
            {reinterpret_cast<double*>(query.ptr), q.size()},
            {reinterpret_cast<double*>(result.ptr), q.size()},
            reinterpret_cast<device::ShortKvScratch*>(tmp.ptr), reinterpret_cast<int*>(accepted.ptr));
    }

    void reject(std::size_t count, std::size_t bytes, std::size_t slot = layer) {
        try {
            launch(count, bytes, slot);
        } catch (const std::logic_error&) {
            return;
        }
        throw std::runtime_error("accepted invalid short KV bounds");
    }

    void test(int count, bool valid = true) {
        Context expected, actual;
        expected.fill(-999.);
        int verdict = -1;
        check(cudaMemcpy(result.ptr, expected.data(), sizeof(expected), cudaMemcpyHostToDevice));
        check(cudaMemcpy(accepted.ptr, &verdict, sizeof(verdict), cudaMemcpyHostToDevice));
        launch(count, totalPageBytes(count), layer);
        check(cudaMemcpy(&verdict, accepted.ptr, sizeof(verdict), cudaMemcpyDeviceToHost));
        if (verdict != int(valid)) throw std::runtime_error("wrong short KV verdict");
        check(cudaMemcpy(actual.data(), result.ptr, sizeof(actual), cudaMemcpyDeviceToHost));
        if (valid) {
            text::attend<double><<<text::query_heads, 128>>>(
                reinterpret_cast<double*>(query.ptr), reinterpret_cast<double*>(dense_k.ptr),
                reinterpret_cast<double*>(dense_v.ptr), count, reinterpret_cast<double*>(baseline.ptr));
            check(cudaGetLastError());
            check(cudaMemcpy(expected.data(), baseline.ptr, sizeof(expected), cudaMemcpyDeviceToHost));
        }
        for (std::size_t j = 0; j < actual.size(); ++j)
            if (!std::isfinite(actual[j]) || std::memcmp(&actual[j], &expected[j], sizeof(double)))
                throw std::runtime_error("short KV mismatch count=" + std::to_string(count) +
                                         " output=" + std::to_string(j));
    }
};
} // namespace

int main() try {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    device::require_sm120(prop.major, prop.minor);
    Fixture f;
    f.reject(0, kPageBytes);
    f.reject(1, kPageBytes, kLayers);
    f.reject(1, kPageBytes - 1);
    f.reject(17, kPageBytes);
    f.reject(2049, f.pages.size());
    f.reject(std::numeric_limits<std::size_t>::max(), kPageBytes);
    f.reject_write(1, 1);
    f.reject_write(0, 2049);
    f.write(15, 4.25);
    f.write(16, std::numeric_limits<double>::quiet_NaN(), false);
    f.write(16, std::numeric_limits<double>::max(), false);
    f.test(17);
    f.write(16, -2.75);
    f.write(2047, 3.25);
    for (int count : {1, 15, 16, 17, 31, 32, 33, 2047, 2048}) f.test(count);

    // A corrupt suffix must be invisible before the inclusive cursor reaches it.
    const auto offsets = locate(layer, 16, 17).offsets;
    for (int p : {0, 1, 3, 4}) {
        const auto at = kPageBytes + offsets[p] + (p < 2 ? 255 : 0);
        const auto original = f.pages[at];
        if (p < 2) f.pages[at] = 0xff;
        else f.pages[at + 3] ^= 0x80; // negative FP32 scale
        f.upload();
        f.test(16);
        f.test(17, false);
        if (p < 2) f.pages[at] = original;
        else f.pages[at + 3] ^= 0x80;
    }
    f.upload();
    f.test(17);
    std::cout << "PASS short paged FP8 attention vs dense CPU-unpacked KV, bounds and retry\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
