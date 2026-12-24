#include "kv_attention.cuh"
#include "dsa_score.cuh"
#include "dsa_select.cuh"
#include "dsa_select.hpp"
#include "dsa_cutoff.hpp"
#include "kv_page.cuh"
#include "kv_page_codec.hpp"
#include "kv_storage.cuh"
#include "sm120.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>

namespace {
using namespace kestrel;
using device::check;
constexpr std::size_t layer = 7;
constexpr int history = text::top_k + 19;
using Context = std::array<double, text::query_width>;

struct Fixture {
    std::vector<std::uint8_t> pages = std::vector<std::uint8_t>(totalPageBytes(history), 0xff);
    std::vector<double> keys = std::vector<double>(history * text::head_dim);
    std::vector<double> values = std::vector<double>(keys.size());
    Context q{};
    device::Buffer pool{pages.size()}, query{sizeof(Context)}, result{sizeof(Context)},
                   tmp{sizeof(device::ShortKvScratch)}, accepted{sizeof(int)},
                   dense_k{keys.size() * sizeof(double)}, dense_v{values.size() * sizeof(double)},
                   baseline{sizeof(Context)};

    Fixture() {
        for (int j = 0; j < text::query_width; ++j) q[j] = (j % 43 - 19) / 17.;
        for (int t = 0; t < history; ++t) {
            KvRow row;
            row.dsa.fill(float(t % 31 + 1)); // detect even a zero-filled DSA overwrite
            for (int j = 0; j < text::head_dim; ++j) {
                row.k[j] = ((t + j * 7) % 41 - 21) * .032f;
                row.v[j] = ((t * 19 + j) % 61 - 27) * .046f;
            }
            const auto n = t / kPageTokens;
            auto page = std::span(pages).subspan(n * kPageBytes, kPageBytes);
            store_row(page, n, layer, t, history, row);
            const auto host = load_row(page, n, layer, t, history);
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

    void launch(std::size_t count, std::size_t bytes, std::size_t slot, bool warp_qk = false) {
        device::attend_short_kv({pool.ptr, bytes}, slot, count,
            {reinterpret_cast<double*>(query.ptr), q.size()},
            {reinterpret_cast<double*>(result.ptr), q.size()},
            reinterpret_cast<device::ShortKvScratch*>(tmp.ptr), reinterpret_cast<int*>(accepted.ptr),
            nullptr, warp_qk);
    }

    void reject(std::size_t count, std::size_t bytes, std::size_t slot = layer) {
        try {
            launch(count, bytes, slot);
        } catch (const std::logic_error&) {
            return;
        }
        throw std::runtime_error("accepted invalid short KV bounds");
    }

    template<class Launch>
    void compare(int count, bool valid, Launch run) {
        Context expected, actual;
        expected.fill(-999.);
        int verdict = -1;
        check(cudaMemcpy(result.ptr, expected.data(), sizeof(expected), cudaMemcpyHostToDevice));
        check(cudaMemcpy(accepted.ptr, &verdict, sizeof(verdict), cudaMemcpyHostToDevice));
        run();
        check(cudaMemcpy(&verdict, accepted.ptr, sizeof(verdict), cudaMemcpyDeviceToHost));
        if (verdict != int(valid)) throw std::runtime_error("wrong paged KV verdict");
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
                throw std::runtime_error("paged KV mismatch count=" + std::to_string(count) +
                                         " output=" + std::to_string(j));
    }

    void test(int count, bool valid = true) {
        compare(count, valid, [&] { launch(count, totalPageBytes(count), layer); });
        compare(count, valid, [&] { launch(count, totalPageBytes(count), layer, true); });
    }

    void committed_cases() {
        // Two real rows share the last visible page. Preload even the
        // cancelled row so reading past the committed cursor would succeed.
        constexpr std::uint32_t first = text::top_k;
        constexpr std::array<std::uint32_t, 2> selected{first, first + 1};
        device::Buffer ids{sizeof(selected)}, scratch{sizeof(device::SelectedKvScratch)};
        auto storage = std::make_shared<device::KvStorage>(history, DeviceBudget{0, 0, 0, 256u << 20});
        check(cudaMemcpy(storage->pages().data(), pages.data(), pages.size(), cudaMemcpyHostToDevice));
        check(cudaMemcpy(ids.ptr, selected.data(), sizeof(selected), cudaMemcpyHostToDevice));
        KvSlot slot(history);
        const auto key = slot.reset({1, 0, 1, 1});
        auto loaded = [](auto, auto, auto) { return true; };
        if (!slot.append(key, 0, first + 1, 1, loaded) ||
            slot.append(key, first + 1, 1, 2, [](auto, auto, auto) { return false; }))
            throw std::runtime_error("unexpected KV commit boundary");
        auto launch_selected = [&](device::CommittedKv view) {
            if (view.length != first + view.delta || view.table.size() != 129 ||
                view.pages.size() != 129 * kPageBytes)
                throw std::runtime_error("wrong committed KV view");
            device::attend_selected_kv(view.pages, layer, view.length, view.length - 1,
                {reinterpret_cast<std::uint32_t*>(ids.ptr), selected.size()}, view.table,
                {reinterpret_cast<double*>(query.ptr), q.size()},
                {reinterpret_cast<double*>(result.ptr), q.size()},
                reinterpret_cast<device::SelectedKvScratch*>(scratch.ptr),
                reinterpret_cast<int*>(accepted.ptr));
        };
        auto run = [&] {
            device::submit_kv_read(slot, key, storage, launch_selected, [] {
                check(cudaStreamSynchronize(nullptr));
                return true;
            });
            if (!slot.drain_read(key)) throw std::runtime_error("pending selected KV read");
        };
        compare(int(selected.size()), false, run);
        if (!slot.append(key, first + 1, 1, 2, loaded))
            throw std::runtime_error("failed to commit retried KV row");
        // The dense oracle takes the same two consecutive rows in rank order.
        auto gather = [&](const auto& rows, device::Buffer& dst) {
            check(cudaMemcpy(dst.ptr, rows.data() + first * text::head_dim,
                             selected.size() * text::head_dim * sizeof(double), cudaMemcpyHostToDevice));
        };
        gather(keys, dense_k);
        gather(values, dense_v);
        compare(int(selected.size()), true, run);
    }

    void selected_cases() {
        std::vector<std::uint32_t> table(pageCount(history));
        std::iota(table.begin(), table.end(), 0);
        std::swap(table[0], table[128]);
        device::Buffer map{table.size() * sizeof(std::uint32_t)},
                       ids{(text::top_k + 1) * sizeof(std::uint32_t)},
                       scratch{sizeof(device::SelectedKvScratch)};
        constexpr unsigned position = 2054;
        auto run = [&](std::span<const std::uint32_t> selected, std::size_t table_size,
                       bool ranked = false) {
            check(cudaMemcpy(map.ptr, table.data(), table.size() * sizeof(std::uint32_t),
                             cudaMemcpyHostToDevice));
            if (!ranked && !selected.empty())
                check(cudaMemcpy(ids.ptr, selected.data(), selected.size_bytes(), cudaMemcpyHostToDevice));
            device::attend_selected_kv({pool.ptr, pages.size()}, layer, history, position,
                {reinterpret_cast<std::uint32_t*>(ids.ptr), selected.size()},
                {reinterpret_cast<std::uint32_t*>(map.ptr), table_size},
                {reinterpret_cast<double*>(query.ptr), q.size()},
                {reinterpret_cast<double*>(result.ptr), q.size()},
                reinterpret_cast<device::SelectedKvScratch*>(scratch.ptr),
                reinterpret_cast<int*>(accepted.ptr));
        };
        auto trial = [&](const std::vector<std::uint32_t>& selected, bool valid, bool ranked = false) {
            // Gather the CPU oracle in ranking order, not chronological order.
            if (valid) {
                auto gather = [&](const auto& rows, device::Buffer& dst) {
                    std::vector<double> reordered;
                    reordered.reserve(selected.size() * text::head_dim);
                    for (auto token : selected) {
                        const auto physical = table.at(token / 16) * 16 + token % 16;
                        auto first = rows.begin() + physical * text::head_dim;
                        reordered.insert(reordered.end(), first, first + text::head_dim);
                    }
                    check(cudaMemcpy(dst.ptr, reordered.data(), reordered.size() * sizeof(double),
                                     cudaMemcpyHostToDevice));
                };
                gather(keys, dense_k);
                gather(values, dense_v);
            }
            compare(int(selected.size()), valid, [&] { run(selected, table.size(), ranked); });
        };
        auto reject = [&](std::size_t count, std::size_t size) {
            try {
                run(std::vector<std::uint32_t>(count), size);
            } catch (const std::logic_error&) {
                return;
            }
            throw std::runtime_error("accepted invalid selection bounds");
        };
        reject(0, table.size());
        reject(1, table.size() - 1);
        reject(text::top_k + 1, table.size());
        trial({position, 14, 2048, 0, 2047, 16}, true);
        // The stored DSA vector is constant within each row. Four signed
        // heads reduce to (4 + 0 - 2 + 1) times its first component.
        std::array<float, 4 * 128> heads{};
        heads[0] = 2; heads[128] = -1; heads[256] = heads[384] = 1;
        const std::array<float, 4> weights{2, 5, -2, 1};
        device::Buffer dq{sizeof(heads)}, dw{sizeof(weights)}, ds{history * sizeof(float)};
        check(cudaMemcpy(map.ptr, table.data(), table.size() * sizeof(std::uint32_t),
                         cudaMemcpyHostToDevice));
        check(cudaMemcpy(dq.ptr, heads.data(), sizeof(heads), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dw.ptr, weights.data(), sizeof(weights), cudaMemcpyHostToDevice));
        auto scored = [&](unsigned last, bool valid, float cutoff_weight = 0) {
            const size_t visible = last + 1, count = std::min(visible, kDsaTopK);
            std::vector<std::uint32_t> actual(count, UINT32_MAX);
            check(cudaMemcpy(ids.ptr, actual.data(), count * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
            check(cudaMemset(accepted.ptr, 0xff, sizeof(int)));
            std::span<float> scores{reinterpret_cast<float*>(ds.ptr), visible};
            device::score_dsa({pool.ptr, pages.size()}, layer, last,
                {reinterpret_cast<std::uint32_t*>(map.ptr), table.size()},
                {reinterpret_cast<float*>(dq.ptr), heads.size()},
                {reinterpret_cast<float*>(dw.ptr), weights.size()}, scores);
            device::select_dsa(scores, last, {reinterpret_cast<std::uint32_t*>(ids.ptr), count},
                               reinterpret_cast<int*>(accepted.ptr));
            int verdict = -1;
            check(cudaMemcpy(&verdict, accepted.ptr, sizeof(verdict), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(actual.data(), ids.ptr, count * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
            if (verdict != int(valid)) throw std::runtime_error("wrong DSA ranking verdict");
            if (!valid) {
                for (auto id : actual)
                    if (id != UINT32_MAX) throw std::runtime_error("partial DSA ranking published");
                return;
            }
            std::vector<float> host(visible), gpu(visible);
            check(cudaMemcpy(gpu.data(), ds.ptr, visible * sizeof(float), cudaMemcpyDeviceToHost));
            if (cutoff_weight) {
                // Check the FP32 interface independently of the stricter
                // FP64 ranking oracle. A tie here is not a quality pass.
                const auto expected = cutoff::expected(cutoff_weight);
                if (gpu != expected || actual != select_dsa_positions(expected, last))
                    throw std::runtime_error("DSA precision cutoff mismatch");
                std::cout << "DSA cutoff weight=" << std::hexfloat << cutoff_weight
                          << " scores=" << gpu.at(last - 1) << "," << gpu.at(last)
                          << std::defaultfloat << " selected=" << actual.back()
                          << " fp64_selected=2048\n";
                return;
            }
            for (size_t t = 0; t < visible; ++t) {
                const auto p = table.at(t / kPageTokens);
                auto page = std::span(pages).subspan(p * kPageBytes, kPageBytes);
                const auto physical = p * kPageTokens + t % kPageTokens;
                const auto key = load_row(page, p, layer, physical, history).dsa[0];
                host[t] = float(3.0 * key / std::sqrt(512.0));
                if (!std::isfinite(gpu[t]) || std::abs(gpu[t] - host[t]) > 1e-6f)
                    throw std::runtime_error("DSA row score mismatch");
            }
            if (actual != select_dsa_positions(host, last))
                throw std::runtime_error("DSA order mismatch");
            // Leave the device positions in place for selected attention.
            if (last == position) trial(actual, true, true);
        };
        for (unsigned last : {0u, 15u, 16u, 2046u, 2047u, 2048u}) scored(last, true);
        // Corrupt physical page zero, mapped to logical position 2048.
        const auto key_at = locate(layer, 0, history).offsets[2];
        check(cudaMemset(pool.ptr + key_at, 0x7f, 1));
        scored(2047, true);
        scored(2048, false);
        upload();
        scored(position, true);
        {
            auto mapped = pages;
            cutoff::encode(mapped, table, layer);
            check(cudaMemcpy(pool.ptr, mapped.data(), mapped.size(), cudaMemcpyHostToDevice));
            heads.fill(0);
            for (unsigned i = 0; i < 4; ++i) heads[128 * i + i] = 1;
            check(cudaMemcpy(dq.ptr, heads.data(), sizeof(heads), cudaMemcpyHostToDevice));
            for (float w : {0x1p-26f, 0x1p-20f}) {
                const std::array<float, 4> probe{1, w, 0, 0};
                check(cudaMemcpy(dw.ptr, probe.data(), sizeof(probe), cudaMemcpyHostToDevice));
                scored(2048, true, w);
            }
            upload();
        }
        std::vector<std::uint32_t> full(text::top_k);
        std::iota(full.rbegin(), full.rend(), 7);
        trial(full, true);
        full.back() = full.front();
        trial(full, false);
        trial({0, position + 1}, false);
        trial({0, std::numeric_limits<std::uint32_t>::max()}, false);
        table[128] = std::uint32_t(table.size());
        trial({0, 2048}, false);
        table[128] = table[0];
        trial({0, 2048}, false);
        table[128] = 0;
        trial({2048, 0}, true);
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
    for (int count : {1, 2, 3, 4, 5, 15, 16, 17, 31, 32, 33, 127, 128, 129, 2047, 2048}) f.test(count);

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
    f.committed_cases();
    f.selected_cases();
    std::cout << "PASS dense and selected FP8 attention, mapped pages, bounds and retry\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
