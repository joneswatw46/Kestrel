#include "kv_slot.hpp"
#include "kv_page_codec.hpp"

#include <limits>
#include <stdexcept>
#include <vector>

using namespace kestrel;

namespace {
void check(bool condition) {
    if (!condition) throw std::runtime_error("KV slot mismatch");
}

template<class Error, class F>
void reject(F f) {
    try { f(); }
    catch (const Error&) { return; }
    throw std::runtime_error("unexpected KV slot acceptance");
}
}

int main() {
    constexpr KvIdentity model{17, 3, 1, 2};
    constexpr auto overflow = std::numeric_limits<std::size_t>::max();
    reject<std::invalid_argument>([] { KvSlot slot(0); });
    reject<std::out_of_range>([] { KvSlot slot(kMaxTokens + 1); });
    KvSlot slot(17);
    reject<std::invalid_argument>([&] { (void)slot.read({}); });
    auto key = slot.reset(model);
    std::vector<std::uint8_t> storage(totalPageBytes(17));
    auto page = [&](std::size_t index) {
        return std::span(storage).subspan(index * kPageBytes, kPageBytes);
    };
    std::size_t writes = 0;
    float value = 448;
    auto write = [&](std::size_t layer, std::size_t t, Placement p) {
        ++writes;
        KvRow row;
        row.k[layer] = value;
        row.v[t] = -value;
        row.dsa[layer + t] = value / 2;
        store_row(page(p.page), p.page, layer, t, 17, row);
        return true;
    };
    auto replay = [&](std::size_t length, std::uint64_t delta) {
        auto reader = slot.read(key);
        check(reader.size() == length && reader.delta() == delta);
        auto table = reader.table();
        check(table.size() == pageCount(length));
        reject<std::out_of_range>([&] { reader.row(0, length); });
        reject<std::out_of_range>([&] { reader.row(kLayers, 0); });
        for (std::size_t t = 0; t < length; ++t) {
            for (std::size_t l = 0; l < kLayers; ++l) {
                auto p = reader.row(l, t);
                check(table[p.page] == t / 16);
                auto row = load_row(page(table[p.page]), p.page, l, t, length);
                float expected = t < 15 ? 448.f : 112.f;
                check(row.k[l] == expected && row.v[t] == -expected &&
                      row.dsa[l + t] == expected / 2);
            }
        }
    };
    check(slot.append(key, 0, 15, 11, write));
    check(writes == 15 * kLayers);
    for (auto identity : {KvIdentity{18, 3, 1, 2}, KvIdentity{17, 4, 1, 2},
                          KvIdentity{17, 3, 2, 2}, KvIdentity{17, 3, 1, 3}}) {
        KvSlot::Key wrong{identity, key.generation};
        reject<std::invalid_argument>([&] { (void)slot.read(wrong); });
        reject<std::invalid_argument>([&] { slot.append(wrong, 15, 1, 12, write); });
    }
    {
        auto a = slot.read(key);
        {
            auto b = slot.read(key);
            reject<std::logic_error>([&] { slot.reset(model); });
            check(a.size() == b.size());
        }
        reject<std::logic_error>([&] { slot.reset(model); });
        reject<std::logic_error>([&] { slot.append(key, 15, 2, 12, write); });
    }
    for (auto n : {std::size_t{0}, std::size_t{3}, overflow})
        reject<std::out_of_range>([&] { slot.append(key, 15, n, 12, write); });
    reject<std::out_of_range>([&] { slot.append(key, 14, 1, 12, write); });
    check(writes == 15 * kLayers);
    replay(15, 11);

    // Cancel on page two after dirtying the tail of the committed page.
    value = 224;
    check(!slot.append(key, 15, 2, 12, [&](auto l, auto t, auto p) {
        write(l, t, p);
        return t != 16 || l != 3;
    }));
    check(writes == 16 * kLayers + 4);
    replay(15, 11);
    struct DeviceFailure {};
    reject<DeviceFailure>([&] {
        slot.append(key, 15, 2, 13, [&](auto, auto, auto) -> bool {
            reject<std::logic_error>([&] { slot.reset(model); });
            throw DeviceFailure{};
        });
    });
    replay(15, 11);
    value = 112;
    check(slot.append(key, 15, 2, 14, write));
    reject<std::out_of_range>([&] { slot.append(key, 17, 1, 15, write); });
    replay(17, 14);
    auto old = key;
    key = slot.reset(model);
    reject<std::invalid_argument>([&] { (void)slot.read(old); });
    reject<std::invalid_argument>([&] { slot.append(old, 0, 1, 1, write); });
    replay(0, 0);
    value = 448;
    check(slot.append(key, 0, 1, 1, write));
    replay(1, 1);

    // Exercise the full address space without allocating the device payload.
    KvSlot full(kMaxTokens);
    auto generation = full.reset(model);
    writes = 0;
    check(full.append(generation, 0, kMaxTokens, 1, [&](auto l, auto t, auto p) {
        check(t == writes / kLayers && l == writes % kLayers && p.page == t / 16);
        ++writes;
        return true;
    }));
    auto view = full.read(generation);
    check(writes == kMaxTokens * kLayers && view.table().size() == 16384);
    check(view.row(7, 2048).page == 128 && view.row(7, kMaxTokens - 1).page == 16383);
}
