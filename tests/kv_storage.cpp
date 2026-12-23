#include "kv_storage.hpp"
#include "dsa_rows.hpp"
#include "kv_page_codec.hpp"
#include "kv_scratch.hpp"

#include <cstring>
#include <limits>
#include <new>
#include <type_traits>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("KV storage invariant failed");
}

template<class Error, class F>
void rejects(F operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("invalid KV allocation accepted");
}

enum class Fault { none, allocate, upload, partial_upload, query_after, lost_byte, unaligned };

struct State {
    std::size_t free, live = 0, attempts = 0, releases = 0;
    std::size_t uploaded = 0;
    Fault fault = Fault::none;
};

struct Host {
    State& state;

    struct Allocation {
        State& state;
        std::uint8_t* base;
        std::uint8_t* ptr;

        Allocation(State& s, std::size_t bytes)
            : state(s), base(static_cast<std::uint8_t*>(
                  ::operator new(bytes + 1, std::align_val_t{256}))),
              ptr(base + (s.fault == Fault::unaligned)) {
            state.free -= bytes;
            state.live = bytes;
        }
        Allocation(const Allocation&) = delete;
        ~Allocation() {
            ::operator delete(base, std::align_val_t{256});
            state.free += state.live;
            state.live = 0;
            ++state.releases;
        }
    };

    std::size_t available() const {
        if (state.live && state.fault == Fault::query_after)
            throw std::runtime_error("memory query failed");
        return state.free - (state.live && state.fault == Fault::lost_byte);
    }

    Allocation allocate(std::size_t bytes) const {
        ++state.attempts;
        if (state.fault == Fault::allocate) throw std::bad_alloc();
        check(!state.live && bytes <= state.free);
        return Allocation(state, bytes);
    }

    void upload(std::uint8_t* destination, std::span<const std::uint32_t> table) const {
        if (state.fault == Fault::upload) throw std::runtime_error("upload failed");
        if (state.fault == Fault::partial_upload) {
            std::memcpy(destination, table.data(), table.size_bytes() / 2);
            state.uploaded += table.size_bytes() / 2;
            throw std::runtime_error("interrupted page table upload");
        }
        std::memcpy(destination, table.data(), table.size_bytes());
        state.uploaded += table.size_bytes();
    }
};

using Storage = device::kv_detail::Storage<Host>;
static_assert(!std::is_copy_constructible_v<Storage> && !std::is_move_constructible_v<Storage>);
constexpr kestrel::DeviceBudget pending{100, 20, 30, 256u << 20};

void committed_table_boundary() {
    using namespace kestrel;
    constexpr std::size_t capacity = 2049;
    State state{pending.required() + totalPageBytes(capacity) + pageTableBytes(capacity)};
    auto pool = std::make_shared<Storage>(capacity, pending, Host{state});
    KvSlot slot(capacity);
    for (std::size_t first : {2048, 1024, 16}) {
        const auto key = slot.reset({1, 2, 3, 4}, pool);
        // A retained pool is already populated on later iterations, but
        // no layer can launch against it before this generation commits.
        for (std::size_t layer = 0; layer < kLayers; ++layer) {
            rejects<std::out_of_range>([&] {
                device::submit_kv_read(slot, key, pool, [](auto) { check(false); },
                                       [] { return true; }, layer);
            });
        }
        auto write = [](auto, auto, auto) { return true; };
        check(slot.append(key, 0, first, 1, write));
        // The unpublished row has the highest score. Resolve winners
        // against the uploaded table slice, including the 2049th row
        // where admitting that winner first evicts an older position.
        std::vector<float> scores(capacity, 0.f);
        scores[first] = 1.f;
        auto inspect = [&](std::size_t n, std::uint64_t delta, std::size_t layer) {
            const auto selected = slot.read(key).select(scores, n - 1);
            device::submit_kv_read(slot, key, pool, [&](device::CommittedKv v) {
                check(v.length == n && v.delta == delta);
                check(v.table.data() == pool->table().data() && v.pages.data() == pool->pages().data());
                check(v.table.size() == (n + 15) / 16 && v.table.back() == (n - 1) / 16);
                check(v.pages.size() == v.table.size() * kPageBytes);
                const auto rows = dsa_rows(layer, v.length, selected, v.table, v.pages.size() / kPageBytes);
                check(rows.size() == std::min(n, kDsaTopK));
                for (std::size_t i = 0; i < rows.size(); ++i) {
                    const auto token = n == first ? i : (i == 0 ? first : i - 1);
                    check(selected[i] == token && rows[i].page == token / 16);
                    check(rows[i].offsets[2] == 65536 + (layer * 16 + token % 16) * 128);
                }
            }, [] { return true; }, layer);
            rejects<std::invalid_argument>([&] { (void)slot.drain_read(key, (layer + 1) % kLayers); });
            check(slot.drain_read(key, layer));
        };
        check(!slot.append(key, first, 1, 2, [](auto layer, auto, auto) { return layer != kLayers - 1; }));
        for (std::size_t layer = 0; layer < kLayers; ++layer) inspect(first, 1, layer);
        check(slot.append(key, first, 1, 3, write));
        for (std::size_t layer = kLayers; layer > 0; --layer) inspect(first + 1, 3, layer - 1);
    }
    check(state.attempts == 1 && state.uploaded == 129 * sizeof(std::uint32_t));
}

void retry_resized_table(std::size_t original, std::size_t replacement,
                         std::size_t interrupted_bytes, std::size_t pages) {
    using namespace kestrel;
    State state{paged_budget(pending, original, 0).required()};
    const auto previous = state.free;
    state.fault = Fault::partial_upload;
    rejects<std::runtime_error>([&] { Storage pool(original, pending, Host{state}); });
    check(!state.live && state.free == previous && state.uploaded == interrupted_bytes);
    // Cross two table blocks in either direction. Even the last partial
    // entry must be replaced by the new identity map.
    state.fault = Fault::none;
    const auto needed = paged_budget(pending, replacement, 0).required();
    state.free = needed - 1;
    rejects<std::runtime_error>([&] { Storage retry(replacement, pending, Host{state}); });
    check(state.attempts == 1 && state.free == needed - 1 && !state.live);
    state.free = needed;
    {
        Storage retry(replacement, pending, Host{state});
        check(state.free == pending.required() && state.uploaded == interrupted_bytes + 4 * pages);
        check(retry.table().size() == pages && retry.pages().size() == pages * kPageBytes);
        for (std::size_t i = 0; i < retry.table().size(); ++i) check(retry.table()[i] == i);
        rejects<std::out_of_range>([&] { (void)retry.page(pages); });
    }
    check(!state.live && state.releases == 2 && state.attempts == 2);
    check(state.free == needed);
}

void resident_pool() {
    using namespace kestrel;
    constexpr KvIdentity model{1, 2, 3, 4};
    const auto budget = pending.required() + totalPageBytes(18) + pageTableBytes(18);
    State first{budget}, second{budget}, short_pool{budget};
    auto pool = std::make_shared<Storage>(18, pending, Host{first});
    auto other = std::make_shared<Storage>(18, pending, Host{second});
    auto smaller = std::make_shared<Storage>(17, pending, Host{short_pool});
    std::weak_ptr<Storage> held = pool;
    KvSlot slot(18);
    const auto key = slot.reset(model, pool);
    check(slot.append(key, 0, 1, 5, [](auto, auto, auto) { return true; }));
    pool.reset();
    check(!held.expired());
    rejects<std::invalid_argument>([&] { slot.reset(model, pool); });
    rejects<std::out_of_range>([&] { slot.reset(model, smaller); });
    unsigned launched = 0;
    auto launch = [&](device::CommittedKv view) {
        ++launched;
        check(view.delta == 5 && view.length == 1 && view.pages.data() == held.lock()->pages().data());
    };
    auto done = [] { return true; };
    rejects<std::invalid_argument>([&] { device::submit_kv_read(slot, key, other, launch, done); });
    check(!launched);
    device::submit_kv_read(slot, key, held.lock(), launch, done);
    rejects<std::logic_error>([&] { slot.reset(model, other); });
    check(launched == 1 && slot.drain_read(key));
    check(!held.expired() && !first.releases);
    const auto next = slot.reset(model, other);
    check(held.expired() && first.releases == 1 && slot.read(next).size() == 0);
    other.reset();
    check(second.live != 0);
    slot.reset(model);
    check(!second.live && second.releases == 1);
}

void sibling_pools() {
    using namespace kestrel;
    const auto budget = pending.required() + totalPageBytes(1) + pageTableBytes(1);
    State a{budget}, b{budget};
    struct Pair {
        Storage first, second;
        Pair(State& a, State& b) : first(1, pending, Host{a}), second(1, pending, Host{b}) {}
    };
    auto owner = std::make_shared<Pair>(a, b);
    std::shared_ptr<Storage> left(owner, &owner->first), right(owner, &owner->second);
    KvSlot slot(1);
    const auto key = slot.reset({1, 2, 3, 4}, left);
    auto write = [](auto, auto, auto) { return true; };
    check(slot.append(key, 0, 1, 3, write));
    unsigned launches = 0;
    auto launch = [&](device::CommittedKv view) {
        ++launches;
        check(view.pages.data() == right->pages().data() && view.delta == 4);
    };
    auto done = [] { return true; };
    // One allocation owner is not evidence that two pools have the same pages.
    rejects<std::invalid_argument>([&] { device::submit_kv_read(slot, key, right, launch, done); });
    const auto next = slot.reset(key.identity, right);
    check(slot.append(next, 0, 1, 4, write));
    rejects<std::invalid_argument>([&] { device::submit_kv_read(slot, next, left, launch, done); });
    rejects<std::invalid_argument>([&] { device::submit_kv_read(slot, key, right, launch, done); });
    check(launches == 0);
    device::submit_kv_read(slot, next, right, launch, done);
    check(launches == 1 && slot.drain_read(next));

    // Both streams can fail on the same layer. Draining one must not
    // release the other's read, even though the pools share an owner.
    KvSlot peer(1);
    const auto peer_key = peer.reset(key.identity, left);
    check(peer.append(peer_key, 0, 1, 7, write));
    struct PollError {};
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        auto poll = [calls = 0]() mutable {
            if (++calls == 1) throw PollError{};
            return true;
        };
        device::submit_kv_read(slot, next, right, launch, poll, layer);
        device::submit_kv_read(peer, peer_key, left, [&](device::CommittedKv view) {
            check(view.pages.data() == left->pages().data() && view.delta == 7);
        }, poll, layer);
        rejects<PollError>([&] { (void)slot.drain_read(next, layer); });
        rejects<PollError>([&] { (void)peer.drain_read(peer_key, layer); });
        check(peer.drain_read(peer_key, layer));
        rejects<std::logic_error>([&] { slot.reset(key.identity, left); });
        check(slot.drain_read(next, layer));
    }
    check(launches == 1 + kLayers && !a.releases && !b.releases);
}

void layer_completion() {
    using namespace kestrel;
    State state{pending.required() + totalPageBytes(1) + pageTableBytes(1)};
    auto pool = std::make_shared<Storage>(1, pending, Host{state});
    KvSlot slot(1);
    const auto key = slot.reset({1, 2, 3, 4}, pool);
    check(slot.append(key, 0, 1, 5, [&](std::size_t layer, auto, auto) {
        KvRow row;
        row.k[0] = float(layer + 1);
        store_row(pool->page(0), 0, layer, 0, 1, row);
        return true;
    }));
    std::size_t launches = 0, polls = 0;
    auto launch = [&](device::CommittedKv view) {
        check(load_row(view.pages, 0, launches, 0, view.length).k[0] == float(launches + 1));
        ++launches;
    };
    auto done = [&] { return ++polls % 2 == 0; };
    rejects<std::out_of_range>([&] { device::submit_kv_read(slot, key, pool, launch, done, kLayers); });
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        device::submit_kv_read(slot, key, pool, launch, done, layer);
        rejects<std::invalid_argument>([&] { (void)slot.drain_read(key); });
        check(!slot.drain_read(key, layer));
        rejects<std::invalid_argument>([&] { (void)slot.drain_read(key, (layer + 1) % kLayers); });
        rejects<std::logic_error>([&] { slot.reset(key.identity, pool); });
        check(launches == layer + 1 && polls == 2 * layer + 1);
        check(slot.drain_read(key, layer));
    }
    // Reverse the launch order after a polling exception on each layer.
    // A late notification from its neighbour must never poll the live read.
    struct PollError {};
    for (std::size_t i = kLayers; i > 0; --i) {
        const auto layer = i - 1;
        const auto adjacent = i % kLayers;
        unsigned calls = 0;
        auto verify = [&](device::CommittedKv view) {
            check(view.delta == 5 && view.length == 1 && view.table.size() == 1);
            check(load_row(view.pages, 0, layer, 0, 1).k[0] == float(i));
        };
        device::submit_kv_read(slot, key, pool, verify, [&] {
            if (++calls == 1) throw PollError{};
            return true;
        }, layer);
        rejects<PollError>([&] { (void)slot.drain_read(key, layer); });
        rejects<std::invalid_argument>([&] { (void)slot.drain_read(key, adjacent); });
        rejects<std::logic_error>([&] { device::submit_kv_read(slot, key, pool, verify, done, adjacent); });
        check(calls == 1 && slot.drain_read(key, layer) && calls == 2);
    }
    device::submit_kv_read(slot, key, pool, [](auto) {}, [] { return true; });
    rejects<std::invalid_argument>([&] { (void)slot.drain_read(key, 0); });
    check(slot.drain_read(key));
}

void generation_reuse() {
    using namespace kestrel;
    State state{pending.required() + totalPageBytes(2) + pageTableBytes(2)};
    auto pool = std::make_shared<Storage>(2, pending, Host{state});
    KvSlot slot(2);
    constexpr std::size_t layer = kLayers - 1;
    const auto old = slot.reset({1, 2, 3, 4}, pool);
    float value = 448;
    auto write = [&](auto l, auto token, Placement p) {
        KvRow row;
        row.k[l] = value;
        row.v[l] = -value;
        row.dsa[l] = value / 2;
        store_row(pool->page(p.page), p.page, l, token, 2, row);
        return true;
    };
    auto verify = [](device::CommittedKv view, std::size_t token, float expected) {
        for (std::size_t l = 0; l < kLayers; ++l) {
            const auto row = load_row(view.pages, 0, l, token, view.length);
            check(row.k[l] == expected && row.v[l] == -expected && row.dsa[l] == expected / 2);
        }
    };
    check(slot.append(old, 0, 1, 37, write));
    // Leave a mix of stale and unpublished rows in the same physical page.
    check(!slot.append(old, 1, 1, 38, [&](auto l, auto t, auto p) {
        return write(l, t, p) && l != 3;
    }));
    struct PollError {};
    bool fail = true;
    device::submit_kv_read(slot, old, pool, [&](auto view) { verify(view, 0, 448); }, [&] {
        if (fail) throw PollError{};
        return true;
    }, layer);
    rejects<PollError>([&] { (void)slot.drain_read(old, layer); });
    rejects<std::logic_error>([&] { slot.reset(old.identity, pool); });
    check(slot.read(old).delta() == 37);
    fail = false;
    check(slot.drain_read(old, layer));

    // Reuse the same physical page, identity, layer and committed length.
    // A delayed completion must not poll the new generation's stream.
    const auto next = slot.reset(old.identity, pool);
    check(next.generation == old.generation + 1 && slot.read(next).delta() == 0);
    value = 224;
    check(slot.append(next, 0, 1, 41, write));
    unsigned launches = 0, polls = 0;
    auto launch = [&](device::CommittedKv view) {
        ++launches;
        check(view.delta == 41 && view.length == 1);
        verify(view, 0, 224);
        rejects<std::out_of_range>([&] { (void)load_row(view.pages, 0, 0, 1, view.length); });
    };
    auto done = [&] { ++polls; return true; };
    rejects<std::invalid_argument>([&] { device::submit_kv_read(slot, old, pool, launch, done, layer); });
    rejects<std::invalid_argument>([&] { slot.append(old, 1, 1, 42, write); });
    device::submit_kv_read(slot, next, pool, launch, done, layer);
    rejects<std::invalid_argument>([&] { (void)slot.drain_read(old, layer); });
    check(launches == 1 && polls == 0 && slot.read(next).size() == 1);
    check(slot.drain_read(next, layer) && polls == 1);
    // All eight writes landed, but the final layer reported failure.
    // The resident pool must hide this row and overwrite it on retry.
    value = -448;
    check(!slot.append(next, 1, 1, 99, [&](auto l, auto t, auto p) {
        return write(l, t, p) && l != layer;
    }));
    device::submit_kv_read(slot, next, pool, launch, done, layer);
    check(launches == 2 && slot.drain_read(next, layer) && polls == 2);
    value = 112;
    check(slot.append(next, 1, 1, 42, write));
    device::submit_kv_read(slot, next, pool, [&](auto view) {
        check(view.delta == 42 && view.length == 2);
        verify(view, 0, 224);
        verify(view, 1, 112);
    }, done, layer);
    check(slot.drain_read(next, layer) && polls == 3);
    check(state.attempts == 1 && !state.releases);
}

void committed_read() {
    using namespace kestrel;
    constexpr KvIdentity model{1, 2, 3, 4};
    State state{pending.required() + totalPageBytes(33) + pageTableBytes(33)};
    // Pin a subobject of a larger backend allocation through its owning alias.
    struct Resident {
        Storage pool;
        explicit Resident(State& s) : pool(33, pending, Host{s}) {}
    };
    auto owner = std::make_shared<Resident>(state);
    std::shared_ptr<Storage> pool(owner, &owner->pool);
    owner.reset();
    std::weak_ptr<Storage> observer = pool;
    KvSlot slot(33);
    auto key = slot.reset(model);
    auto unexpected = [](auto) { throw std::runtime_error("unexpected launch"); };
    auto done = [] { return true; };
    rejects<std::out_of_range>([&] { device::submit_kv_read(slot, key, pool, unexpected, done); });
    KvRow row;
    auto write = [&](auto layer, auto token, Placement p) {
        store_row(pool->page(p.page), p.page, layer, token, 33, row);
        return true;
    };
    row.k[0] = 448;
    check(slot.append(key, 0, 15, 11, write));
    row.k[0] = 224;
    check(!slot.append(key, 15, 2, 12, [&](auto layer, auto token, Placement p) {
        write(layer, token, p);
        return token != 16 || layer != 3;
    }));
    rejects<std::invalid_argument>([&] { device::submit_kv_read(slot, key, pool, unexpected, {}); });
    // This slot has no bound pool. Only the completion callback will keep
    // storage alive, so a non-null address without an owner cannot launch.
    std::shared_ptr<Storage> borrowed(std::shared_ptr<Resident>{}, pool.get());
    rejects<std::invalid_argument>([&] {
        device::submit_kv_read(slot, key, borrowed, unexpected, done, 0);
    });
    rejects<std::logic_error>([&] { (void)slot.drain_read(key, 0); });
    struct LaunchError {};
    struct PollError {};
    int polls = 0;
    rejects<LaunchError>([&] {
        device::submit_kv_read(slot, key, pool, [&](device::CommittedKv view) {
            check(view.length == 15 && view.delta == 11 && view.pages.size() == kPageBytes);
            check(view.table.size() == 1 && view.table.data() == pool->table().data());
            check(view.pages.data() == pool->pages().data());
            rejects<std::out_of_range>([&] { (void)load_row(view.pages, 0, 0, 15, view.length); });
            throw LaunchError{};
        }, [&] {
            if (++polls == 2) throw PollError{};
            return polls == 3;
        });
    });
    pool.reset();
    check(!slot.drain_read(key));
    rejects<PollError>([&] { (void)slot.drain_read(key); });
    check(!observer.expired() && !state.releases);
    rejects<std::logic_error>([&] { slot.reset(model); });
    pool = observer.lock();
    rejects<std::logic_error>([&] { slot.append(key, 15, 2, 13, write); });
    check(slot.read(key).size() == 15 && slot.read(key).delta() == 11);
    check(slot.drain_read(key) && polls == 3);

    // Resume the same generation after the failed launch and failed poll.
    // Replace the dirty tail on both sides of the page boundary before reset.
    row.k[0] = 56;
    check(slot.append(key, 15, 2, 13, write));
    device::submit_kv_read(slot, key, pool, [&](device::CommittedKv view) {
        check(view.length == 17 && view.delta == 13 && view.table.size() == 2);
        check(view.pages.size() == 2 * kPageBytes);
        for (std::size_t token = 14; token < view.length; ++token) {
            const auto n = view.table[token / kPageTokens];
            check(n == token / kPageTokens);
            const auto page = view.pages.subspan(n * kPageBytes, kPageBytes);
            for (std::size_t layer = 0; layer < kLayers; ++layer)
                check(load_row(page, n, layer, token, view.length).k[0] == (token == 14 ? 448 : 56));
        }
    }, done, kLayers - 1);
    rejects<std::invalid_argument>([&] { (void)slot.drain_read(key); });
    check(slot.drain_read(key, kLayers - 1) && polls == 3);

    key = slot.reset(model);
    row.k[0] = 112;
    check(slot.append(key, 0, 17, 1, write));
    device::submit_kv_read(slot, key, pool, [&](device::CommittedKv view) {
        check(view.length == 17 && view.delta == 1 && view.pages.size() == 2 * kPageBytes);
        check(view.table.size() == 2 && state.uploaded == 3 * sizeof(std::uint32_t));
        for (std::size_t token = 0; token < view.length; ++token) {
            const auto n = view.table[token / kPageTokens];
            const auto page = view.pages.subspan(n * kPageBytes, kPageBytes);
            for (std::size_t layer = 0; layer < kLayers; ++layer)
                check(load_row(page, n, layer, token, view.length).k[0] == 112);
        }
    }, done);
    pool.reset();
    check(!observer.expired() && slot.drain_read(key));
    check(observer.expired() && state.releases == 1 && !state.live);

    // Both lengths round to two pages. Enforce the exact token capacity.
    auto smaller = std::make_shared<Storage>(17, pending, Host{state});
    check(slot.append(key, 17, 1, 2, [](auto, auto, auto) { return true; }));
    rejects<std::out_of_range>([&] { device::submit_kv_read(slot, key, smaller, unexpected, done); });
    slot.reset(model);
}

// Fill the table and payload in one allocation. After the 32K request,
// the shorter generation must not expose the old pages or last decode row.
void long_resident_replay() {
    using namespace kestrel;
    constexpr std::size_t capacity = 32768;
    const auto next = device::resident_kv_pending(capacity, true, pending.reserve);
    State state{paged_budget(next, capacity, 0).required()};
    auto pool = std::make_shared<Storage>(capacity, next, Host{state});
    KvSlot slot(capacity);
    for (std::size_t length : {32768, 8192}) {
        const auto key = slot.reset({1, 0, 1, 1}, pool);
        const auto prompt = length - 2; // Feed back only the first prediction.
        const auto boundary = length - kPageTokens;
        auto fixture = [&](std::size_t layer, std::size_t token) {
            KvRow row;
            const float peak = (length == capacity ? 448.f : -448.f) *
                               float(1 + token * kLayers + layer);
            row.k[layer] = peak;
            row.v[255 - layer] = -peak / 2;
            row.dsa[token % 128] = peak / 4;
            return row;
        };
        auto write = [&](std::size_t layer, std::size_t token, Placement p) {
            store_row(pool->page(p.page), p.page, layer, token, length, fixture(layer, token));
            return true;
        };
        auto finish = [](PrefillChunk chunk, std::uint64_t previous) {
            check(previous == chunk.position);
            return previous + chunk.count;
        };
        auto verify = [&](std::size_t visible) {
            device::submit_kv_read(slot, key, pool, [&](device::CommittedKv view) {
                check(view.length == visible && view.delta == visible);
                check(view.table.size() == (visible + 15) / 16);
                check(view.pages.size() == view.table.size() * kPageBytes);
                auto inspect = [&](std::size_t token) {
                    const auto n = view.table[token / kPageTokens];
                    check(n == token / kPageTokens);
                    const auto page = view.pages.subspan(n * kPageBytes, kPageBytes);
                    for (std::size_t layer = 0; layer < kLayers; ++layer) {
                        const auto row = load_row(page, n, layer, token, view.length);
                        const auto expected = fixture(layer, token);
                        check(row.k == expected.k && row.v == expected.v && row.dsa == expected.dsa);
                    }
                };
                if (visible == prompt + 1) {
                    for (std::size_t token = 0; token < visible; ++token) inspect(token);
                } else {
                    for (auto token : {std::size_t{0}, visible / 2, visible - 1}) inspect(token);
                }
                if (visible % kPageTokens) {
                    const auto n = view.table.back();
                    const auto page = view.pages.subspan(n * kPageBytes, kPageBytes);
                    rejects<std::out_of_range>([&] { (void)load_row(page, n, 0, visible, view.length); });
                }
            }, [] { return true; });
            check(slot.drain_read(key));
        };
        // Cancel on the last layer after dirtying the final page. Retry
        // with a different split and ensure that no staged bytes survive.
        check(!slot.prefill(key, 0, prompt, 2, kPageTokens, finish,
            [&](std::size_t layer, std::size_t token, Placement p) {
                if (token < boundary) return write(layer, token, p);
                store_row(pool->page(p.page), p.page, layer, token, length, KvRow{});
                return token + 1 != prompt || layer + 1 != kLayers;
            }));
        verify(boundary);
        rejects<std::out_of_range>([&] {
            slot.prefill(key, boundary, prompt - boundary, capacity - prompt + 1, 5, finish,
                         [](auto, auto, auto) { check(false); return false; });
        });
        verify(boundary);
        check(slot.prefill(key, boundary, prompt - boundary, 2, 5, finish, write));
        verify(prompt);
        check(slot.append(key, prompt, 1, prompt + 1, write));
        verify(prompt + 1);
    }
    check(state.attempts == 1 && state.uploaded == 2048 * sizeof(std::uint32_t));
    check(state.free == next.required());
}

void exercise(std::size_t capacity, Fault fault, std::uint64_t scratch = 0) {
    const auto count = (capacity + 15) / 16;
    const auto bytes = count * 83456 + ((count + 63) / 64) * 256;
    const auto needed = pending.required() + bytes + scratch;
    check(kestrel::paged_budget(pending, capacity, scratch).required() == needed);
    auto remaining = pending;
    remaining.workspace += scratch;
    State state{needed - 1};
    auto create = [&] { return Storage(capacity, remaining, Host{state}); };
    rejects<std::runtime_error>(create);
    check(state.attempts == 0 && !state.live);

    state.free = needed;
    state.fault = fault;
    if (fault == Fault::allocate) rejects<std::bad_alloc>(create);
    else rejects<std::runtime_error>(create);
    check(state.attempts == 1 && !state.live && state.free == needed);
    check(state.releases == (fault == Fault::allocate ? 0u : 1u));
    if (fault == Fault::partial_upload) check(state.uploaded == count * 2);

    const auto before = state.releases;
    const auto uploaded = state.uploaded;
    state.fault = Fault::none;
    {
        auto pool = create();
        check(pool.allocation_bytes() == bytes && state.live == bytes);
        check(state.uploaded == uploaded + count * 4);
        check(state.free == pending.required() + scratch);
        check(pool.pages().size() == count * 83456 && pool.table().size() == count);
        check(reinterpret_cast<std::uintptr_t>(pool.table().data()) % 256 == 0);
        check(reinterpret_cast<const std::uint8_t*>(pool.table().data()) ==
              pool.pages().data() + pool.pages().size());
        for (std::size_t page = 0; page < count; ++page) {
            check(pool.table()[page] == page);
            check(pool.page(page).data() == pool.pages().data() + page * 83456);
            check(pool.page(page).size() == 83456);
        }
        rejects<std::out_of_range>([&] { pool.page(count); });
        rejects<std::out_of_range>([&] { pool.page(std::numeric_limits<std::size_t>::max()); });
    }
    check(state.attempts == 2 && state.releases == before + 1);
    check(state.live == 0 && state.free == needed);
}
} // namespace

int main() {
    // Cross the first eviction with exactly the workspace that prefix.cu
    // leaves outstanding. No charge for already allocated short staging.
    for (auto n : {2048, 2049, 8192, 32768, 131072, 262144}) {
        const auto next = device::resident_kv_pending(n, true, pending.reserve);
        const auto expected = 24644u + (n > 2048 ? 4u * n : 0u);
        check(next.workspace == expected && next.required() == pending.reserve + expected);
        exercise(n, Fault::lost_byte, next.workspace);
    }
    check(device::resident_kv_pending(2048, false, 17).required() == 17);
    rejects<std::out_of_range>([] { device::resident_kv_pending(0, true, 0); });
    rejects<std::out_of_range>([] { device::resident_kv_pending(262145, true, 0); });
    rejects<std::overflow_error>([] {
        device::resident_kv_pending(2049, true, std::numeric_limits<std::uint64_t>::max()).required();
    });
    retry_resized_table(2049, 1024, 258, 64);
    retry_resized_table(1024, 2049, 128, 129);
    committed_table_boundary();
    resident_pool();
    sibling_pools();
    layer_completion();
    generation_reuse();
    committed_read();
    long_resident_replay();
    State state{std::numeric_limits<std::size_t>::max()};
    rejects<std::out_of_range>([&] { Storage(0, pending, Host{state}); });
    rejects<std::out_of_range>([&] { Storage(262145, pending, Host{state}); });
    rejects<std::overflow_error>([&] { Storage(1, {state.free, 0, 0, 0}, Host{state}); });
    check(!state.attempts);
    // Independently pin the maximum capacity and aligned table size.
    state.free = pending.required() + 16384u * 83456u + 65536u - 1;
    rejects<std::runtime_error>([&] { Storage(262144, pending, Host{state}); });
    check(!state.attempts);
    for (auto capacity : {1, 16, 17, 1024, 1025, 2049})
        for (auto fault : {Fault::allocate, Fault::upload, Fault::query_after,
                           Fault::lost_byte, Fault::unaligned})
            exercise(capacity, fault);
    // Reserve the real address range but touch only the table, never the
    // 1.27 GiB payload. Interrupt a table upload or lose a byte of reserve
    // after allocation, then retry each case at the exact budget.
    for (auto capacity : {8192, 32768, 131072, 262144})
        for (auto fault : {Fault::partial_upload, Fault::lost_byte})
            exercise(capacity, fault);
    // Keep the upcoming scorer allocation in the admission check even
    // when only its score count changes within an already allocated page.
    for (auto capacity : {2047, 2048, 2049, 8192, 32768, 131072, 262144})
        exercise(capacity, Fault::lost_byte, device::scored_kv_scratch_bytes(capacity));
}
