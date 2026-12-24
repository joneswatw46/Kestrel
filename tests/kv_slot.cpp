#include "kv_slot.hpp"
#include "dsa_rows.hpp"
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

void check_resident_visible_pages() {
    struct Pool { std::size_t capacity() const { return kMaxTokens; } };
    auto pool = std::make_shared<Pool>();
    KvSlot slot(kMaxTokens);
    constexpr KvIdentity model{7, 4, 1, 1};
    auto key = slot.reset(model, pool);
    for (std::size_t length : {262144, 1, 2049, 16, 17, 2048, 15, 32768}) {
        const auto stale = key;
        key = slot.reset(model, pool);
        reject<std::invalid_argument>([&] { (void)slot.read(stale, pool.get()); });
        check(slot.read(key).table().empty() && slot.read(key).delta() == 0);
        check(slot.append(key, 0, length, length, [](auto, auto, auto) { return true; }));
        auto view = slot.read(key, pool.get());
        check(view.delta() == length && view.size() == length);
        check(view.table().size() == (length + 15) / 16);
        check(view.table().back() == (length - 1) / 16);
        reject<std::out_of_range>([&] { view.row(0, length); });
    }
}

void check_completion_release() {
    KvSlot slot(17);
    constexpr KvIdentity model{7, 4, 1, 1};
    const auto key = slot.reset(model);
    auto write = [](auto, auto, auto) { return true; };
    check(slot.append(key, 0, 16, 12, write));
    int released = 0, rejected = 0;
    // Releasing the callback can synchronously reenter the scheduler.
    auto release = [&](int*) noexcept {
        ++released;
        try { (void)slot.reset(model); } catch (const std::logic_error&) { ++rejected; }
        try { slot.append(key, 16, 1, 13, write); } catch (const std::logic_error&) { ++rejected; }
        try { (void)slot.drain_read(key, 0); } catch (const std::logic_error&) { ++rejected; }
    };
    bool done = false;
    slot.submit_read(key, [](const auto&) {},
                     [&, guard = std::shared_ptr<int>(&released, release)] { return done; }, 0);
    check(!slot.drain_read(key, 0) && released == 0);
    done = true;
    check(slot.drain_read(key, 0) && released == 1 && rejected == 3);
    check(slot.read(key).delta() == 12);
    check(slot.append(key, 16, 1, 13, write));
    check(slot.read(key).size() == 17 && slot.read(key).delta() == 13);
}

void check_slot_replacement() {
    constexpr KvIdentity model{7, 4, 1, 1};
    std::optional<KvSlot> owner;
    auto stale = owner.emplace(1).reset(model);
    // Rebuild in the same storage with the same identity and layer. An old
    // key must neither publish a row nor complete the replacement's read.
    auto& slot = owner.emplace(1);
    const auto current = slot.reset(model);
    unsigned writes = 0, polls = 0;
    auto write = [&](auto, auto, auto) { ++writes; return true; };
    reject<std::invalid_argument>([&] { (void)slot.read(stale); });
    reject<std::invalid_argument>([&] { slot.append(stale, 0, 1, 7, write); });
    check(!writes && slot.append(current, 0, 1, 8, write));
    slot.submit_read(current, [](const auto& view) { check(view.delta() == 8); },
                     [&] { ++polls; return true; }, 0);
    reject<std::invalid_argument>([&] { (void)slot.drain_read(stale, 0); });
    check(!polls && slot.drain_read(current, 0) && polls == 1);
}

void check_cross_slot_completion() {
    constexpr KvIdentity model{7, 4, 1, 1};
    constexpr auto layer = kLayers - 1;
    KvSlot left(17), right(17);
    const auto a = left.reset(model), b = right.reset(model);
    check(a.generation == b.generation);
    auto write = [](auto, auto, auto) { return true; };
    check(left.append(a, 0, 16, 12, write) && right.append(b, 0, 16, 24, write));
    check(!left.append(a, 16, 1, 13, [](auto l, auto, auto) { return l != 3; }));
    unsigned first = 0, second = 0;
    left.submit_read(a, [](const auto& r) { check(r.delta() == 12 && r.table().size() == 1); },
                     [&] { return ++first == 2; }, layer);
    right.submit_read(b, [](const auto& r) { check(r.delta() == 24); },
                      [&] { ++second; return true; }, layer);
    // Matching identity, generation and layer cannot authorize the peer's poll.
    reject<std::invalid_argument>([&] { (void)left.drain_read(b, layer); });
    reject<std::invalid_argument>([&] { (void)right.drain_read(a, layer); });
    check(!first && !second && !left.drain_read(a, layer));
    check(right.drain_read(b, layer) && second == 1);
    const auto next = right.reset(model);
    check(right.append(next, 0, 1, 25, write));
    reject<std::logic_error>([&] { left.reset(model); });
    check(left.drain_read(a, layer) && first == 2);
    check(left.append(a, 16, 1, 13, write));
    check(left.read(a).delta() == 13 && right.read(next).delta() == 25);
}

void check_nested_drain() {
    constexpr KvIdentity model{7, 4, 1, 1};
    KvSlot left(17), right(17);
    const auto a = left.reset(model), b = right.reset(model);
    const auto write = [](auto, auto, auto) { return true; };
    check(left.append(a, 0, 17, 61, write) && right.append(b, 0, 1, 62, write));
    unsigned outer = 0, inner = 0;
    KvSlot::Key next{};
    right.submit_read(b, [](const auto& r) { check(r.delta() == 62); }, [&] {
        ++inner;
        // A nested scheduler may inspect the first stream, but cannot
        // complete it recursively or allow either slot to be reset here.
        reject<std::logic_error>([&] { (void)left.drain_read(a, 0); });
        reject<std::logic_error>([&] { left.reset(model); });
        reject<std::logic_error>([&] { right.reset(model); });
        return true;
    }, 0);
    left.submit_read(a, [](const auto& r) { check(r.table().size() == 2); }, [&] {
        if (++outer == 1) {
            check(right.drain_read(b, 0) && inner == 1);
            next = right.reset(model);
            check(right.append(next, 0, 1, 63, write));
            return false;
        }
        return true;
    }, 0);
    check(!left.drain_read(a, 0) && outer == 1);
    check(left.read(a).delta() == 61 && right.read(next).delta() == 63);
    reject<std::logic_error>([&] { left.reset(model); });
    check(left.drain_read(a, 0) && outer == 2 && inner == 1);
    check(left.read(a).table().size() == 2 && right.read(next).table().size() == 1);
}

void check_interrupted_layer() {
    struct Pool { std::size_t capacity() const { return 1; } };
    struct LaunchError {};
    auto owner = std::make_shared<Pool>();
    std::weak_ptr<Pool> pinned = owner;
    KvSlot slot(1);
    auto key = slot.reset({7, 4, 1, 1}, std::move(owner));
    check(slot.append(key, 0, 1, 29, [](auto, auto, auto) { return true; }));
    unsigned polls = 0;
    // A launch may throw after the layer has begun reading the table.
    reject<LaunchError>([&] {
        slot.submit_read(key, [](const auto& r) {
            check(r.table().size() == 1);
            throw LaunchError{};
        }, [&] { ++polls; return true; }, 0);
    });
    {
        auto reader = slot.read(key);
        reject<std::logic_error>([&] { (void)slot.drain_read(key, 0); });
        check(reader.delta() == 29 && !pinned.expired() && !polls);
    }
    reject<std::invalid_argument>([&] { (void)slot.drain_read(key, 1); });
    check(!polls && slot.drain_read(key, 0) && polls == 1);

    // Same generation, different layer. A duplicate completion for layer
    // zero must not poll layer one or permit replacing its resident pool.
    struct PollError {};
    slot.submit_read(key, [](const auto&) {}, [&] {
        if (++polls == 2) throw PollError{};
        return true;
    }, 1);
    reject<std::invalid_argument>([&] { (void)slot.drain_read(key, 0); });
    reject<std::logic_error>([&] { slot.reset(key.identity); });
    check(!pinned.expired() && polls == 1);
    reject<PollError>([&] { (void)slot.drain_read(key, 1); });
    reject<std::logic_error>([&] { slot.reset(key.identity, std::make_shared<Pool>()); });
    reject<std::invalid_argument>([&] { (void)slot.drain_read(key, 0); });
    check(!pinned.expired() && slot.read(key, pinned.lock().get()).delta() == 29);
    check(polls == 2 && slot.drain_read(key, 1) && polls == 3);
    check(!pinned.expired());
    const auto next = slot.reset(key.identity);
    check(pinned.expired() && slot.read(next).delta() == 0);
}

void check_retired_pool_completion() {
    struct Pool { std::size_t capacity() const { return 1; } };
    constexpr KvIdentity model{7, 4, 1, 1};
    KvSlot slot(1);
    auto old_pool = std::make_shared<Pool>(), current_pool = std::make_shared<Pool>();
    std::weak_ptr<Pool> old_owner = old_pool, current_owner = current_pool;
    auto write = [](auto, auto, auto) { return true; };
    const auto old = slot.reset(model, old_pool);
    check(slot.append(old, 0, 1, 15, write));
    slot.submit_read(old, [](const auto&) {}, [] { return true; }, kLayers - 1);
    check(slot.drain_read(old, kLayers - 1));

    unsigned polls = 0;
    const auto key = slot.reset(model, std::move(current_pool));
    check(slot.append(key, 0, 1, 16, write));
    slot.submit_read(key, [](const auto& r) { check(r.delta() == 16); },
                     [&] { return ++polls == 2; }, 0);
    {
        // A duplicate last-layer notification still owns the retired pool.
        // Even substituting the current generation or layer cannot advance
        // the first layer of the replacement pool.
        auto delayed = [&, old, pool = std::move(old_pool)] {
            reject<std::invalid_argument>([&] { (void)slot.read(key, pool.get()); });
            reject<std::invalid_argument>([&] { (void)slot.drain_read(old, kLayers - 1); });
            reject<std::invalid_argument>([&] { (void)slot.drain_read(old, 0); });
            reject<std::invalid_argument>([&] { (void)slot.drain_read(key, kLayers - 1); });
        };
        delayed();
        check(!old_owner.expired() && !polls && !slot.drain_read(key, 0));
        delayed();
        check(polls == 1 && !current_owner.expired());
    }
    check(old_owner.expired() && !current_owner.expired());
    check(slot.drain_read(key, 0) && polls == 2 && slot.read(key).delta() == 16);
    (void)slot.reset(model);
    check(current_owner.expired());
}

void check_pool_replacement() {
    struct Pool { std::size_t capacity() const { return 1; } };
    constexpr KvIdentity model{7, 4, 1, 1};
    unsigned releases = 0, refused = 0, polls = 0;
    KvSlot::Key old;
    KvSlot slot(1);
    auto release = [&](Pool* pool) {
        delete pool;
        ++releases;
        // Returning a pool to the backend can run scheduler callbacks.
        // A nested request must not replace the incoming generation.
        try { (void)slot.reset({8, 5, 1, 1}); }
        catch (const std::logic_error&) { ++refused; }
        // The scheduler may also deliver the old completion while it
        // recycles the backing pool. It must already be stale here.
        try { (void)slot.drain_read(old, 0); }
        catch (const std::invalid_argument&) { ++refused; }
    };
    old = slot.reset(model, std::shared_ptr<Pool>(new Pool, release));
    auto write = [](auto, auto, auto) { return true; };
    check(slot.append(old, 0, 1, 19, write));
    slot.submit_read(old, [](const auto&) {}, [&] { ++polls; return true; }, 0);
    check(slot.drain_read(old, 0));
    const auto pool = std::make_shared<Pool>();
    const auto next = slot.reset(model, pool);
    check(releases == 1 && refused == 2 && polls == 1);
    check(next.generation == old.generation + 1 && next.identity == model);
    reject<std::invalid_argument>([&] { (void)slot.read(old); });
    check(slot.read(next, pool.get()).size() == 0 && slot.read(next).delta() == 0);
    check(slot.append(next, 0, 1, 20, write));
    check(slot.read(next, pool.get()).delta() == 20);
}

void check_pool_alias() {
    struct Pool {
        unsigned probes = 0;
        std::size_t capacity() { ++probes; return 1; }
    };
    struct Backend { Pool pool; };
    constexpr KvIdentity model{7, 4, 1, 1};
    KvSlot slot(1);
    auto backend = std::make_shared<Backend>();
    std::weak_ptr<Backend> held = backend;
    // An owning alias into a larger allocation must keep the allocation alive.
    const auto key = slot.reset(model, std::shared_ptr<Pool>(backend, &backend->pool));
    auto* address = &backend->pool;
    backend.reset();
    check(!held.expired());
    check(slot.append(key, 0, 1, 13, [](auto, auto, auto) { return true; }));
    // Same address but no control block: replacing the last owner with this
    // alias would release the backing storage during the reset itself.
    std::shared_ptr<Pool> borrowed(std::shared_ptr<Backend>{}, address);
    reject<std::invalid_argument>([&] { slot.reset(model, borrowed); });
    check(!held.expired() && address->probes == 1 && slot.read(key, address).delta() == 13);
    slot.submit_read(key, [](const auto& r) { check(r.size() == 1); },
                     [&] { return !held.expired(); }, 0);
    check(slot.drain_read(key, 0));
    const auto next = slot.reset(model);
    check(held.expired() && next.generation == key.generation + 1);
}

void check_stream_read() {
    constexpr KvIdentity model{7, 4, 1, 1};
    KvSlot slot(33);
    auto stale = slot.reset(model);
    auto key = slot.reset(model);
    auto write = [](auto, auto, auto) { return true; };
    check(slot.append(key, 0, 17, 42, write));
    std::span<const std::uint32_t> table;
    auto submit = [&](const KvSlot::Reader& reader) {
        check(reader.size() == 17 && reader.delta() == 42);
        table = reader.table();
        reject<std::logic_error>([&] { (void)slot.drain_read(key); });
    };
    reject<std::invalid_argument>([&] { slot.submit_read(key, submit, {}); });
    check(table.empty());
    struct StreamFailure {};
    unsigned polls = 0;
    slot.submit_read(key, submit, [&] {
        reject<std::logic_error>([&] { (void)slot.drain_read(key); });
        reject<std::logic_error>([&] { slot.reset(model); });
        check(table.size() == 2 && table[0] == 0 && table[1] == 1);
        if (++polls == 2) throw StreamFailure{};
        return polls == 3;
    });
    auto busy = [&] {
        reject<std::logic_error>([&] { slot.reset(model); });
        reject<std::logic_error>([&] { slot.append(key, 17, 1, 43, write); });
        reject<std::logic_error>([&] { slot.submit_read(key, submit, [] { return true; }); });
        check(slot.read(key).size() == 17 && slot.read(key).delta() == 42);
    };
    reject<std::invalid_argument>([&] { (void)slot.drain_read(stale); });
    check(!slot.drain_read(key));
    busy();
    reject<StreamFailure>([&] { (void)slot.drain_read(key); });
    busy();
    check(slot.drain_read(key) && polls == 3);
    reject<std::logic_error>([&] { (void)slot.drain_read(key); });

    // The first launch may still use the page table when the second fails.
    reject<StreamFailure>([&] {
        slot.submit_read(key, [&](const auto& reader) {
            submit(reader);
            throw StreamFailure{};
        }, [] { return true; });
    });
    busy();
    check(slot.drain_read(key));
    auto next = slot.reset(model);
    reject<std::invalid_argument>([&] { (void)slot.drain_read(key); });
    check(slot.read(next).table().empty() && slot.read(next).delta() == 0);
    check(slot.append(next, 0, 1, 1, write));
    check(slot.read(next).size() == 1 && slot.read(next).delta() == 1);
}

void check_finish_retry() {
    struct FinishFailure {};
    constexpr PrefillChunk chunks[]{{2046, 2}, {2048, 4}, {2052, 2}};
    constexpr std::uint64_t deltas[]{19, 59, 181, 545};
    for (std::size_t fault = 0; fault < 3; ++fault) {
        KvSlot slot(2055);
        const auto key = slot.reset({7, 4, 1, 1});
        check(slot.append(key, 0, 2046, deltas[0], [](auto, auto, auto) { return true; }));
        std::size_t committed = 0, row = 0;
        bool retry = false;
        auto write = [&](auto layer, auto token, auto) {
            check(committed < 3 && token == chunks[committed].position + row / kLayers);
            check(layer == row % kLayers);
            ++row;
            return true;
        };
        auto finish = [&](PrefillChunk chunk, std::uint64_t previous) {
            check(committed < 3 && chunk.position == chunks[committed].position);
            check(chunk.count == chunks[committed].count && row == chunk.count * kLayers);
            check(previous == deltas[committed]);
            const auto staged = 3 * previous + chunk.count;
            row = 0;
            if (!retry && committed == fault) throw FinishFailure{};
            ++committed;
            return staged;
        };
        reject<FinishFailure>([&] { slot.prefill(key, 2046, 8, 1, 4, finish, write); });
        const auto start = slot.read(key).size();
        check(committed == fault && start == chunks[fault].position);
        check(slot.read(key).delta() == deltas[fault]);
        // The failed chunk was fully written. Replay every row from the
        // committed Delta, including the partial page at the 2048 boundary.
        retry = true;
        check(slot.prefill(key, start, 2054 - start, 1, 4, finish, write));
        check(committed == 3 && slot.read(key).size() == 2054 && slot.read(key).delta() == deltas[3]);
    }
}

void check_interleaved_prefill() {
    constexpr KvIdentity model{7, 4, 1, 1};
    KvSlot left(20), right(20);
    const auto a = left.reset(model), b = right.reset(model);
    auto write = [](auto, auto, auto) { return true; };
    check(left.append(a, 0, 15, 3, write));
    check(right.append(b, 0, 15, 7, write));
    auto stage = [](PrefillChunk chunk, std::uint64_t prior) {
        return 10 * prior + chunk.count;
    };
    // Both requests cross the page boundary. Reject the second chunk
    // of the nested request during its write and the outer one at finish.
    struct FinishError {};
    auto finish = [&](PrefillChunk chunk, std::uint64_t prior) {
        if (chunk.position == 15) return stage(chunk, prior);
        check(prior == 31 && chunk.position == 16);
        check(!right.prefill(b, 15, 4, 1, 3, stage, [](auto layer, auto token, auto) {
            return token != 18 || layer != kLayers - 1;
        }));
        check(right.read(b).size() == 16 && right.read(b).delta() == 71);
        throw FinishError{};
    };
    reject<FinishError>([&] { left.prefill(a, 15, 4, 1, 3, finish, write); });
    check(left.read(a).size() == 16 && left.read(a).delta() == 31);
    check(right.prefill(b, 16, 3, 1, 3, stage, write));
    check(left.prefill(a, 16, 3, 1, 3, stage, write));
    check(left.read(a).size() == 19 && left.read(a).delta() == 313);
    check(right.read(b).size() == 19 && right.read(b).delta() == 713);
}

void check_prefill() {
    KvSlot slot(2061);
    constexpr KvIdentity model{7, 4, 1, 1};
    auto stale = slot.reset(model);
    auto key = slot.reset(model);
    check(slot.append(key, 0, 2043, 91, [](auto, auto, auto) { return true; }));
    std::size_t writes = 0, commits = 0;
    bool cancel = true;
    auto write = [&](auto l, auto t, Placement p) {
        check(t == 2043 + writes / kLayers && l == writes % kLayers && p.page == t / 16);
        ++writes;
        return !(cancel && t == 2050 && l == 6);
    };
    auto finish = [&](PrefillChunk c, std::uint64_t previous) {
        reject<std::logic_error>([&] { slot.reset(model); });
        check(previous == 91 + commits);
        constexpr PrefillChunk expected[]{{2043, 5}, {2048, 7}, {2055, 3}};
        check(commits < 3 && c.position == expected[commits].position &&
              c.count == expected[commits].count);
        ++commits;
        return previous + 1;
    };
    auto run = [&](auto start, auto prompt, auto output) {
        return slot.prefill(key, start, prompt, output, 7, finish, write);
    };
    const auto huge = std::numeric_limits<std::size_t>::max();
    reject<std::out_of_range>([&] { run(2043, 19, 0); });
    reject<std::out_of_range>([&] { run(2043, 15, 4); });
    reject<std::out_of_range>([&] { run(2043, huge, 0); });
    reject<std::out_of_range>([&] { run(2043, 1, huge); });
    reject<std::invalid_argument>([&] { slot.prefill(stale, 2043, 1, 0, 7, finish, write); });
    reject<std::invalid_argument>([&] { slot.prefill(key, 2043, 1, 0, 0, finish, write); });
    {
        auto pinned = slot.read(key);
        reject<std::logic_error>([&] { run(2043, 15, 3); });
        check(pinned.size() == 2043 && pinned.delta() == 91);
    }
    check(writes == 0 && commits == 0);
    check(!run(2043, 15, 3));
    check(writes == 7 * kLayers + 7 && commits == 1);
    check(slot.read(key).size() == 2048 && slot.read(key).delta() == 92);
    std::vector<float> scores(2058, 0.f);
    scores[2050] = 3;
    scores[2047] = 2;
    scores[2048] = 1;
    {
        auto reader = slot.read(key);
        reject<std::out_of_range>([&] { reader.select(scores, 2048); });
        reject<std::out_of_range>([&] { reader.select({}, 2047); });
        const auto selected = reader.select(scores, 2047);
        check(selected.size() == 2048 && selected.front() == 2047);
    }
    reject<std::out_of_range>([&] { run(2043, 1, 0); });
    cancel = false;
    writes = 5 * kLayers;
    struct DeltaFailure {};
    reject<DeltaFailure>([&] {
        slot.prefill(key, 2048, 10, 3, 7,
                     [](auto, auto) -> std::uint64_t { throw DeltaFailure{}; }, write);
    });
    check(slot.read(key).size() == 2048 && slot.read(key).delta() == 92);
    writes = 5 * kLayers;
    check(run(2048, 10, 3));
    check(run(2058, 0, 3));
    check(writes == 15 * kLayers && commits == 3);
    check(slot.read(key).size() == 2058 && slot.read(key).delta() == 94);
    auto reader = slot.read(key);
    const auto selected = reader.select(scores, 2048);
    check(selected.size() == 2048 && selected[0] == 2047 && selected[1] == 2048);
    const auto rows = dsa_rows(7, reader.size(), selected, reader.table(), reader.table().size());
    check(rows[0].page == 127 && rows[1].page == 128);
    check(reader.select(scores, 2057).front() == 2050);
}
}

int main() {
    check_completion_release();
    check_resident_visible_pages();
    check_slot_replacement();
    check_cross_slot_completion();
    check_nested_drain();
    check_interrupted_layer();
    check_retired_pool_completion();
    check_pool_replacement();
    check_pool_alias();
    check_stream_read();
    check_finish_retry();
    check_interleaved_prefill();
    check_prefill();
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
        auto wrong = key;
        wrong.identity = identity;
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
    // Keep the score buffer and pages dirty across a same-model reset.
    // One high-scoring row shares the next prompt's page, the other does not.
    std::vector<float> scores(17);
    scores[15] = 4;
    scores[16] = 5;
    std::vector<std::uint32_t> ranking;
    {
        auto pinned = slot.read(key);
        ranking = pinned.select(scores, 16);
        check(ranking.size() == 17 && ranking[0] == 16 && ranking[1] == 15);
        reject<std::logic_error>([&] { slot.reset(model); });
        check(pinned.delta() == 14 && pinned.select(scores, 16) == ranking);
    }
    auto old = key;
    key = slot.reset(model);
    reject<std::invalid_argument>([&] { (void)slot.read(old); });
    reject<std::invalid_argument>([&] { slot.append(old, 0, 1, 1, write); });
    replay(0, 0);
    value = 448;
    check(slot.append(key, 0, 1, 1, write));
    replay(1, 1);
    scores[1] = 1;
    scores[2] = -1;
    check(slot.prefill(key, 1, 2, 0, 2, [](PrefillChunk, std::uint64_t previous) {
        check(previous == 1);
        return previous + 1;
    }, write));
    replay(3, 2);
    {
        auto fresh = slot.read(key);
        check(fresh.select(scores, 2) == std::vector<std::uint32_t>{1, 0, 2});
        for (auto token : {15, 16}) {
            reject<std::out_of_range>([&] { fresh.row(7, token); });
            reject<std::out_of_range>([&] { fresh.select(scores, token); });
        }
        reject<std::invalid_argument>([&] {
            (void)dsa_rows(7, fresh.size(), ranking, fresh.table(), pageCount(17));
        });
    }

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
