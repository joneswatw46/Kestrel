#include "kv_storage.hpp"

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

void exercise(std::size_t capacity, Fault fault) {
    const auto count = (capacity + 15) / 16;
    const auto bytes = count * 83456 + ((count + 63) / 64) * 256;
    const auto needed = pending.required() + bytes;
    State state{needed - 1};
    auto create = [&] { return Storage(capacity, pending, Host{state}); };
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
        check(state.free == pending.required());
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
}
