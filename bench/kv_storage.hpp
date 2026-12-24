#pragma once

#include "kv_budget.hpp"
#include "kv_slot.hpp"
#include <memory>
#include <numeric>
#include <span>
#include <vector>

namespace device::kv_detail {

// One slot has a fixed identity mapping, just like KvSlot. Device views do
// not establish visibility: the scheduler must hold the slot reader until
// the last use completes and limit reads to its committed token count.
template<class Backend>
class Storage {
    static std::size_t preflight(std::size_t capacity, kestrel::DeviceBudget pending,
                                 Backend& backend) {
        const auto budget = kestrel::paged_budget(pending, capacity, 0);
        budget.check_resident_capacity(backend.available());
        return kestrel::totalPageBytes(capacity) + kestrel::pageTableBytes(capacity);
    }

    std::size_t capacity_, page_count_, bytes_;
    typename Backend::Allocation allocation_;

public:
    // pending includes the reserve and all allocations still to be made
    // (including future scratch). Already resident tensors reduce available().
    Storage(std::size_t capacity, kestrel::DeviceBudget pending, Backend backend = {})
        : capacity_(capacity), page_count_(kestrel::pageCount(capacity)),
          bytes_(preflight(capacity, pending, backend)),
          allocation_(backend.allocate(bytes_)) {
        static_assert(kestrel::kPageBytes % kestrel::kAlign == 0);
        if (!allocation_.ptr ||
            reinterpret_cast<std::uintptr_t>(allocation_.ptr) % kestrel::kAlign)
            throw std::runtime_error("unaligned KV storage");

        // The table starts on a 256-byte boundary in the same allocation.
        // Upload only the addressable entries. Padding is never indexed.
        std::vector<std::uint32_t> indices(page_count_);
        std::iota(indices.begin(), indices.end(), std::uint32_t{0});
        backend.upload(allocation_.ptr + pages().size(), indices);
        pending.check_resident_capacity(backend.available());
    }
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    std::size_t capacity() const { return capacity_; }
    std::size_t allocation_bytes() const { return bytes_; }

    std::span<std::uint8_t> pages() {
        return {allocation_.ptr, page_count_ * kestrel::kPageBytes};
    }

    std::span<std::uint8_t> page(std::size_t number) {
        if (number >= page_count_) throw std::out_of_range("invalid KV page number");
        return pages().subspan(number * kestrel::kPageBytes, kestrel::kPageBytes);
    }

    std::span<const std::uint32_t> table() const {
        const auto* start = allocation_.ptr + page_count_ * kestrel::kPageBytes;
        return {reinterpret_cast<const std::uint32_t*>(start), page_count_};
    }
};

} // namespace device::kv_detail

namespace device {

// The slot and its pool use the same immutable identity map. Slice the
// already uploaded table rather than copying it on every decode step.
// length, not the size of the last page, limits reads within a partial page.
struct CommittedKv {
    std::span<const std::uint8_t> pages;
    std::span<const std::uint32_t> table;
    std::size_t length;
    std::uint64_t delta;
};

// Like KvSlot::submit_read, the scheduler must keep the slot and stream
// alive until drain_read succeeds. The completion check owns the pool even
// if the launch throws after enqueueing work or the caller drops its owner.
template<class Backend, class Launch>
void submit_kv_read(kestrel::KvSlot& slot, kestrel::KvSlot::Key key,
                    std::shared_ptr<kv_detail::Storage<Backend>> pool,
                    Launch&& launch, std::function<bool()> complete,
                    std::optional<std::size_t> layer = std::nullopt) {
    // An alias of an empty shared_ptr has an address but cannot pin storage.
    if (!pool || pool.use_count() == 0 || !complete)
        throw std::invalid_argument("missing KV pool or completion");
    const auto length = slot.read(key, pool.get()).size();
    if (!length || length > pool->capacity())
        throw std::out_of_range("invalid committed KV length");
    slot.submit_read(key, [&](const kestrel::KvSlot::Reader& reader) {
        launch(CommittedKv{pool->pages().first(kestrel::totalPageBytes(length)),
                           pool->table().first(reader.table().size()), length, reader.delta()});
    }, [pool, complete = std::move(complete)] { return complete(); }, layer);
}

} // namespace device
