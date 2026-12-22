#pragma once

#include "dsa_select.hpp"
#include "kv_prefill.hpp"

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace kestrel {

// IDs are provided by the owner of the weights and the FP8 page pool.
struct KvIdentity {
    std::uint64_t weights, adapter, format_version, scale_version;
    bool operator==(const KvIdentity&) const = default;
};

// One host scheduler serializes calls. The slot owns the page table, while
// the backing pages and Delta snapshots stay with the execution backend.
class KvSlot {
public:
    struct Key {
        KvIdentity identity;
        std::uint64_t generation;
        // Keep a unique lifetime token, never the page pool. A replacement
        // slot can reuse both this object's address and its generation number.
        std::shared_ptr<const void> lifetime{};
        bool operator==(const Key&) const = default;
    };

    explicit KvSlot(std::size_t capacity)
        : capacity_(capacity), pages_(pageCount(capacity)) {
        if (!capacity) throw std::invalid_argument("empty KV pool");
        // A single slot can use a fixed contiguous physical page range.
        std::iota(pages_.begin(), pages_.end(), std::uint32_t{0});
    }
    KvSlot(const KvSlot&) = delete;
    KvSlot& operator=(const KvSlot&) = delete;

    // Start a fresh sequence, even if the identity and prompt IDs match.
    Key reset(KvIdentity identity) {
        require_idle();
        if (key_.generation == std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("KV generation exhausted");
        // The last reference can run a backend deleter synchronously.
        // Do not allow it to start another request during the handoff.
        WriteGuard guard(writing_);
        key_.identity = identity;
        ++key_.generation;
        size_ = 0;
        delta_ = 0;
        pool_.reset();
        return key_;
    }

    // A resident generator can pin one physical pool across all layer reads
    // of this generation. Validate the replacement before retiring old state.
    template<class Pool>
    Key reset(KvIdentity identity, std::shared_ptr<Pool> pool) {
        // An alias of an empty shared_ptr can be non-null yet pin nothing.
        if (!pool || pool.use_count() == 0)
            throw std::invalid_argument("missing resident KV pool");
        if (pool->capacity() < capacity_) throw std::out_of_range("undersized resident KV pool");
        auto next = reset(identity);
        pool_ = std::move(pool);
        return next;
    }

    // Release on the scheduler only after the last device read completes.
    // The slot and backing pool must outlive all readers.
    class Reader {
        friend class KvSlot;
        KvSlot& slot_;
        explicit Reader(KvSlot& slot) : slot_(slot) { ++slot_.readers_; }

    public:
        Reader(const Reader&) = delete;
        Reader& operator=(const Reader&) = delete;
        ~Reader() { --slot_.readers_; }
        std::size_t size() const { return slot_.size_; }
        std::uint64_t delta() const { return slot_.delta_; }
        std::span<const std::uint32_t> table() const {
            return {slot_.pages_.data(), pageCount(size())};
        }
        Placement row(std::size_t layer, std::size_t token) const {
            return locate(layer, token, size());
        }
        // Pair these absolute positions with table() while this reader is
        // pinned. An aborted prefill can leave scores for unpublished rows.
        std::vector<std::uint32_t> select(std::span<const float> scores,
                                          std::size_t query) const {
            if (query >= size() || query >= scores.size())
                throw std::out_of_range("query outside committed KV scores");
            return select_dsa_positions(scores.first(query + 1), query);
        }
    };

    [[nodiscard]] Reader read(Key key) {
        check(key);
        return Reader(*this);
    }

    [[nodiscard]] Reader read(Key key, const void* pool) {
        check(key);
        if (pool_ && pool_.get() != pool) throw std::invalid_argument("wrong resident KV pool");
        return Reader(*this);
    }

    // One outstanding stream per slot. submit borrows the Reader for the
    // call only. Its table and Delta remain pinned until drain_read succeeds.
    // Keep the stream and backing pool alive even if submit partially fails.
    // An untagged read covers the stream as a whole. A layer-specific
    // submission must be drained by that same layer, even after a failed poll.
    template<class Submit>
    void submit_read(Key key, Submit&& submit, std::function<bool()> complete,
                     std::optional<std::size_t> layer = std::nullopt) {
        check(key);
        require_idle();
        if (!complete) throw std::invalid_argument("missing KV completion check");
        if (layer && *layer >= kLayers) throw std::out_of_range("invalid KV read layer");
        const Reader reader(*this);
        read_layer_ = layer;
        complete_ = std::move(complete);
        submit(reader);
    }

    // A failed poll or exception leaves the original completion check in
    // place. Hold a reader during the callback to reject recursive drains.
    [[nodiscard]] bool drain_read(Key key, std::optional<std::size_t> layer = std::nullopt) {
        check(key);
        if (readers_ || !complete_) throw std::logic_error("no drainable KV read");
        if (layer != read_layer_) throw std::invalid_argument("wrong KV completion layer");
        const Reader reader(*this);
        if (!complete_()) return false;
        complete_ = {};
        read_layer_.reset();
        return true;
    }

    // write must finish each row (K, V, DSA and scales) before returning.
    // Stage Delta separately. On cancellation or exception no reader sees
    // the tail, and every row in the next append is written again.
    template<class Write>
    bool append(Key key, std::size_t first, std::size_t count,
                std::uint64_t next_delta, Write&& write) {
        return append_chunk(key, {first, count}, write,
                            [next_delta](PrefillChunk, std::uint64_t) { return next_delta; });
    }

    // Admit the entire prompt and output before writing any chunk.
    // finish(chunk, committed_delta) supplies a staged Delta handle only
    // after all KV rows succeed. Retry a cancelled tail from read(key).size().
    template<class Finish, class Write>
    bool prefill(Key key, std::size_t first, std::size_t prompt, std::size_t output,
                 std::size_t chunk_limit, Finish&& finish, Write&& write) {
        check(key);
        require_idle();
        const auto remaining = capacity_ - size_;
        if (first != size_ || prompt > remaining || output > remaining - prompt)
            throw std::out_of_range("invalid KV prefill range");
        return visit_prefill(first, prompt, output, chunk_limit, [&](PrefillChunk chunk) {
            return append_chunk(key, chunk, write, finish);
        });
    }

private:
    struct WriteGuard {
        bool& flag;
        explicit WriteGuard(bool& writing) : flag(writing) { flag = true; }
        ~WriteGuard() { flag = false; }
    };

    template<class Write, class Finish>
    bool append_chunk(Key key, PrefillChunk chunk, Write& write, Finish&& finish) {
        check(key);
        require_idle();
        const auto [first, count] = chunk;
        if (first != size_ || !count || count > capacity_ - size_)
            throw std::out_of_range("invalid KV append range");
        WriteGuard guard(writing_);

        const auto end = first + count;
        for (auto token = first; token < end; ++token)
            for (std::size_t layer = 0; layer < kLayers; ++layer)
                if (!write(std::size_t{layer}, std::size_t{token}, locate(layer, token, end)))
                    return false;
        delta_ = finish(chunk, std::uint64_t{delta_});
        size_ = end;
        return true;
    }

    void check(Key key) const {
        if (!key_.generation || key != key_)
            throw std::invalid_argument("stale KV key");
        if (writing_) throw std::logic_error("KV write in progress");
    }
    void require_idle() const {
        if (writing_ || readers_ || complete_) throw std::logic_error("KV slot busy");
    }

    std::size_t capacity_, size_ = 0, readers_ = 0;
    std::vector<std::uint32_t> pages_;
    Key key_{{}, 0, std::make_shared<char>()};
    std::uint64_t delta_ = 0;
    bool writing_ = false;
    std::shared_ptr<const void> pool_;
    std::optional<std::size_t> read_layer_;
    std::function<bool()> complete_;
};

} // namespace kestrel
