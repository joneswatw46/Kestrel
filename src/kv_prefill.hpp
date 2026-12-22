#pragma once
#include <cstddef>
#include <stdexcept>
#include "kv_page.hpp"

namespace kestrel {

struct PrefillChunk {
    std::size_t position;
    std::size_t count;
};

template<class Emit>
bool visit_prefill(std::size_t committed,
                   std::size_t prompt,
                   std::size_t output,
                   std::size_t chunk_limit,
                   Emit&& emit) {
    if (chunk_limit == 0) {
        throw std::invalid_argument("chunk_limit cannot be zero");
    }
    if (committed > kMaxTokens) {
        throw std::out_of_range("committed exceeds kMaxTokens");
    }
    const std::size_t after_committed = kMaxTokens - committed;
    if (prompt > after_committed) {
        throw std::out_of_range("committed + prompt exceeds kMaxTokens");
    }
    if (output > after_committed - prompt) {
        throw std::out_of_range("committed + prompt + output exceeds kMaxTokens");
    }

    std::size_t position = committed;
    std::size_t remaining = prompt;
    while (remaining != 0) {
        const std::size_t page_remaining =
            kPageTokens - (position % kPageTokens);
        std::size_t count = remaining;
        if (count > chunk_limit) count = chunk_limit;
        if (count > page_remaining) count = page_remaining;

        if (!emit(PrefillChunk{position, count})) {
            return false;
        }
        position += count;
        remaining -= count;
    }
    return true;
}

}  // namespace kestrel
