#pragma once
#include <cstddef>
#include <stdexcept>
#include <utility>
#include "kv_page.hpp"

namespace kestrel {

struct PrefillChunk {
    std::size_t position;
    std::size_t count;
};

inline std::size_t reserved_positions(std::size_t limit, std::size_t committed,
                                      std::size_t prompt, std::size_t output) {
    if (!limit || committed > limit)
        throw std::out_of_range("committed exceeds kMaxTokens");
    if (prompt > limit - committed)
        throw std::out_of_range("committed + prompt exceeds kMaxTokens");
    if (output > limit - committed - prompt)
        throw std::out_of_range("committed + prompt + output exceeds kMaxTokens");
    return committed + prompt + output;
}

template<class Emit>
bool visit_prefill_window(std::size_t limit, std::size_t committed, std::size_t prompt,
                          std::size_t output, std::size_t chunk_limit, Emit&& emit) {
    if (chunk_limit == 0) {
        throw std::invalid_argument("chunk_limit cannot be zero");
    }
    reserved_positions(limit, committed, prompt, output);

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

template<class Emit>
bool visit_prefill(std::size_t committed, std::size_t prompt, std::size_t output,
                   std::size_t chunk_limit, Emit&& emit) {
    return visit_prefill_window(kMaxTokens, committed, prompt, output, chunk_limit,
                                std::forward<Emit>(emit));
}

}  // namespace kestrel
