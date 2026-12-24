#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace bench {
// Each reset sequence and each rewind branch reuses the same KV storage.
class KvCapacity {
    int limit_;
    int rows_ = 1; // Non-attention diagnostics retain the single-row allocation.

public:
    explicit KvCapacity(int limit) : limit_(limit) {
        if (limit < 1) throw std::invalid_argument("invalid attention capacity");
    }

    void include(std::size_t prompt, std::size_t predictions) {
        // Prefill-only runs have no predictions. Generation returns its final
        // prediction without feeding it back into the model.
        const auto feedback = predictions ? predictions - 1 : 0;
        const auto limit = static_cast<std::size_t>(limit_);
        if (!prompt || prompt > limit || feedback > limit - prompt)
            throw std::invalid_argument("generation exceeds attention capacity");
        rows_ = std::max(rows_, static_cast<int>(prompt + feedback));
    }

    int rows() const { return rows_; }
};
} // namespace bench
