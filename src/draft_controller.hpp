#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace kestrel {

// Per stream. Backends (including a possible NPU) only receive counters,
// never token IDs, cache handles, weights or authority to accept a proposal.
struct RoundCost {
    std::size_t proposed, accepted, committed;
    std::chrono::nanoseconds elapsed;
};

struct DepthController {
    virtual ~DepthController() = default;
    virtual void observe(RoundCost cost) noexcept = 0;
    virtual std::size_t suggest(std::size_t limit) const noexcept = 0;
};

inline std::size_t safe_depth(const DepthController& policy, std::size_t limit) noexcept {
    if (!limit) return 0;
    const auto depth = policy.suggest(limit);
    return depth <= limit ? depth : 0;
}

class CpuController final : public DepthController {
    double ordinary_ns_ = 0;
    double draft_ns_ = 0;
    double hit_ = 0;
    std::size_t depth_ = 0;
    unsigned cooldown_ = 0;

public:
    void observe(RoundCost cost) noexcept override {
        const auto [proposed, accepted, committed, elapsed] = cost;
        if (elapsed.count() <= 0 || !committed || accepted > proposed ||
            committed < accepted || committed - accepted > 1) return;
        const double ns = double(elapsed.count()) / double(committed);
        if (!proposed) {
            ordinary_ns_ = ordinary_ns_ ? (ordinary_ns_ * 3 + ns) / 4 : ns;
            if (cooldown_) --cooldown_;
            return;
        }
        const double rate = double(accepted) / double(proposed);
        hit_ = draft_ns_ ? (hit_ + rate) / 2 : rate;
        draft_ns_ = draft_ns_ ? (draft_ns_ + ns) / 2 : ns;
        depth_ = proposed;
        if (!accepted || hit_ < 0.5 || draft_ns_ >= ordinary_ns_) {
            // Back off, refresh the ordinary cost and probe again at one.
            cooldown_ = 4;
            depth_ = 0;
            draft_ns_ = 0;
        } else if (accepted < proposed || hit_ < 0.8) {
            depth_ = std::max<std::size_t>(1, proposed - 1);
        } else if (draft_ns_ < ordinary_ns_ * 0.95 && depth_ < SIZE_MAX) {
            ++depth_;
        }
    }

    std::size_t suggest(std::size_t limit) const noexcept override {
        if (!ordinary_ns_ || cooldown_) return 0;
        return std::min(limit, depth_ ? depth_ : 1);
    }
};
} // namespace kestrel
