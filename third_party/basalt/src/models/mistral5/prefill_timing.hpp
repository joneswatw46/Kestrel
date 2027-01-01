// A mark closes the interval since the previous mark on the prompt stream.
// Expert detail partitions route+experts. Only the pass end waits for the clock.
#pragma once

#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {

enum class PrefillStage {
    Other, Attention, Finish,
    Experts, Route, Staging, Sort, Bounds, Plan, Dequant, Gather, Up, Activation, Down, Scatter, Small, Fused, Combine,
    TileUp, TileDown, SmallActivation, FusedUp, Fused2Output, Count
};

struct PrefillTimes {
    double ms[(size_t) PrefillStage::Count]{};
    double total = 0;
    double operator[](PrefillStage s) const { return ms[(size_t) s]; }
    // Sum only disjoint intervals in experts(). The activation view
    // overlaps the raw tile-up, small-run and whole-chunk fused times.
    double activation(double tile_epilogue_ms, double fused_epilogue_ms) const {
        return (*this)[PrefillStage::Activation] + (*this)[PrefillStage::SmallActivation] +
               (*this)[PrefillStage::Fused2Output] + tile_epilogue_ms + fused_epilogue_ms;
    }
    double fused() const {
        return (*this)[PrefillStage::Fused] + (*this)[PrefillStage::FusedUp] + (*this)[PrefillStage::Fused2Output];
    }
    double small() const { return (*this)[PrefillStage::Small] + (*this)[PrefillStage::SmallActivation]; }
    double experts() const {
        double sum = 0;
        for (size_t i = (size_t) PrefillStage::Experts; i < (size_t) PrefillStage::Count; ++i) sum += ms[i];
        return sum;
    }
};

// One owner per prefill_step, including multi-chunk passes with one body call per
// (block, chunk). Unpublish and release even on a stop or an exception.
template <class Events>
class PrefillStageClock {
    using Event = typename Events::Event;
    struct Stamp {
        PrefillStage stage;
        Event event;
    };
    PrefillStageClock*& active_;
    Events events_;
    std::vector<Stamp> stamps_;
    std::function<void(PrefillStage)> observe_;

public:
    // Count batch dispatches on this pass, including observer-only clocks.
    int strided_gemms = 0;
    int grouped_attempts = 0;
    int grouped_gemms = 0;
    int tile_experts = 0;
    int tile_rows = 0;
    int pipeline_layers = 0;
    int gemm_rows = 0, padding_rows = 0, small_rows = 0;
    int fused_rows = 0, fused2_rows = 0;
    bool measuring() const { return !stamps_.empty(); }
    PrefillStageClock(PrefillStageClock*& active, Events events) : active_(active), events_(events) {
        if (!events_.enabled()) return;
        mark(PrefillStage::Other);  // baseline
        active_ = this;
    }
    // A stream observer can inspect stage boundaries without collecting elapsed times.
    PrefillStageClock(PrefillStageClock*& active, Events events, std::function<void(PrefillStage)> observe)
        : active_(active), events_(events), observe_(std::move(observe)) {
        active_ = this;
    }
    PrefillStageClock(const PrefillStageClock&) = delete;
    PrefillStageClock& operator=(const PrefillStageClock&) = delete;
    ~PrefillStageClock() {
        active_ = nullptr;
        for (const auto& stamp : stamps_) events_.destroy(stamp.event);
    }
    void mark(PrefillStage stage) {
        if (observe_) return observe_(stage);
        stamps_.push_back({stage, {}});
        stamps_.back().event = events_.record();
    }
    PrefillTimes finish() {
        PrefillTimes times;
        if (stamps_.empty()) return times;
        mark(PrefillStage::Other);
        events_.wait(stamps_.back().event);
        for (size_t i = 1; i < stamps_.size(); ++i) {
            const auto& s = stamps_[i];
            times.ms[(size_t) s.stage] += events_.elapsed(stamps_[i - 1].event, s.event);
        }
        times.total = events_.elapsed(stamps_.front().event, stamps_.back().event);
        return times;
    }
};

}  // namespace basalt::models::mistral5
