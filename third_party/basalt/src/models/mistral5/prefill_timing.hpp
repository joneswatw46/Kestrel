// A mark closes the interval since the previous mark on the prompt stream.
// Expert detail partitions route+experts. Only the pass end waits for the clock.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {

enum class PrefillStage {
    Other, Attention, Finish,
    Experts, Route, Staging, Sort, Bounds, Plan, Dequant, Gather, Up, Activation, Down, Scatter, Small, Fused, Combine,
    TileUp, TileDown, SmallActivation, FusedUp, Fused2Output, Count
};

// Bucket by the original expert length, before segmentation or GEMM padding.
inline constexpr int kExpertLimits[] = {24, 128, 256, 320, 640, 1024};
inline constexpr int kExpertBins = 7;
inline constexpr const char* kExpertRanges[kExpertBins] = {
    "1-24", "25-128", "129-256", "257-320", "321-640", "641-1024", ">1024"};
inline int expert_bin(int rows) {
    int i = 0;
    while (i + 1 < kExpertBins && rows > kExpertLimits[i]) ++i;
    return i;
}
using ExpertCounts = std::array<int, kExpertBins>;
enum class ExpertPath { Pipeline, Tile, Gemm, Small, Fused, Count };
struct ExpertBin {
    int64_t pairs = 0;
    int64_t path_pairs[(size_t) ExpertPath::Count]{};
    double ms[(size_t) ExpertPath::Count]{};
    double operator[](ExpertPath path) const { return ms[(size_t) path]; }
    bool apportioned = false;
};

struct PrefillTimes {
    ExpertBin bins[kExpertBins]{};
    double ms[(size_t) PrefillStage::Count]{};
    double total = 0;
    double operator[](PrefillStage s) const { return ms[(size_t) s]; }
    // Sum only disjoint intervals in experts(). The activation view
    // overlaps the raw tile-up, small-run and whole-chunk fused times.
    double activation(double tile_epilogue_ms, double fused_epilogue_ms = 0) const {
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
        int group;
    };
    struct Group {
        ExpertPath path;
        ExpertCounts counts;
        int total;
    };
    std::vector<Group> groups_;
    int group_ = -1;
    PrefillStageClock*& active_;
    Events events_;
    std::vector<Stamp> stamps_;
    std::function<void(PrefillStage)> observe_;

public:
    // Count batch dispatches on this pass, including observer-only clocks.
    int strided_gemms = 0;
    int vector_activations = 0;
    int grouped_attempts = 0;
    int grouped_gemms = 0;
    int tile_experts = 0;
    int tile_rows = 0;
    int pipeline_layers = 0;
    int dense_dequants = 0;
    // Group adjacent stage intervals without adding any stream waits.
    // A pair contributes once, even if a group has several waves.
    void begin_group(ExpertPath path, const ExpertCounts& counts) {
        if (!measuring()) return;
        int total = 0;
        for (int n : counts) total += n;
        if (!total) return;
        group_ = (int) groups_.size();
        groups_.push_back({path, counts, total});
    }
    void end_group() { group_ = -1; }
    // Keep measured GEMM batches inside one bin. Untimed batches and
    // observer-only clocks retain the production dispatch.
    int gemm_group(const int32_t* bounds, const int* experts, int count) {
        if (!measuring()) return count;
        ExpertCounts counts{};
        int j = 0, bin = -1;
        for (; j < count; ++j) {
            const int e = experts[j], n = bounds[e + 1] - bounds[e];
            if (j && expert_bin(n) != bin) break;
            bin = expert_bin(n);
            counts[bin] += n;
        }
        begin_group(ExpertPath::Gemm, counts);
        return j;
    }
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
        stamps_.push_back({stage, {}, group_});
        stamps_.back().event = events_.record();
    }
    PrefillTimes finish() {
        PrefillTimes times;
        if (stamps_.empty()) return times;
        mark(PrefillStage::Other);
        events_.wait(stamps_.back().event);
        for (const auto& g : groups_)
            for (int b = 0; b < kExpertBins; ++b) {
                times.bins[b].pairs += g.counts[b];
                times.bins[b].path_pairs[(size_t) g.path] += g.counts[b];
            }
        for (size_t i = 1; i < stamps_.size(); ++i) {
            const auto& s = stamps_[i];
            const double ms = events_.elapsed(stamps_[i - 1].event, s.event);
            times.ms[(size_t) s.stage] += ms;
            if (s.group < 0) continue;
            const auto& g = groups_[s.group];
            for (int b = 0; b < kExpertBins; ++b) {
                if (!g.counts[b]) continue;
                // Short-chunk and explicit whole-chunk fused launches can
                // span bins. Label their pair-weighted shares in the log.
                times.bins[b].apportioned |= g.counts[b] != g.total;
                times.bins[b].ms[(size_t) g.path] += ms * g.counts[b] / g.total;
            }
        }
        times.total = events_.elapsed(stamps_.front().event, stamps_.back().event);
        return times;
    }
};

}  // namespace basalt::models::mistral5
