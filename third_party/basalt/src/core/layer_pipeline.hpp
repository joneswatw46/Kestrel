#pragma once

#include "basalt/core/startup_timing.hpp"

#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

// Called by the reader landing the last piece of each layer. Prepare/pin
// disjoint spans concurrently. A worker drains only the contiguous ready
// prefix, so no reader waits for a missing piece and slot stamps stay in
// layer order. No work outlives the loader's worker join, even on I/O error.
class LayerPipeline {
public:
    explicit LayerPipeline(int layers, bool seed = true) : ready_(layers), seed_(seed) {}

    template<class Prepare, class Seed>
    void complete(int layer, Prepare prepare, Seed seed) noexcept {
        bool ok = false;
        try {
            ok = prepare();
        } catch (...) {
            // LoadItem completions cannot throw through the reader.
        }
        std::lock_guard guard(mutex_);
        if (failure_) return;
        if (!ok) {
            failure_ = "expert layer preparation failed";
            return;
        }
        ready_[layer] = true;
        // Hold the mutex through error publication. Even an exception after
        // a partial submission must never let another reader retry that seed.
        try {
            while (next_ < ready_.size() && ready_[next_]) {
                if (seed_) {
                    const kestrel::startup::Stage timer{"vram_seed"};
                    if (!seed((int) next_)) {
                        failure_ = "failed to seed the VRAM expert tier";
                        return;
                    }
                    timer.finish();
                }
                ++next_;
            }
        } catch (...) {
            failure_ = "exception seeding the VRAM expert tier";
        }
    }

    // LoadPlan::after_reads, after the worker join.
    bool finish(std::string& err) const {
        if (failure_) err = failure_;
        else if (next_ != ready_.size()) err = "incomplete expert layer reads";
        else return true;
        return false;
    }

private:
    std::mutex mutex_;
    std::vector<bool> ready_;
    bool seed_;
    size_t next_ = 0;
    const char* failure_ = nullptr;
};

}  // namespace basalt::core
