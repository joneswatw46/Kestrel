#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/startup_timing.hpp"

namespace basalt::core {

// Keep one per worker. A device read can also populate its RAM mirror.
struct ReadTimes {
    kestrel::startup::Window dense, expert_ram, expert_vram;

    void include(const LoadItem& it, bool mirrored, long long begin, long long end) {
        if (!it.expert) {
            dense.include(begin, end);
            return;
        }
        if (it.dev) expert_vram.include(begin, end);
        if (it.host || mirrored) expert_ram.include(begin, end);
    }

    void merge(const ReadTimes& other) {
        dense.merge(other.dense);
        expert_ram.merge(other.expert_ram);
        expert_vram.merge(other.expert_vram);
    }

    void report() const {
        dense.report("dense_read");
        expert_ram.report("expert_ram_read");
        expert_vram.report("expert_vram_read");
    }
};

}  // namespace basalt::core
