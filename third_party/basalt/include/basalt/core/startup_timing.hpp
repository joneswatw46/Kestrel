#pragma once

#include <chrono>
#include <cstdio>

// Kestrel service and engine share the system monotonic clock on Linux.
// Intervals are inclusive. Child stages may overlap, so do not add them.
namespace kestrel::startup {

inline long long now_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

// Only fixed stage and detail literals belong here, never model metadata.
inline void emit(const char* stage, long long start, long long end, const char* detail = "") {
    std::fprintf(stderr, "kestrel-startup {\"stage\":\"%s\",\"start_us\":%lld,"
                         "\"duration_us\":%lld,\"detail\":\"%s\"}\n",
                 stage, start, end - start, detail);
}

// Workers record private windows. Combine after joining so overlapping
// reads contribute wall time once, with no synchronization on the hot path.
struct Window {
    long long first = 0, last = 0;

    void include(long long start, long long end) {
        if (!first || start < first) first = start;
        if (end > last) last = end;
    }
    void merge(const Window& other) {
        if (other.first) include(other.first, other.last);
    }
    void report(const char* stage) const {
        if (first) emit(stage, first, last);
    }
};

struct Stage {
    const char* name;
    long long start = now_us();

    void finish(const char* detail = "") const { emit(name, start, now_us(), detail); }
};

}  // namespace kestrel::startup
