#pragma once
#include <chrono>
#include <cstddef>
#include <ostream>
#include <stdexcept>

namespace sm120_native {
// Each sample starts with fresh KV and no pre-existing prompt prefix.
// The first sample is fresh-process; it is not proof of a cold OS page cache.
struct Sample {
    using Clock = std::chrono::steady_clock;
    using Time = Clock::time_point;
    using Ms = std::chrono::duration<double, std::milli>;
    Time start{}, first{}, last{};
    int count = 0;

    void token(Time now) {
        if (now < start || (count && now < last))
            throw std::logic_error("invalid Native clock");
        if (!count) first = now;
        last = now;
        ++count;
    }

    void write(std::ostream& out, int sample, int prompt, int chunks, int rows,
               size_t bytes, size_t copies) const {
        const auto ttft = Ms(first-start).count(), generation = Ms(last-first).count();
        if (prompt < 1 || rows < 1 || chunks != (prompt+rows-1)/rows ||
            count < 1 || ttft <= 0 || (count > 1 && generation <= 0) ||
            copies != size_t(count) || bytes != copies*8)
            throw std::logic_error("incomplete Native sample");
        out << "native_sample index=" << sample
            << " state=" << (sample ? "resident_reset" : "fresh_process")
            << " prompt=" << prompt << " generated=" << count
            << " chunks=" << chunks << " max_rows=" << rows
            << " ttft_ms=" << ttft << " prefill_inclusive_tps=" << 1000*prompt/ttft
            << " decode_intervals=" << count-1 << " decode_ms=" << generation;
        if (count > 2) out << " decode_tps=" << 1000*(count-1)/generation;
        out << " explicit_d2h_bytes=" << bytes << " explicit_d2h_calls=" << copies << '\n';
    }
};
} // namespace sm120_native
