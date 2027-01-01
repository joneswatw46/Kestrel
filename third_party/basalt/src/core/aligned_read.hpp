#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/startup_timing.hpp"
#include "basalt/platform/file.hpp"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <semaphore>
#include <system_error>
#include <thread>

namespace basalt::core {

inline constexpr uint64_t kReadAlignment = 4096;

// A worker owns both halves of a placement. Split only full, aligned host
// reads, keeping the same total bytes in flight and the same staging budget.
class AlignedReader {
public:
    static bool enable_parallel(bool startup, uint64_t host_bytes, int workers, int index) {
#if defined(__linux__)
        // Bound the usual eight workers to sixteen simultaneous preads.
        return startup && host_bytes >= (1ull << 30) && workers >= 8 && index < 16 - workers;
#else
        (void) startup;
        (void) host_bytes;
        (void) workers;
        (void) index;
        return false;
#endif
    }

    AlignedReader(bool parallel, std::atomic<uint64_t>& buffered) : parallel_(parallel), buffered_(buffered) {}

    ~AlignedReader() {
        if (helper_.joinable()) {
            tail_.dst = nullptr;
            start_.release();
            helper_.join();
        }
    }

    bool read(int direct, int fallback, uint8_t* dst, uint64_t pos, uint64_t bytes,
              kestrel::startup::Window& parallel_time) {
        if (!parallel_ || direct < 0 || bytes != Loader::kChunk || !start_helper())
            return place({direct, fallback, dst, pos, bytes});

        constexpr uint64_t half = Loader::kChunk / 2;
        static_assert(Loader::kChunk % (2 * kReadAlignment) == 0);
        const auto begin = kestrel::startup::now_us();
        tail_ = {direct, fallback, dst + half, pos + half, half};
        start_.release();
        const bool ok = place({direct, fallback, dst, pos, half});
        // Even a failed first half must wait before the caller releases RAM
        // or fires a layer's completion (which may register the whole span).
        done_.acquire();
        parallel_time.include(begin, kestrel::startup::now_us());
        return ok && tail_ok_;
    }

private:
    struct Range {
        int direct, fallback;
        uint8_t* dst;
        uint64_t pos, bytes;
    };

    bool place(const Range& r) {
        uint64_t done = 0;
        if (r.direct >= 0) {
            while (done < r.bytes) {
                const int64_t n = platform::pread(r.direct, r.dst + done, (size_t) (r.bytes - done), r.pos + done);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0 || ((uint64_t) n % kReadAlignment != 0 && done + (uint64_t) n < r.bytes)) break;
                done += (uint64_t) n;
            }
        }
        if (done >= r.bytes) return true;
        if (r.fallback < 0 || !platform::pread_all(r.fallback, r.dst + done, r.bytes - done, r.pos + done)) return false;
        buffered_.fetch_add(r.bytes - done);
        return true;
    }

    bool start_helper() {
        if (helper_.joinable()) return true;
        try {
            helper_ = std::thread([this] {
                for (;;) {
                    start_.acquire();
                    if (!tail_.dst) return;
                    tail_ok_ = place(tail_);
                    done_.release();
                }
            });
        } catch (const std::system_error&) {
            parallel_ = false;  // thread quota exhausted, keep the original single read
            return false;
        }
        return true;
    }

    bool parallel_;
    std::atomic<uint64_t>& buffered_;
    std::thread helper_;
    std::binary_semaphore start_{0}, done_{0};
    Range tail_{};
    bool tail_ok_ = false;
};

}  // namespace basalt::core
