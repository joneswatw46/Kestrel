// Drive the production reader with deterministic short reads and errors on either half.
#include "core/aligned_read.hpp"
#include "core/load_timing.hpp"

#include <cstring>
#include <stdexcept>

namespace {
using namespace basalt::core;
constexpr uint64_t chunk = Loader::kChunk, half = chunk / 2, page = kReadAlignment;
constexpr uint64_t base = (5ull << 30) + page;
constexpr int direct_fd = 7, fallback_fd = 8;
alignas(page) uint8_t image[chunk];
alignas(page) uint8_t output[chunk + 2 * page];
uint8_t* const dst = output + page;
enum class Fault { None, Interrupt, Partial, Unaligned, Fail };
struct Probe {
    Fault fault = Fault::None;
    int calls = 0;
    std::thread::id thread{};
};
Probe head, tail;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

void copy(void* out, uint64_t count, uint64_t pos) {
    check(pos >= base && pos - base < chunk && count <= chunk - (pos - base), "source range");
    check(out == dst + (pos - base), "placement offset");
    std::memcpy(out, image + (pos - base), count);
}
}  // namespace

namespace basalt::platform {
int64_t pread(int fd, void* out, size_t count, uint64_t pos) {
    check(fd == direct_fd && pos % page == 0 && count % page == 0, "direct alignment");
    auto& probe = pos >= base + half ? tail : head;
    probe.thread = std::this_thread::get_id();
    ++probe.calls;
    if (probe.fault == Fault::Interrupt && probe.calls == 1) {
        errno = EINTR;
        return -1;
    }
    if (probe.fault == Fault::Fail || (probe.fault == Fault::Partial && probe.calls > 1)) return 0;
    if (probe.fault == Fault::Partial) count = page;
    if (probe.fault == Fault::Unaligned) count = page - 1;
    copy(out, count, pos);
    return (int64_t) count;
}

bool pread_all(int fd, void* out, uint64_t count, uint64_t pos) {
    check(fd == fallback_fd, "fallback descriptor");
    copy(out, count, pos);
    return true;
}
}  // namespace basalt::platform

int main() {
    constexpr uint64_t gib = 1ull << 30;
    check(!AlignedReader::enable_parallel(false, gib, 8, 0), "outside startup");
    check(!AlignedReader::enable_parallel(true, gib - 1, 8, 0), "small plan");
    check(!AlignedReader::enable_parallel(true, gib, 1, 0), "single worker");
    check(!AlignedReader::enable_parallel(true, gib, 12, 4), "reader cap");
#if defined(__linux__)
    check(AlignedReader::enable_parallel(true, gib, 8, 7), "default pool");
#endif
    for (size_t i = 0; i < chunk; ++i) image[i] = uint8_t((i >> 21) ^ (i >> 12) ^ i);
    std::memset(output, 0xab, sizeof output);
    std::atomic<uint64_t> buffered{0};
    ReadTimes times;
    AlignedReader serial(false, buffered), reader(true, buffered);
    auto run = [&](AlignedReader& worker, int fd, int fallback, uint64_t bytes, bool success, uint64_t expected) {
        std::memset(dst, 0, chunk);
        buffered = 0;
        check(worker.read(fd, fallback, dst, base, bytes, times.parallel_read) == success, "read status");
        check(buffered == expected, "buffered accounting");
        if (success) check(!std::memcmp(dst, image, bytes), "placed bytes");
        check(output[page - 1] == 0xab && dst[chunk] == 0xab, "guard bytes");
    };
    run(serial, direct_fd, -1, chunk, true, 0);
    run(reader, -1, fallback_fd, chunk, true, chunk);
    run(reader, direct_fd, -1, page, true, 0);
    check(!times.parallel_read.first && !tail.calls && head.calls == 2, "unsplit");
    head = {Fault::Interrupt};
    tail = {Fault::Partial};
    run(reader, direct_fd, fallback_fd, chunk, true, half - page);
    check(head.calls == 2 && tail.calls == 2 && head.thread != tail.thread, "separate reads and retries");
    const auto helper = tail.thread;
    head = {Fault::Partial};
    tail = {Fault::Unaligned};
    run(reader, direct_fd, fallback_fd, chunk, true, chunk - page);
    check(tail.thread == helper, "helper reuse");
    head = {Fault::Fail};
    tail = {};
    run(reader, direct_fd, -1, chunk, false, 0);
    check(tail.calls == 1 && !std::memcmp(dst + half, image + half, half), "drain on head error");
    head = {};
    tail = {Fault::Fail};
    run(reader, direct_fd, -1, chunk, false, 0);
    tail = {};
    run(reader, direct_fd, -1, chunk, true, 0);
    ReadTimes all;
    all.merge(times);
    check(all.parallel_read.first && all.parallel_read.last >= all.parallel_read.first, "split timing");
    all.report();
}
