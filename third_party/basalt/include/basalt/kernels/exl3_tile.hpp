// Shared by the EXL3 prompt dispatcher, CUDA tile consumer and CPU layout tests.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::kernels::exl3_tile {

constexpr int kShort = 128;
constexpr int kMax = 320;
constexpr int kWidth = 128;
constexpr int kHalf = 64;
constexpr int kThreads = 512;

#ifdef __CUDACC__
#define EXL3_TILE_HD __host__ __device__
#else
#define EXL3_TILE_HD
#endif

// Legacy tile mode covers only whole experts. Pipeline capacity applies
// to a segment, independent of the original expert length.
EXL3_TILE_HD constexpr int capacity(int rows) {
    return rows <= 24 || rows > kMax ? 0 : rows <= kShort ? kShort : kMax;
}

// Eight aligned 16-byte sectors per activation row. XOR the sector index
// with the row so an ldmatrix group can fetch eight rows without aliasing banks.
EXL3_TILE_HD constexpr int activation(int row, int col) {
    return row * kHalf + (col ^ ((row & 7) * 8));
}

// Mirror the existing dequantizer's padded, rotated FP16 staging rows.
EXL3_TILE_HD constexpr int weight(int row, int col) {
    const int group = row / 16;
    return (group * 16 + ((row + 2 * group) & 15)) * 72 + col;
}

// Four warps across N and four down M. Each further strip adds 64 rows.
EXL3_TILE_HD constexpr int row_base(int warp, int strip) { return 16 * (warp / 4) + 64 * strip; }
EXL3_TILE_HD constexpr int col_base(int warp) { return 32 * (warp % 4); }

// Both operands are stored with contiguous K. ldmatrix.x4 for A produces
// [M0 K0, M8 K0, M0 K8, M8 K8]. For B successive pairs must span K.
EXL3_TILE_HD constexpr int a_address(int row, int k, int lane) {
    return activation(row + (lane & 15), k + (lane / 16) * 8);
}
EXL3_TILE_HD constexpr int b_address(int col, int k, int lane) {
    return weight(col + (lane & 7) + (lane / 16) * 8, k + (lane & 8));
}

// Whole-chunk fused stores [output][K] with padding and no rotation.
// Each adjacent register pair for mma.m16n8k16 must span both K halves.
EXL3_TILE_HD constexpr int fused_b_address(int col, int k, int lane, int stride) {
    return (col + (lane & 7) + (lane / 16) * 8) * stride + k + (lane & 8);
}

// Rotate by one row per group. The eight output groups of the
// transpose store then land four banks apart instead of eight.
EXL3_TILE_HD constexpr int pipeline_weight(int row, int col) {
    return (row / 16 * 16 + ((row + row / 16) & 15)) * 72 + col;
}
EXL3_TILE_HD constexpr int pipeline_b_address(int col, int k, int lane) {
    return pipeline_weight(col + (lane & 7) + (lane / 16) * 8, k + (lane & 8));
}

#undef EXL3_TILE_HD

// Only active up CTAs contribute. Durations are summed CTA work, not
// elapsed stream time. Each routed row is counted once per output band.
struct UpTiming {
    unsigned long long active_ns, epilogue_ns, row_bands;

    bool covers(int rows, int width = 4096) const {
        return rows >= 0 && width > 0 && width % kWidth == 0 &&
               row_bands == (unsigned long long) rows * (width / kWidth) &&
               epilogue_ns <= active_ns && (rows == 0 ? active_ns == 0 : epilogue_ns != 0);
    }
    double epilogue_ms(double up_ms) const {
        return active_ns ? up_ms * (double) epilogue_ns / (double) active_ns : 0;
    }
};

// SM120 Nano K2=6 only. The same bounds and row predicate drive both
// projections, so hidden rows of experts left to cuBLAS are never read.
struct Product {
    const void* const* blobs;
    const int32_t* bounds;
    const int32_t* tok;
    const int32_t* dst;
    const uint16_t* latent;
    uint16_t* hidden;
    float* output;
    size_t down_offset;
    size_t vector_offset;
    float cap;
    UpTiming* timing = nullptr;
    // Only used to isolate legacy tile launches for the timing histogram.
    int min_rows = 1, max_rows = kMax;
};

// Compact bucket arguments fit in kernel parameter space. The host owns the
// sorted bounds already, so no new device allocation or index upload is needed.
constexpr int kBucketRows = 64;
constexpr int kBuckets = kMax / kBucketRows;
// Sorted pair offsets can exceed 65535. Keep them absolute and 32-bit.
// Page the list so even a pathological route fits the kernel argument limit.
struct Segment {
    int32_t start;
    uint16_t expert, count;
};
constexpr int kPage = 480;
struct Bucket {
    Segment segments[kPage]{};
    int size = 0;
};
static_assert(sizeof(Product) + sizeof(Bucket) <= 4096);
struct Schedule {
    std::vector<Bucket> buckets[kBuckets];

    void add(int expert, int start, int rows) {
        // Minimum number of decodes. Spread whole 64-row strips over the
        // CTAs so 321 rows become 192 + 129 instead of a one-row tail.
        // Only the final segment can need padding.
        for (int parts = (rows + kMax - 1) / kMax; parts; --parts) {
            const int strips = (rows + kBucketRows - 1) / kBucketRows;
            const int capacity = (strips + parts - 1) / parts;
            const int count = parts == 1 ? rows : capacity * kBucketRows;
            auto& pages = buckets[capacity - 1];
            if (pages.empty() || pages.back().size == kPage) pages.emplace_back();
            auto& page = pages.back();
            page.segments[page.size++] = {start, static_cast<uint16_t>(expert), static_cast<uint16_t>(count)};
            start += count;
            rows -= count;
        }
    }
};

// Visit pages synchronously. Keep full pages in place and pack only tails,
// largest capacity first. A single bit means use the original specialization.
template<class Emit>
bool down_pages(const Schedule& schedule, Emit emit) {
    int tails = 0;
    for (const auto& pages : schedule.buckets)
        tails += !pages.empty() && pages.back().size < kPage;
    if (tails < 2) return false;  // unchanged dispatch, including single-capacity schedules
    Bucket packed;
    unsigned mask = 0;
    for (int i = kBuckets - 1; i >= 0; --i) {
        const unsigned bit = 1u << i;
        for (const auto& page : schedule.buckets[i]) {
            if (page.size == kPage) {
                emit(page, bit);
                continue;
            }
            for (int j = 0; j < page.size; ++j) {
                packed.segments[packed.size++] = page.segments[j];
                mask |= bit;
                if (packed.size == kPage) {
                    emit(packed, mask);
                    packed.size = 0;
                    mask = 0;
                }
            }
        }
    }
    if (mask) emit(packed, mask);
    return true;
}

// Separate physical launch evidence. The page is valid only in this callback.
using WaveObserver = void (*)(const void*, const Bucket&, int, int, int);
inline thread_local WaveObserver observe_wave = nullptr;

struct Resources {
    int registers, local_bytes, shared_bytes, active_blocks, max_warps;
};

bool pipeline_ready();
void pipeline_project(const Product& p, const Schedule& schedule, bool up, void* stream);
bool swizzled_ready();
void swizzled_project(const Product& p, const Schedule& schedule, bool up, void* stream);
// Run-time occupancy limit for the exact instantiation, not achieved occupancy.
Resources resources(bool pipeline, bool up, int rows);

bool ready();
void project(const Product& p, int experts, bool up, bool short_runs, bool long_runs, void* stream);

}  // namespace basalt::kernels::exl3_tile
