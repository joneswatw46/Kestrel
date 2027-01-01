// Shared by the EXL3 prompt dispatcher, CUDA tile consumer and CPU layout tests.
#pragma once

#include <cstddef>
#include <cstdint>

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

// A single CTA owns every row of this expert for one 128-column output
// band. Never split a long run across CTAs that would decode the same band.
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

#undef EXL3_TILE_HD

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
};

bool ready();
void project(const Product& p, int experts, bool up, bool short_runs, bool long_runs, void* stream);

}  // namespace basalt::kernels::exl3_tile
