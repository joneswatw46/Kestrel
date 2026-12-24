#pragma once

#include "dsa_select.hpp"
#include <cfloat>

#if defined(__CUDACC__) || defined(__CUDA__)
#include "device.hpp"
#endif

namespace device::dsa_detail {

inline constexpr unsigned width = kestrel::kDsaTopK;
static_assert(width && !(width & (width - 1)));

// Pad only the final partial tile to the next bitonic network size.
#if defined(__CUDACC__) || defined(__CUDA__)
__device__
#endif
inline unsigned padded(unsigned count) {
    unsigned n = 1;
    while (n < count) n *= 2;
    return n;
}

// One block owns both the retained top K and a tile of K new candidates.
// The host test runs the same network with a serial block.
template<class Block>
#if defined(__CUDACC__) || defined(__CUDA__)
__device__
#endif
inline void rank(Block block, std::uint64_t* keys, const float* scores,
                 unsigned visible, std::uint32_t* out, int* accepted) {
    // Each pass partitions the tile into disjoint pairs at this stride.
    auto exchange = [&](std::uint64_t* tile, unsigned n, unsigned span, unsigned stride, bool reverse) {
        for (unsigned p = block.lane; p < n / 2; p += block.size) {
            const unsigned left = 2 * p - (p & (stride - 1));
            const unsigned right = left + stride;
            const auto a = tile[left], b = tile[right];
            const bool descending = ((left & span) != 0) != reverse;
            if (descending ? a < b : a > b) {
                tile[left] = b;
                tile[right] = a;
            }
        }
        block.wait();
    };

    for (unsigned base = 0; base < visible; base += width) {
        auto* tile = base ? keys + width : keys;
        const unsigned n = visible - base >= width ? width : padded(visible - base);
        bool invalid = false;
        for (unsigned i = block.lane; i < n; i += block.size) {
            const unsigned pos = base + i;
            if (pos >= visible) {
                tile[i] = ~std::uint64_t{0};
                continue;
            }
            // Smaller keys win. Fold IEEE magnitudes around zero so both
            // signs of zero tie, then use absolute position as the low word.
            const auto bits = block.bits(scores[pos]);
            const auto mag = bits & 0x7fffffffu;
            invalid |= mag >= 0x7f800000u;
            const auto order = (bits >> 31) ? 0x80000000u + mag : 0x80000000u - mag;
            tile[i] = (std::uint64_t{order} << 32) | pos;
        }
        if (block.any(invalid)) {
            if (!block.lane) *accepted = 0;
            return;
        }
        // Keep the first tile ascending. Each subsequent descending tile
        // forms a bitonic sequence with the ascending winners so far.
        for (unsigned span = 2; span <= n; span *= 2)
            for (unsigned stride = span / 2; stride; stride /= 2)
                exchange(tile, n, span, stride, base != 0);
        if (base) {
            // A short descending tile has K-n implicit leading sentinels.
            // Only the last n retained keys can lose the initial split.
            auto* tail = keys + (width - n);
            for (unsigned i = block.lane; i < n; i += block.size)
                if (tile[i] < tail[i]) tail[i] = tile[i];
            block.wait();
            for (unsigned stride = width / 2; stride; stride /= 2)
                exchange(keys, width, width, stride, false);
        }
    }
    for (unsigned i = block.lane; i < width && i < visible; i += block.size)
        out[i] = static_cast<std::uint32_t>(keys[i]);
    block.wait();
    if (!block.lane) *accepted = 1;
}

// The FP64 score and its absolute position cannot share one 64-bit key.
// Keep K winners and half a tile of new scores in 36 KiB of block storage.
inline constexpr unsigned chunk = width / 2;
template<class Block>
#if defined(__CUDACC__) || defined(__CUDA__)
__device__
#endif
inline void rank_exact(Block block, double* values, std::uint32_t* ids,
                       const double* tile, unsigned base, unsigned count,
                       double* winners, std::uint32_t* out, int* accepted,
                       bool check_float_range = false) {
    // Tiles are issued in order on one stream. A rejected tile poisons
    // this query, including its last tile. Base zero starts a fresh query.
    if (base && *accepted != 1) return;
    const unsigned n = count == chunk ? chunk : padded(count);
    const unsigned start = base ? width : 0;
    // A later position loses an exact tie. Never read the cutoff while
    // the retained list is still shorter than K.
    const double cutoff = base >= width ? winners[width - 1] : -DBL_MAX;
    bool advances = false;
    bool invalid = false;
    for (unsigned i = block.lane; i < n; i += block.size) {
        if (i < count) {
            const double value = tile[i];
            advances |= value > cutoff;
            invalid |= !(value >= -DBL_MAX && value <= DBL_MAX);
            // Without the parallel FP32 audit, reject narrowing overflow
            // during the same tile load. Keep the original FP64 sort key.
            if (check_float_range) {
#if defined(__CUDA_ARCH__)
                invalid |= !isfinite(__double2float_rn(value));
#else
                // Round-to-nearest overflow midpoint, including ties.
                invalid |= !(value > -0x1.ffffffp127 && value < 0x1.ffffffp127);
#endif
            }
            values[start + i] = value;
            ids[start + i] = base + i;
        } else {
            values[start + i] = -DBL_MAX;
            ids[start + i] = ~std::uint32_t{0};
        }
    }
    // The entire candidate tile is now in shared storage.
    if (block.any(invalid)) {
        if (!block.lane) *accepted = 0;
        return;
    }
    // The vote is uniform and follows all range checks, even for losing
    // scores. A skipped tile leaves the previous success and winners intact.
    if (base >= width && !block.any(advances)) return;
    // Stage retained entries only for tiles that need a merge. Sorting
    // the disjoint candidate region synchronizes these writes before the
    // split, except for a singleton, which has no sorting stages.
    if (base) {
        for (unsigned i = block.lane; i < width; i += block.size) {
            values[i] = i < base ? winners[i] : -DBL_MAX;
            ids[i] = i < base ? out[i] : ~std::uint32_t{0};
        }
        if (n == 1) block.wait();
    }
    auto compare = [&](unsigned a, unsigned b, bool reverse) {
        const double x = values[a], y = values[b];
        const auto i = ids[a], j = ids[b];
        const bool better = x == y ? i < j : x > y;
        if (better == reverse) {
            values[a] = y; values[b] = x;
            ids[a] = j; ids[b] = i;
        }
    };
    // Sort the first tile directly into the winners. Subsequent tiles
    // start worst first for a bitonic merge against the previous winners.
    for (unsigned span = 2; span <= n; span *= 2) {
        for (unsigned stride = span / 2; stride; stride /= 2) {
            for (unsigned p = block.lane; p < n / 2; p += block.size) {
                const unsigned left = 2 * p - (p & (stride - 1));
                compare(start + left, start + left + stride, ((left & span) != 0) != (base != 0));
            }
            block.wait();
        }
    }
    if (base) {
        // The K-n implicit leading sentinels cannot displace a winner.
        for (unsigned i = block.lane; i < n; i += block.size)
            compare(width - n + i, width + i, false);
        block.wait();
        for (unsigned stride = width / 2; stride; stride /= 2) {
            for (unsigned p = block.lane; p < width / 2; p += block.size) {
                const unsigned left = 2 * p - (p & (stride - 1));
                compare(left, left + stride, false);
            }
            block.wait();
        }
    }
    for (unsigned i = block.lane; i < width && i < base + count; i += block.size) {
        winners[i] = values[i];
        out[i] = ids[i];
    }
    // Only the next kernel on this stream (or a completed readback)
    // consumes these writes. Later valid tiles inherit the first success.
    if (!base && !block.lane) *accepted = 1;
}
} // namespace device::dsa_detail

#if defined(__CUDACC__) || defined(__CUDA__)
namespace device {
namespace dsa_detail {
struct CudaBlock {
    unsigned lane, size;
    __device__ void wait() const { __syncthreads(); }
    __device__ bool any(bool value) const { return __syncthreads_or(value); }
    __device__ unsigned bits(float score) const { return __float_as_uint(score); }
};

static __global__ void select(const float* scores, unsigned visible,
                              std::uint32_t* out, int* accepted) {
    __shared__ std::uint64_t keys[2 * width];
    rank(CudaBlock{threadIdx.x, blockDim.x}, keys, scores, visible, out, accepted);
}

static __global__ void select_exact(const double* tile, unsigned base, unsigned count,
                                    double* winners, std::uint32_t* out, int* accepted,
                                    bool check_float_range) {
    __shared__ double values[width + chunk];
    __shared__ std::uint32_t ids[width + chunk];
    rank_exact(CudaBlock{threadIdx.x, blockDim.x}, values, ids, tile, base, count,
               winners, out, accepted, check_float_range);
}
} // namespace dsa_detail

// Process consecutive full tiles and a possibly shorter tail. The caller
// must wait for a successful final verdict before using the retained IDs.
inline void select_dsa_exact(std::span<const double> tile, std::size_t base,
                             std::span<double> winners, std::span<std::uint32_t> out,
                             int* accepted, cudaStream_t stream = nullptr,
                             bool check_float_range = false) {
    if (tile.empty() || tile.size() > dsa_detail::chunk || base % dsa_detail::chunk ||
        base > kestrel::kMaxTokens - tile.size() || !tile.data() || !accepted ||
        winners.size() != kestrel::kDsaTopK || out.size() != kestrel::kDsaTopK ||
        !winners.data() || !out.data())
        throw std::invalid_argument("invalid exact DSA tile");
    dsa_detail::select_exact<<<1, 256, 0, stream>>>(
        tile.data(), unsigned(base), unsigned(tile.size()), winners.data(), out.data(), accepted,
        check_float_range);
    check(cudaGetLastError());
}

// All buffers are disjoint device arrays. Consume out after stream completion
// only if accepted=1. A nonfinite visible score leaves out untouched.
inline void select_dsa(std::span<const float> scores, std::size_t position,
                       std::span<std::uint32_t> out, int* accepted,
                       cudaStream_t stream = nullptr) {
    if (scores.size() > kestrel::kMaxTokens || position >= scores.size())
        throw std::out_of_range("invalid Nano DSA history or query");
    if (!scores.data() || !out.data() || !accepted ||
        out.size() != std::min(position + 1, kestrel::kDsaTopK))
        throw std::invalid_argument("invalid DSA selection storage");
    dsa_detail::select<<<1, 256, 0, stream>>>(
        scores.data(), static_cast<unsigned>(position + 1), out.data(), accepted);
    check(cudaGetLastError());
}
} // namespace device
#endif
