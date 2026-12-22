#pragma once

#include "dsa_select.hpp"

#if defined(__CUDACC__) || defined(__CUDA__)
#include "device.hpp"
#endif

namespace device::dsa_detail {

inline constexpr unsigned width = kestrel::kDsaTopK;
static_assert(width && !(width & (width - 1)));

// One block owns both the retained top K and a tile of K new candidates.
// The host test runs the same network with a serial block.
template<class Block>
#if defined(__CUDACC__) || defined(__CUDA__)
__device__
#endif
inline void rank(Block block, std::uint64_t* keys, const float* scores,
                 unsigned visible, std::uint32_t* out, int* accepted) {
    // Each pass partitions the tile into disjoint pairs at this stride.
    auto exchange = [&](std::uint64_t* tile, unsigned span, unsigned stride, bool reverse) {
        for (unsigned p = block.lane; p < width / 2; p += block.size) {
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
        bool invalid = false;
        for (unsigned i = block.lane; i < width; i += block.size) {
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
        for (unsigned span = 2; span <= width; span *= 2)
            for (unsigned stride = span / 2; stride; stride /= 2)
                exchange(tile, span, stride, base != 0);
        if (base) {
            // Split at K and only finish merging the better half.
            for (unsigned i = block.lane; i < width; i += block.size)
                if (tile[i] < keys[i]) keys[i] = tile[i];
            block.wait();
            for (unsigned stride = width / 2; stride; stride /= 2)
                exchange(keys, width, stride, false);
        }
    }
    for (unsigned i = block.lane; i < width && i < visible; i += block.size)
        out[i] = static_cast<std::uint32_t>(keys[i]);
    block.wait();
    if (!block.lane) *accepted = 1;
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
} // namespace dsa_detail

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
