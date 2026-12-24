#pragma once

#include <limits>
#include <stdexcept>

namespace device {
// The current kernels are qualified only for the exact SM120 target.
inline void require_sm120(int major, int minor) {
    if (major != 12 || minor != 0) throw std::runtime_error("requires SM120");
}

struct Mxfp4Launch {
    static constexpr unsigned threads = 256;
    unsigned values;

    // Each complete 128 x 4 scale tile occupies 8192 packed bytes.
    unsigned blocks() const { return values / 2 / threads; }
};

inline Mxfp4Launch mxfp4_launch(unsigned rows, unsigned groups) {
    if (!rows || !groups || rows % 128 || groups % 4)
        throw std::invalid_argument("incomplete MXFP4 scale tiles");
    if (rows > std::numeric_limits<unsigned>::max() / 32 / groups)
        throw std::overflow_error("MXFP4 value count overflow");
    return {rows * groups * 32};
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned mxfp4_scale_offset(unsigned byte, unsigned groups) {
    const unsigned scale = byte / 16;
    const unsigned r = scale / groups, g = scale % groups;
    const unsigned tile = (r / 128) * (groups / 4) + g / 4;
    return tile * 512 + (r % 32) * 16 + (r / 32 % 4) * 4 + g % 4;
}
} // namespace device
