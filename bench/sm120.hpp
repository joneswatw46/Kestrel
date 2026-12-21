#pragma once

#include <stdexcept>

namespace device {
// The current kernels are qualified only for the exact SM120 target.
inline void require_sm120(int major, int minor) {
    if (major != 12 || minor != 0) throw std::runtime_error("requires SM120");
}
} // namespace device
