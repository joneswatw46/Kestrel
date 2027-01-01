// Internal SM120 Nano experiments. Only the host dispatch reads the mode.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::kernels::exl3_core {

struct Mode {
    bool two_words = false, swizzle = false;
};

inline Mode parse(const char* value) {
    if (!value) return {};
    if (!std::strcmp(value, "short")) return {true, false};
    if (!std::strcmp(value, "pipeline")) return {false, true};
    if (!std::strcmp(value, "both")) return {true, true};
    return {};
}

inline Mode select(Mode mode, int sm, bool uniform, int up_k2, int down_k2,
                   int64_t latent, int64_t hidden, float cap) {
    if (sm != 120 || !uniform || up_k2 != 6 || down_k2 != 6 ||
        latent != 768 || hidden != 4096 || !(cap > 0.f)) return {};
    return mode;
}

int current_sm();

inline Mode requested() { return parse(std::getenv("KESTREL_EXL3_CORE")); }

// Host-only launch evidence for synchronized A/B runs. No pointers to
// observers enter a kernel argument or outlive the caller in a graph.
using Observer = void (*)(const void* kernel, bool candidate, bool up, int bands, int rows, int dynamic_bytes);
inline thread_local Observer observe = nullptr;

#ifdef __CUDACC__
#define EXL3_CORE_HD __host__ __device__ __forceinline__
#else
#define EXL3_CORE_HD inline
#endif

// Eight 16-bit states, three bits apart. Even the most displaced window
// ends within the preceding word (24 + 21 + 16 <= 64).
struct TwoWordWindow {
    static constexpr int NW = 2;
    int hi, shift;

    EXL3_CORE_HD explicit TwoWordWindow(int lane) {
        const int end = 24 * (lane + 1);
        hi = (end - 1) >> 5;
        shift = 32 * (hi + 1) - end;
    }
    EXL3_CORE_HD int idx(int j) const { return j == 0 ? hi : (hi ? hi - 1 : 23); }

    EXL3_CORE_HD static uint32_t align(uint32_t low, uint32_t high, int bits) {
#ifdef __CUDA_ARCH__
        return __funnelshift_r(low, high, bits);
#else
        return bits ? (low >> bits) | (high << (32 - bits)) : low;
#endif
    }

    EXL3_CORE_HD void states(const uint32_t (&w)[NW], uint32_t (&st)[8]) const {
        // First align the pair. Shift by another 12 using the remaining
        // high bits, so shift=24 reads w[1] >> 4 without a wrapping SHF.
        const uint32_t last = align(w[0], w[1], shift);
        const uint32_t first = align(last, w[1] >> shift, 12);
#ifdef __CUDACC__
#pragma unroll
#endif
        for (int i = 0; i < 4; ++i) {
            st[i] = (first >> (9 - 3 * i)) & 0xffffu;
            st[i + 4] = (last >> (9 - 3 * i)) & 0xffffu;
        }
    }
};

template<bool Swizzle>
EXL3_CORE_HD int physical_col(int col) {
    return Swizzle ? col ^ ((col >> 2) & 1) : col;
}

#undef EXL3_CORE_HD
}  // namespace basalt::kernels::exl3_core
