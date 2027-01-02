// Internal Nano text decode dispatch. The public GEMV entry stays dynamic.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"

namespace basalt::kernels::exl3_core {

template<class Geometry>
inline bool dense_enabled(Mode mode, int sm, int sms, bool native, bool uniform, const Geometry& g) {
    return native && g.exl3_dense && g.n_embd == 3072 && g.n_ff == 12288 && g.n_vocab == 262144 &&
           g.n_expert == 512 && g.n_used == 10 && g.gdp.heads == 24 && g.gdp.n == 3 &&
           g.n_head == 16 && g.head_dim == 256 &&
           decode(mode, sm, sms, uniform, g.n_latent, g.n_ff_exp, g.clamp);
}

inline bool dense_window(bool enabled, bool generating, const float* embeds, int head, int rows) {
    return enabled && generating && !embeds && head > 0 && head <= rows && rows <= 4;
}

// Validate the entire projection before splitting columns. In particular a
// narrow tail of a wide call never changes the original dispatch.
inline int dense_k2(bool enabled, int in, int count, const Exl3DenseSlice* slices, int ld, int rows) {
    if (!enabled || rows < 1 || rows > 4 || !slices || count < 1 || count > 4) return 0;
    const int k2 = cpu::exl3_k2(slices[0].type);
    if (k2 != 8 && k2 != 10 && k2 != 14) return 0;
    int64_t total = 0;
    for (int i = 0; i < count; ++i) {
        const auto& s = slices[i];
        if (s.type != slices[0].type || !s.trellis || !s.suh || !s.svh ||
            (uintptr_t(s.trellis) & 15) || (uintptr_t(s.suh) & 1) || (uintptr_t(s.svh) & 1) ||
            s.n_out <= 0 || s.n_out % 128) return 0;
        total += s.n_out;
    }
    if (ld < total) return 0;
    // native_exl3.cpp binds GDP Q,K,V,gate and SDSA Q,K,V in this order.
    if (in == 3072) {
        if (count == 4 && slices[0].n_out == 3072 && slices[1].n_out == 9216 &&
            slices[2].n_out == 4608 && slices[3].n_out == 1536) return k2;
        if (count == 3 && slices[0].n_out == 4096 && slices[1].n_out == 256 && slices[2].n_out == 256) return k2;
        if (count == 1 && (total == 4096 || total == 12288 || total == 262144)) return k2;
    }
    if (count == 1 && total == 3072 && (in == 1536 || in == 4096 || in == 12288)) return k2;
    return 0;
}

struct DenseLaunch {
    const void* function = nullptr;
    int fixed_k2 = 0;
    int dynamic_bytes = 0;
    int chunks = 0;
};

DenseLaunch dense_gemv(int n_in, int n_slices, const Exl3DenseSlice* slices, const float* x, float* y,
                       int ld_out, int ncols, void* scratch, void* stream, bool enabled, bool narrow_only = false);

#ifdef __CUDACC__
#define DENSE_HD __host__ __device__ __forceinline__
#else
#define DENSE_HD inline
#endif

// MSB-first circular tile. Word zero contains the last bit of state 7.
// The maximum shift + 7 * step + 16 is 89, 75 or 44 bits respectively.
template<int K2>
struct DenseWindow {
    static_assert(K2 == 14 || K2 == 10 || K2 == 8);
    static constexpr int NW = K2 == 8 ? 2 : 3;
    int idx[NW], shift;

    DENSE_HD DenseWindow(int lane, int) {
        constexpr int words = 4 * K2;
        const int end = words * (lane + 1);
        idx[0] = (end - 1) / 32;
        idx[1] = idx[0] ? idx[0] - 1 : words - 1;
        if constexpr (NW == 3) idx[2] = idx[1] ? idx[1] - 1 : words - 1;
        shift = 32 * (idx[0] + 1) - end;
    }

    DENSE_HD void states(const uint32_t (&w)[NW], uint32_t (&st)[8]) const {
        using Win = TwoWordWindow;
        constexpr int step = K2 / 2;
        const uint32_t lo = Win::align(w[0], w[1], shift);
        if constexpr (K2 == 14) {
            const uint32_t mid = Win::align(w[1], w[2], shift);
            // Groups of 3, 3 and 2. The first state ends at aligned
            // bit 64 inclusive, so keep one bit beyond the middle word.
            const uint32_t b = Win::align(lo, mid, 21);
            const uint32_t a = Win::align(mid, w[2] >> shift, 10);
            st[0] = (a >> 7) & 0xffffu;
            st[1] = a & 0xffffu;
#ifdef __CUDACC__
#pragma unroll
#endif
            for (int i = 0; i < 3; ++i) {
                st[i + 2] = (b >> (14 - 7 * i)) & 0xffffu;
                st[i + 5] = (lo >> (14 - 7 * i)) & 0xffffu;
            }
        } else {
            uint32_t mid;
            if constexpr (K2 == 8) mid = w[1];  // end is always word aligned
            else mid = Win::align(w[1], w[2], shift);
            const uint32_t a = Win::align(lo, mid, 4 * step);
#ifdef __CUDACC__
#pragma unroll
#endif
            for (int i = 0; i < 4; ++i) {
                st[i] = (a >> ((3 - i) * step)) & 0xffffu;
                st[i + 4] = (lo >> ((3 - i) * step)) & 0xffffu;
            }
        }
    }
};

#undef DENSE_HD
}  // namespace basalt::kernels::exl3_core
