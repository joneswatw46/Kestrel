#pragma once

#include "basalt/kernels/exl3_dense.hpp"

namespace basalt::kernels::exl3_core {

struct PromptStats {
    int single = 0, batch = 0, slices = 0, reused = 0, activated = 0, gemms = 0;
};

inline bool prompt_rows(Mode mode, int rows) {
    return rows > 0 && (rows <= 256 ? mode.two_words : mode.swizzle);
}

template<class Geometry>
inline bool prompt_enabled(int sm, int sms, bool native_single, bool uniform, const Geometry& g,
                           const char* strategy, const char* grouped) {
    return (!strategy || !*strategy) && (!grouped || !*grouped) && !g.exl3_v8 &&
           g.ex_gu_type == 166 && g.ex_d_type == 166 &&
           dense_enabled({true, false}, sm, sms, native_single, uniform, g);
}

inline bool separate(const void* p, size_t bytes, const void* q, size_t other) {
    const auto a = uintptr_t(p), b = uintptr_t(q);
    return a && b && (a <= b ? b - a >= bytes : a - b >= other);
}

inline bool prompt_layout(int64_t k, int64_t out, int count, const Exl3DenseSlice* s,
                          const void* bank, size_t bytes, size_t dq_bytes) {
    constexpr int gdp[] = {3072, 9216, 4608, 1536}, sdsa[] = {4096, 256, 256}, eh[] = {3072};
    const int* widths = nullptr;
    if (k == 3072 && count == 4 && out == 18432) widths = gdp;
    if (k == 3072 && count == 3 && out == 4608) widths = sdsa;
    if (k == 6144 && count == 1 && out == 3072) widths = eh;
    if (!widths || !s || !bank || (uintptr_t(bank) & 15)) return false;
    const size_t need = size_t(k) * out * 2;
    if (bytes < need) return false;
    for (int i = 0; i < count; ++i) {
        const auto& a = s[i];
        if (a.n_out != widths[i] || size_t(k) * widths[i] * 2 > dq_bytes ||
            (count > 1 ? cpu::exl3_k2(a.type) != 14 : !cpu::exl3_supported(a.type)) ||
            ((uintptr_t(a.trellis) | uintptr_t(a.suh) | uintptr_t(a.svh)) & 15) ||
            !separate(bank, need, a.trellis, cpu::exl3_matrix_bytes(a.type, k, a.n_out)) ||
            !separate(bank, need, a.suh, k * 2) || !separate(bank, need, a.svh, a.n_out * 2)) return false;
    }
    return true;
}

// Only SDSA (three slices, 27 MiB) benefits from batching. GDP's 108 MiB
// group delays consumption, so it stays on the original per-slice dq_ path.
// A single slice is the separate eh reuse plan, never a batched launch.
inline bool prompt_projection(int64_t k, int64_t out, int count, const Exl3DenseSlice* s,
                              const void* bank, size_t bytes, size_t dq_bytes) {
    return (count == 3 || count == 1) && prompt_layout(k, out, count, s, bank, bytes, dq_bytes);
}

// Caller validates the complete group before submitting any work.
void prompt_dequant(const Exl3DenseSlice* slices, int count, uint16_t* dst, void* stream);

}  // namespace basalt::kernels::exl3_core
