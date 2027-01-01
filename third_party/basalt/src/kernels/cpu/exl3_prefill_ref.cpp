// CPU reconstruct + GEMM reference for the fused EXL3 prefill kernel.
#include "basalt/kernels/cpu/exl3_prefill_ref.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::kernels::cpu {
namespace {

void hadamard128_unnorm(float* v) {
    for (int len = 1; len < kExl3Had; len <<= 1)
        for (int i = 0; i < kExl3Had; i += len << 1)
            for (int j = i; j < i + len; ++j) {
                const float a = v[j], c = v[j + len];
                v[j] = a + c;
                v[j + len] = a - c;
            }
}

float f16_load(const uint16_t* p, int i) { return f32_from_f16(p[i]); }

uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

int perm_of(int t) {
    constexpr int kRowOf4[4] = {0, 1, 8, 9};
    const int j = t & 7, g = t >> 3;
    return ((g % 4) * 2 + kRowOf4[j % 4]) * 16 + g / 4 + 8 * (j / 4);
}

int step_end_of(int k2, int t) {
    return k2 % 2 == 0 ? (t + 1) * (k2 / 2) : ((t + 1) / 2) * k2 + (t % 2 == 0 ? k2 / 2 : 0);
}

float mul1_value(uint32_t state) {
    const uint32_t x = state * kExl3Mul1;
    const int sum = (int) ((x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24));
    const float v = (float) ((double) (1024 + sum) * (double) kExl3KInv + (double) kExl3KBias);
    return f32_from_f16(f16_from_f32(v));
}

void dequant_inner(int type, const uint8_t* w, int n_in, int n_out, float* out) {
    const int k2 = exl3_k2(type), kt_n = n_in / 16;
    const size_t tile = (size_t) 16 * k2;
    uint16_t st[256];
    for (int nt = 0; nt < n_out / 16; ++nt)
        for (int kt = 0; kt < kt_n; ++kt) {
            const uint8_t* tb = w + ((size_t) nt * kt_n + kt) * tile;
            for (int t = 0; t < 256; ++t) {
                const int e = step_end_of(k2, t), hi = (e - 1) / 32, lo = (hi + (int) (tile / 4) - 1) % (int) (tile / 4);
                const uint64_t v = ((uint64_t) ld32(tb + 4 * lo) << 32) | ld32(tb + 4 * hi);
                st[t] = (uint16_t) (v >> ((hi + 1) * 32 - e));
            }
            for (int t = 0; t < 256; ++t) {
                const int p = perm_of(t);
                out[(size_t) (16 * nt + p % 16) * n_in + 16 * kt + p / 16] = mul1_value(st[t]);
            }
        }
}

}  // namespace

void exl3_reconstruct_f16(int type, int n_in, int n_out, const uint8_t* trellis, const uint16_t* suh,
                          const uint16_t* svh, uint16_t* w_f16) {
    std::vector<float> inner((size_t) n_out * (size_t) n_in);
    dequant_inner(type, trellis, n_in, n_out, inner.data());
    const int nkb = n_in / kExl3Had, nb = n_out / kExl3Had;
    std::vector<float> tile((size_t) kExl3Had * (size_t) kExl3Had);
    for (int ob = 0; ob < nb; ++ob) {
        for (int ib = 0; ib < nkb; ++ib) {
            for (int r = 0; r < kExl3Had; ++r) {
                float* row = tile.data() + (size_t) r * kExl3Had;
                const float* src = inner.data() + (size_t) (ob * kExl3Had + r) * n_in + ib * kExl3Had;
                for (int k = 0; k < kExl3Had; ++k) row[k] = src[k];
                hadamard128_unnorm(row);
            }
            for (int k = 0; k < kExl3Had; ++k) {
                float col[kExl3Had];
                for (int r = 0; r < kExl3Had; ++r) col[r] = tile[(size_t) r * kExl3Had + k];
                hadamard128_unnorm(col);
                const float sk = f16_load(suh, ib * kExl3Had + k);
                for (int r = 0; r < kExl3Had; ++r) {
                    const float v = col[r] * 0.0078125f * sk * f16_load(svh, ob * kExl3Had + r);
                    w_f16[(size_t) (ob * kExl3Had + r) * n_in + ib * kExl3Had + k] = f16_from_f32(v);
                }
            }
        }
    }
}

void exl3_prefill_gemm_ref(int type, int n_in, int n_out, const uint8_t* trellis, const uint16_t* suh,
                           const uint16_t* svh, const uint16_t* x_f16, int rows, float* y) {
    std::vector<uint16_t> w((size_t) n_out * (size_t) n_in);
    exl3_reconstruct_f16(type, n_in, n_out, trellis, suh, svh, w.data());
    for (int m = 0; m < rows; ++m) {
        for (int n = 0; n < n_out; ++n) {
            float acc = 0.f;
            const uint16_t* wr = w.data() + (size_t) n * n_in;
            const uint16_t* xr = x_f16 + (size_t) m * n_in;
            for (int k = 0; k < n_in; ++k) acc += f32_from_f16(xr[k]) * f32_from_f16(wr[k]);
            y[(size_t) m * n_out + n] = acc;
        }
    }
}

void exl3_prefill_gemm_tiled(int type, int n_in, int n_out, const uint8_t* trellis, const uint16_t* suh,
                             const uint16_t* svh, const uint16_t* x_f16, int rows, float* y) {
    std::vector<uint16_t> w((size_t) n_out * (size_t) n_in);
    exl3_reconstruct_f16(type, n_in, n_out, trellis, suh, svh, w.data());
    std::fill(y, y + (size_t) rows * n_out, 0.f);
    for (int m0 = 0; m0 < rows;) {
        const int left = rows - m0;
        const int tm = left >= 64 ? 64 : (left >= 32 ? 32 : left);
        for (int n0 = 0; n0 < n_out; n0 += 128) {
            const int tn = std::min(128, n_out - n0);
            for (int m = 0; m < tm; ++m) {
                for (int n = 0; n < tn; ++n) {
                    float acc = y[(size_t) (m0 + m) * n_out + n0 + n];
                    const uint16_t* wr = w.data() + (size_t) (n0 + n) * n_in;
                    const uint16_t* xr = x_f16 + (size_t) (m0 + m) * n_in;
                    for (int k0 = 0; k0 < n_in; k0 += 128) {
                        const int tk = std::min(128, n_in - k0);
                        for (int k = 0; k < tk; ++k) acc += f32_from_f16(xr[k0 + k]) * f32_from_f16(wr[k0 + k]);
                    }
                    y[(size_t) (m0 + m) * n_out + n0 + n] = acc;
                }
            }
        }
        m0 += tm;
    }
}

}  // namespace basalt::kernels::cpu
