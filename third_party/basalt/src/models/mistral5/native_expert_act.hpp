// Host-only expert activation format selection and MXFP4 FP32 helpers. No CUDA.
//
// Official native directories load MXFP4 experts, then run Basalt's fast
// grouped expert path with q8_1 activations. The unmodified .basalt / pack
// path uses the same q8_1 expert activations. FP32 expert helpers remain for
// dump/debug of the old native GEMM, not for product generate.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace basalt::models::mistral5 {

constexpr int kExpertActQ8_1 = 0;
constexpr int kExpertActFp32 = 1;

/// Native official product generate uses Basalt q8_1 expert activations.
/// Pack loads keep q8_1. The native_official flag no longer selects FP32.
inline int native_expert_act_fmt(bool native_official) {
    (void)native_official;
    return kExpertActQ8_1;
}

inline const char* native_expert_act_name(int fmt) {
    return fmt == kExpertActFp32 ? "fp32" : "q8_1";
}

inline bool native_expert_act_is_q8_1(int fmt) { return fmt == kExpertActQ8_1; }

/// ggml MXFP4 E8M0 half-scale: d = 2^(e-128), matching CUDA mxfp4_scale.
inline float native_mxfp4_scale_half(std::uint8_t e) {
    const std::uint32_t bits = e < 2 ? 0x00200000u << e : (std::uint32_t)(e - 1) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// Doubled E2M1 values shared by MXFP4 / NVFP4 (kvalues_fp4).
inline float native_mxfp4_kvalue(int code) {
    static constexpr float kV[16] = {0.f, 1.f, 2.f,  3.f,  4.f,  6.f,  8.f,  12.f,
                                     0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
    return kV[code & 15];
}

/// One ggml MXFP4 row of `cols` values (`cols` a multiple of 32, 17 bytes a block).
inline void native_mxfp4_dequant_row(const std::uint8_t* row, int cols, float* out) {
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const std::uint8_t* blk = row + (std::size_t)b * 17;
        const float d = native_mxfp4_scale_half(blk[0]);
        const std::uint8_t* qs = blk + 1;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * native_mxfp4_kvalue(qs[j] & 0x0f);
            out[b * 32 + j + 16] = d * native_mxfp4_kvalue(qs[j] >> 4);
        }
    }
}

/// y[r] = W[r] . x for a row-major MXFP4 matrix [rows][cols].
inline void native_mxfp4_gemv_f32(const std::uint8_t* w, int rows, int cols, const float* x, float* y) {
    const int row_bytes = (cols / 32) * 17;
    float tmp[32];
    for (int r = 0; r < rows; ++r) {
        const std::uint8_t* row = w + (std::size_t)r * (std::size_t)row_bytes;
        float acc = 0.f;
        const int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            native_mxfp4_dequant_row(row + (std::size_t)b * 17, 32, tmp);
            const float* xb = x + b * 32;
            for (int j = 0; j < 32; ++j) acc += tmp[j] * xb[j];
        }
        y[r] = acc;
    }
}

/// Column-major MXFP4 W_down [n_embd][n_ff] after mxfp4_permute_down_colmajor:
/// groups of 32 columns, each the n_embd E8M0 scales then 32 columns of n_embd/2 bytes.
inline float native_mxfp4_colmajor_down_at(const std::uint8_t* down, int n_embd, int n_ff, int row, int col) {
    const int cg = col / 32;
    const int m = col % 32;
    const std::size_t group_bytes = (std::size_t)n_embd * 17u;
    const std::uint8_t* g = down + (std::size_t)cg * group_bytes;
    const float d = native_mxfp4_scale_half(g[row]);
    const std::uint8_t* cols = g + (std::size_t)n_embd;
    const int ch = row / 64;
    const int k = row % 64;
    const std::size_t col_stride = (std::size_t)(n_embd >> 1);
    const std::uint8_t packed = cols[(std::size_t)m * col_stride + (std::size_t)ch * 32u + (std::size_t)(k & 31)];
    const int code = (k < 32) ? (packed & 0x0f) : (packed >> 4);
    (void)n_ff;
    return d * native_mxfp4_kvalue(code);
}

inline void native_mxfp4_colmajor_down_gemv_f32(const std::uint8_t* down, int n_embd, int n_ff, const float* x,
                                                float* y) {
    for (int r = 0; r < n_embd; ++r) {
        float acc = 0.f;
        for (int c = 0; c < n_ff; ++c) acc += native_mxfp4_colmajor_down_at(down, n_embd, n_ff, r, c) * x[c];
        y[r] = acc;
    }
}

inline float native_expert_relu2(float u, float cap) {
    const float r = u <= 0.f ? 0.f : std::fmax(cap * std::tanh(u / cap), 0.f);
    return r * r;
}

/// Scratch offsets used by the native FP32 grouped expert path. `fa` is the
/// 256-byte-aligned cap_entries * n_ff float plane used by native_expert_grouped.
inline std::size_t native_expert_fp32_plane_bytes(int cap_entries, int n_ff) {
    const std::size_t f = (std::size_t)cap_entries * (std::size_t)n_ff * sizeof(float);
    return (f + 255) & ~(std::size_t)255;
}

inline int native_mxfp4_row_bytes(int cols) { return (cols / 32) * 17; }

/// Host reference of native_expert_grouped_fp32. Each blob is a gateless MXFP4
/// expert: n_ff up rows of n_embd, then n_embd down rows of n_ff. `w1` and `act`
/// are entry-major [entries][n_ff]. `out` is slot-major via `ent_dst`.
inline void native_expert_grouped_fp32_ref(const std::uint8_t* const* blobs, int n_groups, const std::int32_t* grp_start,
                                           const std::int32_t* ent_dst, const std::int32_t* ent_tok, int n_embd, int n_ff,
                                           const float* lat, float cap, float* w1, float* act, float* out,
                                           bool colmajor_down) {
    const int up_row = native_mxfp4_row_bytes(n_embd);
    const int down_off = n_ff * up_row;
    for (int g = 0; g < n_groups; ++g) {
        const std::uint8_t* blob = blobs[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float* x = lat + (std::size_t)ent_tok[e] * (std::size_t)n_embd;
            float* w1_e = w1 + (std::size_t)e * (std::size_t)n_ff;
            float* act_e = act + (std::size_t)e * (std::size_t)n_ff;
            native_mxfp4_gemv_f32(blob, n_ff, n_embd, x, w1_e);
            for (int i = 0; i < n_ff; ++i) act_e[i] = native_expert_relu2(w1_e[i], cap);
            float* y = out + (std::size_t)ent_dst[e] * (std::size_t)n_embd;
            if (colmajor_down)
                native_mxfp4_colmajor_down_gemv_f32(blob + down_off, n_embd, n_ff, act_e, y);
            else
                native_mxfp4_gemv_f32(blob + down_off, n_embd, n_ff, act_e, y);
        }
    }
}

}  // namespace basalt::models::mistral5
