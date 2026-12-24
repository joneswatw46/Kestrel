// CPU contract: native official decode keeps FP32 expert activations; pack path stays q8_1.
#include "models/mistral5/native_expert_act.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace basalt::models::mistral5;

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "native expert act contract: %s\n", what);
        std::exit(1);
    }
}

void fill_rowmajor(std::vector<std::uint8_t>& w, int rows, int cols) {
    const int nb = cols / 32;
    w.assign((std::size_t)rows * (std::size_t)nb * 17u, 0);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            std::uint8_t* blk = w.data() + ((std::size_t)r * (std::size_t)nb + (std::size_t)b) * 17u;
            blk[0] = 127;  // half-scale 0.5, doubled kvalues restore 1.0 * code-scale
            for (int j = 0; j < 16; ++j) {
                const int lo = (r + b + j) & 7;
                const int hi = (r + b + j + 3) & 7;
                blk[1 + j] = (std::uint8_t)(lo | (hi << 4));
            }
        }
    }
}

void permute_down_colmajor(const std::vector<std::uint8_t>& src, std::vector<std::uint8_t>& dst, int n_embd, int n_ff) {
    const int n_groups = n_ff / 32;
    const std::size_t row_bytes = (std::size_t)n_groups * 17u;
    dst.assign(src.size(), 0);
    for (int cg = 0; cg < n_groups; ++cg) {
        std::uint8_t* g_dst = dst.data() + (std::size_t)cg * (std::size_t)n_embd * 17u;
        std::uint8_t* cols = g_dst + n_embd;
        const std::size_t col_stride = (std::size_t)(n_embd >> 1);
        for (int r = 0; r < n_embd; ++r) g_dst[r] = src[(std::size_t)r * row_bytes + (std::size_t)cg * 17u];
        for (int ch = 0; ch < n_embd / 64; ++ch) {
            const int r_lo_base = ch * 64;
            const int r_hi_base = r_lo_base + 32;
            for (int k = 0; k < 32; ++k) {
                const std::uint8_t* b_lo = src.data() + (std::size_t)(r_lo_base + k) * row_bytes + (std::size_t)cg * 17u + 1u;
                const std::uint8_t* b_hi = src.data() + (std::size_t)(r_hi_base + k) * row_bytes + (std::size_t)cg * 17u + 1u;
                for (int m = 0; m < 16; ++m) {
                    const std::uint8_t vlo = b_lo[m];
                    const std::uint8_t vhi = b_hi[m];
                    cols[(std::size_t)m * col_stride + (std::size_t)ch * 32u + (std::size_t)k] =
                        (std::uint8_t)((vlo & 0x0Fu) | ((vhi & 0x0Fu) << 4));
                    cols[(std::size_t)(m + 16) * col_stride + (std::size_t)ch * 32u + (std::size_t)k] =
                        (std::uint8_t)(((vlo >> 4) & 0x0Fu) | (vhi & 0xF0u));
                }
            }
        }
    }
}

}  // namespace

int main() {
    check(native_expert_act_fmt(true) == kExpertActFp32, "native official mode selects FP32 expert activations");
    check(!native_expert_act_is_q8_1(native_expert_act_fmt(true)),
          "native official mode does not select q8_1 expert activations");
    check(std::strcmp(native_expert_act_name(native_expert_act_fmt(true)), "fp32") == 0,
          "native official expert activation name is fp32");
    check(native_expert_act_fmt(false) == kExpertActQ8_1, "pack path keeps q8_1 expert activations");
    check(native_expert_act_is_q8_1(native_expert_act_fmt(false)), "pack path still selects q8_1");
    check(std::strcmp(native_expert_act_name(kExpertActQ8_1), "q8_1") == 0, "pack q8_1 name stays q8_1");

    check(native_mxfp4_scale_half(127) == 0.5f, "MXFP4 E8M0 127 is the ggml half-scale 0.5");
    check(native_mxfp4_kvalue(7) == 12.f && native_mxfp4_kvalue(15) == -12.f, "doubled E2M1 table matches ggml");

    constexpr int kRows = 4, kCols = 64;
    std::vector<std::uint8_t> w;
    fill_rowmajor(w, kRows, kCols);
    std::vector<float> x(kCols), y(kRows), y_ref(kRows);
    for (int i = 0; i < kCols; ++i) x[i] = 0.25f * (float)((i % 5) - 2);
    native_mxfp4_gemv_f32(w.data(), kRows, kCols, x.data(), y.data());
    std::vector<float> deq(kCols);
    for (int r = 0; r < kRows; ++r) {
        native_mxfp4_dequant_row(w.data() + (std::size_t)r * (kCols / 32) * 17u, kCols, deq.data());
        float acc = 0.f;
        for (int c = 0; c < kCols; ++c) acc += deq[c] * x[c];
        y_ref[r] = acc;
        check(std::fabs(y[r] - y_ref[r]) == 0.f, "FP32 MXFP4 GEMV matches dequant-then-dot");
    }

    constexpr int n_embd = 64, n_ff = 32;
    std::vector<std::uint8_t> down, down_cm;
    fill_rowmajor(down, n_embd, n_ff);
    permute_down_colmajor(down, down_cm, n_embd, n_ff);
    std::vector<float> h(n_ff), out_rm(n_embd), out_cm(n_embd);
    for (int i = 0; i < n_ff; ++i) h[i] = native_expert_relu2(0.1f * (float)(i - 8), 16.f);
    native_mxfp4_gemv_f32(down.data(), n_embd, n_ff, h.data(), out_rm.data());
    native_mxfp4_colmajor_down_gemv_f32(down_cm.data(), n_embd, n_ff, h.data(), out_cm.data());
    for (int r = 0; r < n_embd; ++r)
        check(std::fabs(out_rm[r] - out_cm[r]) < 1e-6f, "column-major W_down FP32 GEMV matches row-major");

    check(native_expert_relu2(-1.f, 16.f) == 0.f, "squared ReLU is zero for non-positive w1");
    check(native_expert_fp32_plane_bytes(10, 4096) == 163840, "Nano FP32 expert plane is 10x4096 floats");
    return 0;
}
