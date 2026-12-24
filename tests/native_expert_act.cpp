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
            blk[0] = (std::uint8_t)(126 + ((r + b) & 3));  // nearby E8M0 scales, including ggml half-scale 0.5 at 127
            for (int j = 0; j < 16; ++j) {
                const int lo = (r + b + j) & 15;
                const int hi = (r + 3 * b + j + 5) & 15;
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
    {
        static constexpr float kExpect[16] = {0.f,  1.f,  2.f,  3.f,  4.f,  6.f,  8.f,  12.f,
                                              0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
        for (int c = 0; c < 16; ++c)
            check(native_mxfp4_kvalue(c) == kExpect[c], "doubled E2M1 table matches ggml, including negative codes");
        check(native_mxfp4_kvalue(8) == 0.f && native_mxfp4_kvalue(9) == -1.f && native_mxfp4_kvalue(14) == -8.f,
              "negative MXFP4 codes use magnitude from the low 3 bits");
    }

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

    // Official checkpoint packing is adjacent nibbles with scale 2^(e-127). Native load remaps
    // that into ggml MXFP4; dequant-then-dot of the stored ggml rows must match official math.
    {
        constexpr int rows = 3, cols = 64;
        const int half = cols / 2, nb = cols / 32;
        std::vector<std::uint8_t> official_codes((std::size_t)rows * (std::size_t)half);
        std::vector<std::uint8_t> official_scales((std::size_t)rows * (std::size_t)nb);
        std::vector<float> official_w((std::size_t)rows * (std::size_t)cols);
        static constexpr float kOfficial[16] = {0.f,  0.5f,  1.f,  1.5f,  2.f,  3.f,  4.f,  6.f,
                                                -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) official_scales[(std::size_t)r * nb + b] = (std::uint8_t)(125 + ((r + b) & 3));
            for (int i = 0; i < half; ++i) {
                const int lo = (r + i) & 15;
                const int hi = (r + i + 7) & 15;
                official_codes[(std::size_t)r * half + i] = (std::uint8_t)(lo | (hi << 4));
            }
            for (int c = 0; c < cols; ++c) {
                const std::uint8_t packed = official_codes[(std::size_t)r * half + (c >> 1)];
                const int code = (c & 1) ? (packed >> 4) : (packed & 15);
                const int e = official_scales[(std::size_t)r * nb + (c / 32)];
                official_w[(std::size_t)r * cols + c] = kOfficial[code] * std::ldexp(1.f, e - 127);
            }
        }
        std::vector<std::uint8_t> ggml((std::size_t)rows * (std::size_t)nb * 17u, 0);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                std::uint8_t* blk = ggml.data() + ((std::size_t)r * nb + b) * 17u;
                blk[0] = official_scales[(std::size_t)r * nb + b];
                const std::uint8_t* src = official_codes.data() + (std::size_t)r * half + b * 16;
                for (int j = 0; j < 16; ++j) {
                    const int even = src[j] & 15;
                    const int odd = src[j] >> 4;
                    if (j < 8) {
                        blk[1 + 2 * j] = (std::uint8_t)((blk[1 + 2 * j] & 0xf0) | even);
                        blk[1 + 2 * j + 1] = (std::uint8_t)((blk[1 + 2 * j + 1] & 0xf0) | odd);
                    } else {
                        blk[1 + 2 * (j - 8)] = (std::uint8_t)((blk[1 + 2 * (j - 8)] & 0x0f) | (even << 4));
                        blk[1 + 2 * (j - 8) + 1] = (std::uint8_t)((blk[1 + 2 * (j - 8) + 1] & 0x0f) | (odd << 4));
                    }
                }
            }
        }
        std::vector<float> xoff(cols), y_ggml(rows), y_off(rows), deq(cols);
        for (int i = 0; i < cols; ++i) xoff[i] = 0.125f * (float)((i % 7) - 3);
        native_mxfp4_gemv_f32(ggml.data(), rows, cols, xoff.data(), y_ggml.data());
        for (int r = 0; r < rows; ++r) {
            native_mxfp4_dequant_row(ggml.data() + (std::size_t)r * nb * 17u, cols, deq.data());
            float acc_g = 0.f, acc_o = 0.f;
            for (int c = 0; c < cols; ++c) {
                check(std::fabs(deq[c] - official_w[(std::size_t)r * cols + c]) == 0.f,
                      "ggml MXFP4 dequant matches official adjacent-nibble decode");
                acc_g += deq[c] * xoff[c];
                acc_o += official_w[(std::size_t)r * cols + c] * xoff[c];
            }
            y_off[r] = acc_o;
            check(std::fabs(y_ggml[r] - acc_g) == 0.f, "host FP32 MXFP4 GEMV matches ggml dequant-then-dot");
            check(std::fabs(y_ggml[r] - y_off[r]) < 1e-6f, "host FP32 MXFP4 GEMV matches official dequant-then-dot");
        }
    }

    // Grouped gateless layout claimed by native_expert_grouped_fp32: [up | down], entry-major w1/act, slot-major out.
    {
        constexpr int n_groups = 2, n_embd_g = 64, n_ff_g = 64, n_used = 3;
        const int up_row = native_mxfp4_row_bytes(n_embd_g);
        const int down_row = native_mxfp4_row_bytes(n_ff_g);
        const int blob_bytes = n_ff_g * up_row + n_embd_g * down_row;
        std::vector<std::vector<std::uint8_t>> blobs(n_groups);
        std::vector<const std::uint8_t*> blob_ptr(n_groups);
        for (int g = 0; g < n_groups; ++g) {
            std::vector<std::uint8_t> up, down;
            fill_rowmajor(up, n_ff_g, n_embd_g);
            fill_rowmajor(down, n_embd_g, n_ff_g);
            blobs[g].resize((std::size_t)blob_bytes);
            std::memcpy(blobs[g].data(), up.data(), up.size());
            std::memcpy(blobs[g].data() + (std::size_t)n_ff_g * up_row, down.data(), down.size());
            blob_ptr[g] = blobs[g].data();
        }
        const std::int32_t grp_start[3] = {0, 2, 3};
        const std::int32_t ent_tok[3] = {0, 0, 0};
        const std::int32_t ent_dst[3] = {2, 0, 1};
        std::vector<float> lat(n_embd_g), w1(n_used * n_ff_g), act(n_used * n_ff_g), out(n_used * n_embd_g);
        for (int i = 0; i < n_embd_g; ++i) lat[i] = 0.2f * (float)((i % 9) - 4);
        native_expert_grouped_fp32_ref(blob_ptr.data(), n_groups, grp_start, ent_dst, ent_tok, n_embd_g, n_ff_g, lat.data(),
                                       16.f, w1.data(), act.data(), out.data(), false);
        for (int e = 0; e < n_used; ++e) {
            const int g = e < 2 ? 0 : 1;
            std::vector<float> w1_e(n_ff_g), act_e(n_ff_g), y(n_embd_g);
            native_mxfp4_gemv_f32(blobs[g].data(), n_ff_g, n_embd_g, lat.data(), w1_e.data());
            for (int i = 0; i < n_ff_g; ++i) {
                act_e[i] = native_expert_relu2(w1_e[i], 16.f);
                check(std::fabs(w1[(std::size_t)e * n_ff_g + i] - w1_e[i]) == 0.f, "grouped FP32 w1 matches up GEMV");
                check(std::fabs(act[(std::size_t)e * n_ff_g + i] - act_e[i]) == 0.f, "grouped FP32 act matches relu2");
            }
            native_mxfp4_gemv_f32(blobs[g].data() + (std::size_t)n_ff_g * up_row, n_embd_g, n_ff_g, act_e.data(), y.data());
            const int slot = ent_dst[e];
            for (int r = 0; r < n_embd_g; ++r) {
                check(std::fabs(out[(std::size_t)slot * n_embd_g + r] - y[r]) == 0.f,
                      "grouped FP32 w2 matches down GEMV of the same FP32 act");
            }
        }

        std::vector<std::vector<std::uint8_t>> blobs_cm = blobs;
        std::vector<const std::uint8_t*> blob_cm_ptr(n_groups);
        for (int g = 0; g < n_groups; ++g) {
            std::vector<std::uint8_t> down(blobs[g].begin() + (std::size_t)n_ff_g * up_row, blobs[g].end());
            std::vector<std::uint8_t> down_cm;
            permute_down_colmajor(down, down_cm, n_embd_g, n_ff_g);
            std::memcpy(blobs_cm[g].data() + (std::size_t)n_ff_g * up_row, down_cm.data(), down_cm.size());
            blob_cm_ptr[g] = blobs_cm[g].data();
        }
        std::vector<float> w1_cm(n_used * n_ff_g), act_cm(n_used * n_ff_g), out_cm(n_used * n_embd_g);
        native_expert_grouped_fp32_ref(blob_cm_ptr.data(), n_groups, grp_start, ent_dst, ent_tok, n_embd_g, n_ff_g,
                                       lat.data(), 16.f, w1_cm.data(), act_cm.data(), out_cm.data(), true);
        for (int i = 0; i < n_used * n_ff_g; ++i) {
            check(std::fabs(w1_cm[i] - w1[i]) == 0.f, "column-major grouped path keeps the same FP32 w1");
            check(std::fabs(act_cm[i] - act[i]) == 0.f, "column-major grouped path keeps the same FP32 act");
        }
        for (int i = 0; i < n_used * n_embd_g; ++i)
            check(std::fabs(out_cm[i] - out[i]) < 1e-5f, "column-major grouped W_down matches row-major grouped w2");
    }
    return 0;
}
