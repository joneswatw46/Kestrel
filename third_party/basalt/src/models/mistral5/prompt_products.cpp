#include "models/mistral5/prompt.hpp"
#include "models/mistral5/prompt_exl3_batch.hpp"
#include "models/mistral5/native_prefill.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_core.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/exl3_prefill.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/platform/cublas_library.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
namespace mx = basalt::prefill::mxfp8;

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

namespace {
bool prompt_exl3_use_gemm_path() { return !prompt_exl3_use_fused_prefill(); }
Exl3Grouped prompt_exl3_use_grouped_gemm() {
    return prompt_exl3_grouped(std::getenv("KESTREL_EXL3_GROUPED_GEMM"));
}
}  // namespace

void PromptPath::mx8_exl3_buf(const Mx8& m, const uint16_t* x16, int rows, float* y, int64_t ld_y,
                              uint16_t* dq_buf, size_t dq_bytes, cudaStream_t st) {
    int64_t col_off = 0;
    const bool fused = prompt_exl3_long_chunk(rows) && !prompt_exl3_use_gemm_path();
    const int64_t chunk_out = std::max<int64_t>(
        128, ((int64_t) (dq_bytes / ((size_t) m.K * sizeof(uint16_t))) / 128) * 128);
    for (int si = 0; si < m.exl3_n; ++si) {
        const auto& sl = m.exl3[si];
        if (fused && sl.n_out % 128 == 0 && m.K % 128 == 0) {
            bk::exl3_prefill_dense(sl.type, (int) m.K, sl.n_out, sl.trellis, sl.suh, sl.svh, x16, rows,
                                   y + col_off, (int) ld_y, st);
            col_off += sl.n_out;
            continue;
        }
        const int k2 = cpu::exl3_k2(sl.type);
        for (int64_t r0 = 0; r0 < sl.n_out; r0 += chunk_out) {
            const int64_t sub = std::min<int64_t>(chunk_out, sl.n_out - r0);
            const auto* tr = static_cast<const uint8_t*>(sl.trellis) + (size_t) r0 * (size_t) m.K * (size_t) k2 / 16;
            const auto* svh = static_cast<const uint16_t*>(sl.svh) + r0;
            if (timing) ++timing->dense_dequants;
            bk::exl3_dequant_slice_f16(sl.type, m.K, sub, tr, sl.suh, svh, dq_buf, st);
            ++products.stats.single;
            gemm_xf16(dq_buf, sub, m.K, x16, rows, y + col_off + r0, ld_y, false, st);
            ++products.stats.gemms;
        }
        col_off += sl.n_out;
    }
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes) {
    if (m_.pack().native_bf16_kernel())
        throw std::runtime_error("mistral5 native official prompt does not quantize MXFP8 activations");
    if (m.is_exl3()) {
        if (!x) throw std::runtime_error("mistral5 prompt exl3_dense: null activation");
        if (prompt_exl3_long_chunk(rows) && !prompt_exl3_use_gemm_path() && exl3_act_ &&
            (size_t) rows * (size_t) m.K <= exl3_act_u16_) {
            bk::exl3_f32_to_f16(x, exl3_act_, (int64_t) rows * m.K, st);
            mx8_exl3_buf(m, exl3_act_, rows, y, m.rows, dq_, dq_bytes_, st);
            return;
        }
        const int strip = std::max(1, (int) (exl3_act_u16_ / (size_t) m.K));
        // Only this entry owns the entire dq_ and product banks. The
        // preceding expert scatter is ordered before us on the prompt
        // stream. Neither cast nor GEMM uses either bank as workspace.
        namespace pc = bk::exl3_core;
        const bool multi = m.exl3_n > 1;
        auto* bank = multi ? reinterpret_cast<uint16_t*>(exl3_gemm_prod_) : dq_;
        const size_t bytes = multi ? exl3_prod_bytes_ : dq_bytes_;
        const bool planned = products.active(rows, st) && rows <= rows_ && (multi ? rows <= strip : rows > strip) &&
            pc::prompt_projection(m.K, m.rows, m.exl3_n, m.exl3, bank, bytes, dq_bytes_) &&
            pc::separate(bank, bytes, x, size_t(rows) * m.K * sizeof(float)) &&
            pc::separate(bank, bytes, y, size_t(rows) * m.rows * sizeof(float)) &&
            pc::separate(bank, bytes, exl3_act_, exl3_act_u16_ * 2);
        for (int r0 = 0; r0 < rows; r0 += strip) {
            const int sr = std::min(strip, rows - r0);
            bk::exl3_f32_to_f16(x + (size_t) r0 * m.K, exl3_act_, (int64_t) sr * m.K, st);
            auto* dst = y + (size_t) r0 * m.rows;
            if (planned && multi) {
                pc::prompt_dequant(m.exl3, m.exl3_n, bank, st);
                if (timing) ++timing->dense_dequants;
                ++products.stats.batch;
                products.stats.slices += m.exl3_n;
                size_t col = 0;
                for (int i = 0; i < m.exl3_n; ++i) {
                    const int width = m.exl3[i].n_out;
                    gemm_xf16(bank + col * m.K, width, m.K, exl3_act_, sr, dst + col, m.rows, false, st);
                    ++products.stats.gemms;
                    col += width;
                }
            } else if (planned && r0) {
                // The first strip populated dq_ with one complete eh matrix.
                gemm_xf16(dq_, m.rows, m.K, exl3_act_, sr, dst, m.rows, false, st);
                ++products.stats.gemms;
                ++products.stats.reused;
            } else {
                mx8_exl3_buf(m, exl3_act_, sr, dst, m.rows, dq_, dq_bytes_, st);
            }
        }
        return;
    }
    if (!planes) planes = y == w_->upd ? out_act_ : act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st) {
    if (m_.pack().native_bf16_kernel())
        throw std::runtime_error("mistral5 native official prompt GDP stays on restored BF16 projections");
    if (g.in.is_exl3()) {
        const float* xf = reinterpret_cast<const float*>(xa);
        mx8(g.in, xf, rows, proj, st);
        bk::f32_to_bf16_bulk(xf, exl3_act_, (int64_t) rows * g.ab.K, st);
        gemm_xb(g.ab.w, g.ab.rows, g.ab.K, exl3_act_, rows, ab, ld, false, st);
        return;
    }
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

// Run the same synthetic hot-expert check used by the GPU test once
// per prompt path, before enabling the new default. No persistent receipt,
// model data, or device allocation. Only the uniform GEMM banks are used.
// A numeric mismatch keeps the legacy tile and strip-based FFN paths.
bool PromptPath::verify_exl3_pipeline(cudaStream_t st, bool* use_swizzle) {
    const auto& g = m_.geo();
    const auto mode = bk::exl3_core::requested();
    // Never let the other kernel's 321-row result authorize this one.
    // If the new specialization cannot opt in, verify the original instead.
    const bool swizzle = mode.swizzle && bk::exl3_core::select(
        mode, bk::exl3_core::current_sm(), !g.exl3_v8, cpu::exl3_k2(g.ex_gu_type),
        cpu::exl3_k2(g.ex_d_type), g.n_latent, g.n_ff_exp, g.clamp).swizzle &&
        (swizzle_verified_.has_value() || bk::exl3_tile::swizzled_ready());
    if (use_swizzle) *use_swizzle = swizzle;
    auto& verified = swizzle ? swizzle_verified_ : pipeline_verified_;
    if (verified.has_value()) return *verified;
    if (!prompt_exl3_tile_supported(g, g.ex_gu_type, g.ex_d_type) || !exl3_gemm_act_ ||
        !exl3_gemm_prod_ || !exl3_up_f16_ || !exl3_gemm_ptr_ || (!swizzle && !bk::exl3_tile::pipeline_ready()))
        return false;

    constexpr int n = 321, d = 768, f = 4096, type = 166;
    const size_t down = cpu::exl3_matrix_bytes(type, d, f), vec = 2 * down;
    std::vector<uint16_t> data(cpu::exl3_gateless_blob_bytes(type, type, d, f) / 2);
    uint32_t seed = 23;
    for (size_t i = 0; i < vec / 2; ++i) {
        seed = seed * 1664525u + 1013904223u;
        data[i] = uint16_t(seed >> 16);
    }
    for (size_t i = vec / 2; i < data.size(); ++i)
        data[i] = bk::f16_from_f32((i % 5 ? 1.f : -1.f) * (0.09375f + (i % 13) / 256.f));
    const size_t input = data.size();
    data.resize(input + n * d);
    for (int i = 0; i < n * d; ++i) data[input + i] = bk::f16_from_f32((i % 127 - 63) / 128.f);
    // Gather and scatter in reverse order. The reference uses identity order.
    int32_t reverse[n];
    for (int i = 0; i < n; ++i) reverse[i] = n - 1 - i;
    auto* blob = exl3_gemm_act_;
    auto* x = blob + input;
    auto* hidden = x + n * d;
    auto* ids = reinterpret_cast<int32_t*>(hidden + n * f);
    if (data.size() + n * f + 2 * n > (size_t) kExl3PromptDq * kExl3PromptGemmTile * f)
        throw std::runtime_error("mistral5: EXL3 check exceeds scratch");
    auto check = [](cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error("mistral5: EXL3 verification transfer");
    };
    check(cudaMemcpyAsync(blob, data.data(), data.size() * 2, cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(ids, reverse, sizeof(reverse), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(exl3_gemm_ptr_, &blob, sizeof(blob), cudaMemcpyHostToDevice, st));
    std::vector<float> got(n * d), ref(n * d);
    auto* out = exl3_gemm_prod_;
    check(cudaMemsetAsync(out, 0xff, got.size() * sizeof(float), st));
    bk::exl3_tile::Schedule schedule;
    schedule.add(0, 0, n);
    const bk::exl3_tile::Product product{exl3_gemm_ptr_, nullptr, ids, ids, x, hidden, out, down, vec, 16.f};
    const auto project = swizzle ? bk::exl3_tile::swizzled_project : bk::exl3_tile::pipeline_project;
    project(product, schedule, true, st);
    project(product, schedule, false, st);
    check(cudaMemcpyAsync(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, st));

    auto* scales = blob + vec / 2;
    bk::exl3_dequant_slice_f16(type, d, f, blob, scales, scales + d, exl3_up_f16_, st);
    gemm_xf16(exl3_up_f16_, f, d, x, n, out, f, false, st);
    expert_half(out, nullptr, hidden, n, f, 16.f, st);
    scales += d + f;
    bk::exl3_dequant_slice_f16(type, f, d, blob + down / 2, scales, scales + f, exl3_up_f16_, st);
    gemm_xf16(exl3_up_f16_, d, f, hidden, n, out, d, false, st);
    check(cudaMemcpyAsync(ref.data(), out, ref.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    double error = 0, energy = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double delta = double(got[i]) - ref[i];
        error += delta * delta;
        energy += double(ref[i]) * ref[i];
    }
    verified = energy > 0 && std::isfinite(energy) && error <= 4e-6 * energy;
    if (!*verified)
        basalt::log::warn("basalt mistral5", "EXL3 pipeline relative L2 check failed, using tile");
    return *verified;
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    if (m_.pack().native_bf16_kernel())
        throw std::runtime_error("mistral5 native official prompt MLP stays on restored BF16 projections");
    if (up.is_exl3() || down.is_exl3()) {
        // Both dense and shared prompt FFNs run on the prompt stream.
        // EXL3 cannot take scan_beside: the last expert scatter and combine
        // precede this call. Leave Work (especially lat/ffh and routed) alone.
        const bool fuse = products.active(rows, st) && rows <= rows_ && up.exl3_n == 1 && down.exl3_n == 1 &&
            up.K == 3072 && down.rows == 3072 && (up.rows == 4096 || up.rows == 12288) && up.rows == down.K &&
            up.exl3[0].n_out == up.rows && down.exl3[0].n_out == down.rows &&
            cpu::exl3_supported(up.exl3[0].type) && cpu::exl3_supported(down.exl3[0].type);
        auto activate = [&](float* src, uint16_t* dst, int nr) {
            const int64_t n = (int64_t) nr * up.rows;
            if (fuse && bk::exl3_core::separate(src, n * sizeof(float), dst, n * sizeof(uint16_t))) {
                exl3_prompt_relu2_half(src, dst, n, m_.geo().clamp, st);
                ++products.stats.activated;
            } else {
                relu2(src, src, n, m_.geo().clamp, st);
                bk::exl3_f32_to_f16(src, dst, (int64_t) nr * down.K, st);
            }
        };
        const auto plan = prompt_exl3_ffn(m_.geo(), rows_, rows, up.K, up.rows, down.rows);
        if (plan && up.is_exl3() && down.is_exl3() && up.rows == down.K &&
            exl3_prefill_hid_ && exl3_gemm_prod_ && exl3_act_ && (size_t) rows * up.K <= exl3_act_u16_ &&
            prompt_exl3_batch_policy(std::getenv("KESTREL_EXL3_PREFILL"), prompt_exl3_use_grouped_gemm()).pipeline &&
            verify_exl3_pipeline(st)) {
            auto* weights = reinterpret_cast<uint16_t*>(exl3_gemm_prod_);
            auto* hidden = reinterpret_cast<float*>(exl3_prefill_hid_);
            auto* activated = exl3_prefill_hid_ + plan.hidden_offset;
            bk::exl3_f32_to_f16(w_->xf, exl3_act_, (int64_t) rows * up.K, st);
            mx8_exl3_buf(up, exl3_act_, rows, hidden, up.rows, weights, plan.weight_bytes, st);
            activate(hidden, activated, rows);
            mx8_exl3_buf(down, activated, rows, y, down.rows, weights, plan.weight_bytes, st);
            return;
        }
        const size_t half_bytes = dq_bytes_ / 2;
        const int strip = std::max(1, (int) (half_bytes / ((size_t) up.rows * sizeof(float))));
        float* h_f32 = reinterpret_cast<float*>(dq_) + (half_bytes / sizeof(float));
        for (int r0 = 0; r0 < rows; r0 += strip) {
            const int sr = std::min(strip, rows - r0);
            if (up.is_exl3()) {
                bk::exl3_f32_to_f16(w_->xf + (size_t) r0 * up.K, exl3_act_, (int64_t) sr * up.K, st);
                mx8_exl3_buf(up, exl3_act_, sr, h_f32, up.rows, dq_, half_bytes, st);
            } else {
                mx::quantize_tokens(w_->xf + (size_t) r0 * up.K, sr, up.K, up.K, eb_.xq_h, st);
                mx8_planes(up, eb_.xq_h, sr, h_f32, st);
            }
            float* y_dst = y + (size_t) r0 * down.rows;
            if (down.is_exl3()) {
                activate(h_f32, dq_, sr);
                const size_t h16_u16 = ((size_t) sr * (size_t) down.K + 127) & ~size_t(127);
                mx8_exl3_buf(down, dq_, sr, y_dst, down.rows, dq_ + h16_u16, dq_bytes_ - h16_u16 * 2, st);
            } else {
                relu2(h_f32, h_f32, (int64_t) sr * up.rows, m_.geo().clamp, st);
                mx::quantize_tokens(h_f32, sr, down.K, down.K, eb_.xq_h, st);
                mx8_planes(down, eb_.xq_h, sr, y_dst, st);
            }
        }
        return;
    }
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 down weight did not fit dense_paired");
        mx::dense_paired(dd, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::gemm_xf16(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                           bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16F, (int) K,
                                          x, CUDA_R_16F, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt exl3: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    uint16_t* dst = bf16_wide_ ? bf16_wide_ : act_;
    if (!dst) throw std::runtime_error("mistral5 prompt bf16: missing activation scratch");
    bk::f32_to_bf16_bulk(x, dst, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, dst, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st) {
    namespace wg = basalt::kernels::wgemm;
    if (!accumulate && native_prompt_uses_small_bf16_gemm(m_.pack().native_mode, rows) && wg_partial_ && wg_tickets_ &&
        K > 0 && K % wg::k_chunk(wg::Format::Bf16) == 0 && w && x && y && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0)) {
        wg::Call c;
        c.fmt = wg::Format::Bf16;
        c.K = K;
        c.n = 1;
        c.epi = wg::Epilogue::Store;
        c.m[0].w = reinterpret_cast<const uint8_t*>(w);
        c.m[0].rows = n_out;
        c.m[0].y = y;
        c.m[0].ld_y = ld_y;
        wg::Workspace ws;
        ws.partial = wg_partial_;
        ws.tickets = wg_tickets_;
        ws.partial_floats = wg_partial_floats_;
        ws.tickets_n = wg_tickets_n_;
        wg::gemm(c, x, rows, ws, st);
        return;
    }
    const cublasHandle_t h = (cublasHandle_t) blas_;
    // after the stream, which resets a handle to the default pool this model's start shrinks (blas_own_workspaces)
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const uint16_t* x_hi, const uint16_t* x_lo, int rows, const uint16_t* router, const float* bias,
                       const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw,
                       float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        std::string err;
        if (!issue(0, rows, st, err)) throw std::runtime_error(err);
        first_pending_ = false;
    }
    gemm_xb(lat_down, g.n_latent, E, x_hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, x_hi, rows, rlog, g.n_expert, false, st);
    gemm_xb(router, g.n_expert, E, x_lo, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors,
                     const float* rw) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    if (rw) {
        cudaMemsetAsync(out, 0, (size_t) rows * (size_t) LT * sizeof(float), st);
        dn.dst_tok = b.tok;
        dn.dst_weights = rw;
    }
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::exl3_products(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    const int n = g.n_expert, d = g.n_latent, f = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, n, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
    mark(PrefillStage::Sort);
    std::vector<int32_t> bounds((size_t) (n + 1));
    if (cudaMemcpyAsync(bounds.data(), eb_.bounds, bounds.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        throw std::runtime_error("mistral5: EXL3 v8 prompt bounds");
    mark(PrefillStage::Bounds);
    std::map<std::pair<int, int>, std::vector<int>> groups;
    for (int e = 0; e < n; ++e)
        if (bounds[(size_t) e] != bounds[(size_t) e + 1]) groups[{layer.gu_type_of(e), layer.d_type_of(e)}].push_back(e);
    const auto h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const size_t matrix = (size_t) d * f;
    auto* act = dq_ + 2 * kDq * matrix;
    auto* product = reinterpret_cast<float*>(act + (size_t) kTile * std::max(d, f));
    auto gemm = [&](const uint16_t* w, int m, int k, int count) {
        const float one = 1.f, zero = 0.f;
        if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, count, k, &one, w, CUDA_R_16F, k, act, CUDA_R_16F, k,
                         &zero, product, CUDA_R_32F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("mistral5: EXL3 v8 prompt GEMM");
    };
    mark(PrefillStage::Plan);
    for (const auto& [types, experts] : groups) {
        const auto [u, v] = types;
        const size_t down = cpu::exl3_matrix_bytes(u, d, f), vec = down + cpu::exl3_matrix_bytes(v, f, d);
        for (int i = 0; i < (int) experts.size(); ) {
            int count = std::min(kDq, (int) experts.size() - i);
            if (timing) count = timing->gemm_group(bounds.data(), experts.data() + i, count);
            const void* blobs[kDq];
            uint16_t *up[kDq], *dn[kDq];
            for (int j = 0; j < count; ++j) {
                const size_t at = (size_t) l * n + (size_t) experts[(size_t) (i + j)];
                if (at >= staged_blobs_.size() || !staged_blobs_[at])
                    throw std::runtime_error("mistral5: EXL3 v8 prompt expert blob is missing");
                blobs[j] = staged_blobs_[at];
                up[j] = dq_ + (size_t) j * matrix;
                dn[j] = up[j] + (size_t) kDq * matrix;
            }
            bk::exl3_dequant_mat_f16_multi(u, d, f, 0, vec, vec + 2 * (size_t) d, blobs, up, count, st);
            const size_t suh = vec + 2 * (size_t) (d + f);
            bk::exl3_dequant_mat_f16_multi(v, f, d, down, suh, suh + 2 * (size_t) f, blobs, dn, count, st);
            mark(PrefillStage::Dequant);
            for (int j = 0; j < count; ++j) {
                const int e = experts[(size_t) (i + j)];
                for (int t = bounds[(size_t) e]; t < bounds[(size_t) e + 1]; t += kTile) {
                    const int nr = std::min(kTile, bounds[(size_t) e + 1] - t);
                    expert_half(lat, eb_.tok + t, act, nr, d, 0.f, st);
                    mark(PrefillStage::Gather);
                    gemm(up[j], f, d, nr);
                    mark(PrefillStage::Up);
                    expert_half(product, nullptr, act, nr, f, g.clamp, st);
                    mark(PrefillStage::Activation);
                    if (timing) timing->gemm_rows += nr;
                    gemm(dn[j], d, f, nr);
                    mark(PrefillStage::Down);
                    expert_scatter(product, eb_.dst + t, out, nr, d, st);
                    mark(PrefillStage::Scatter);
                }
            }
            if (timing) timing->end_group();
            i += count;
        }
    }
}

void PromptPath::exl3_uniform_prompt(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const bool measure = timing && timing->measuring();
    // These older all-expert kernels have no host plan. Read the bounds
    // only under stage timing, before starting the indivisible interval.
    auto time_whole = [&](ExpertPath path) {
        if (!measure) return;
        if (cudaMemcpyAsync(exl3_bounds_h_, eb_.bounds, (size_t) (g.n_expert + 1) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess)
            throw std::runtime_error("mistral5: EXL3 timing bounds");
        mark(PrefillStage::Bounds);
        ExpertCounts counts{};
        for (int e = 0; e < g.n_expert; ++e) {
            const int n = exl3_bounds_h_[e + 1] - exl3_bounds_h_[e];
            counts[expert_bin(n)] += n;
        }
        timing->begin_group(path, counts);
    };
    bk::Exl3MidObserver mid;
    if (measure) {
        mid = {this, [](void* ctx, bool done) {
            static_cast<PromptPath*>(ctx)->mark(done ? PrefillStage::SmallActivation : PrefillStage::Small);
        }};
    }
    if (prompt_exl3_short_chunk(rows)) {
        const bk::NativeExpertLayout L = expert_layout_for(g);
        const int k = g.n_used, slice = exl3_slice_rows(g), LT = g.n_latent, NE = g.n_expert;
        const unsigned long long* tab = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
        for (int r0 = 0; r0 < rows; r0 += slice) {
            const int nr = std::min(slice, rows - r0);
            const int pairs = nr * k;
            bk::moe_sort(ids + (size_t) r0 * k, nr, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
            mark(PrefillStage::Sort);
            time_whole(ExpertPath::Small);
            bk::native_expert_grouped(L, tab, eb_.bounds, exl3_ng_, eb_.dst, eb_.tok, NE, pairs, lat + (size_t) r0 * LT,
                                      exl3_scr_, out + (size_t) r0 * k * LT, st, 0, mid);
            if (timing) timing->small_rows += pairs;
            mark(PrefillStage::Small);
            if (measure) timing->end_group();
        }
        return;
    }
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp, k = g.n_used;
    const int pairs = rows * k;
    if (rows > rows_ || pairs > rows_ * k)
        throw std::runtime_error("mistral5: uniform EXL3 prompt chunk exceeds the open buffers");
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    bk::moe_sort(ids, rows, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
    mark(PrefillStage::Sort);

    if (!prompt_exl3_use_gemm_path()) {
        if (!exl3_prefill_tiles_ || !exl3_meta_ || !exl3_prefill_hid_ || !up_ptrs_)
            throw std::runtime_error("mistral5: uniform EXL3 fused prefill scratch is missing");
        const size_t blob_bytes = layer.has_per_expert() ? (size_t) layer.blob_size(0) : (size_t) layer.blob_bytes;
        const size_t vec = (blob_bytes ? blob_bytes : (size_t) g.ex_blob_bytes) - cpu::exl3_gateless_vec_bytes(LT, F);
        const size_t up_bytes = cpu::exl3_matrix_bytes(layer.gu_type, LT, F);
        const unsigned long long* tab = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
        time_whole(ExpertPath::Fused);
        bk::exl3_prefill_plan(eb_.bounds, NE, exl3_prefill_tiles_, &exl3_meta_->ntiles, exl3_prefill_max_tiles_, st);
        // Split the old fused interval only when measuring. The actual
        // launcher selects which output boundary to report.
        struct OutputMark {
            PromptPath* path;
            bool separate;
        } output{this, false};
        bk::Exl3PrefillTiming probe;
        if (measure) {
            probe.fused = &exl3_meta_->activation.fused;
            if (!timing->fused_rows && !timing->fused2_rows &&
                cudaMemsetAsync(probe.fused, 0, sizeof(*probe.fused), st) != cudaSuccess)
                throw std::runtime_error("mistral5: reset EXL3 fused activation timing");
            probe.context = &output;
            probe.before_output = [](void* ctx) {
                auto& mark = *static_cast<OutputMark*>(ctx);
                mark.separate = true;
                mark.path->mark(PrefillStage::Fused);
            };
            mark(PrefillStage::Fused);
        }
        bk::exl3_prefill_moe_timed(layer.gu_type, LT, F, 0, vec, vec + 2 * (size_t) LT, tab, exl3_prefill_tiles_,
                                   &exl3_meta_->ntiles, exl3_prefill_max_tiles_, pairs, lat, nullptr,
                                   eb_.tok, nullptr, LT, nullptr, exl3_prefill_hid_, F, g.clamp, st, probe);
        if (measure) {
            if (output.separate) timing->fused2_rows += pairs;
            else timing->fused_rows += pairs;
            mark(output.separate ? PrefillStage::Fused2Output : PrefillStage::FusedUp);
        }
        bk::exl3_prefill_moe(layer.d_type, F, LT, up_bytes, vec + 2 * (size_t) (LT + F),
                             vec + 2 * (size_t) (LT + F) + 2 * (size_t) F, tab, exl3_prefill_tiles_,
                             &exl3_meta_->ntiles, exl3_prefill_max_tiles_, pairs, nullptr, exl3_prefill_hid_, nullptr,
                             eb_.dst, F, out, nullptr, LT, 0.f, st);
        mark(PrefillStage::Fused);
        if (measure) timing->end_group();
        return;
    }

    if (!exl3_up_f16_ || !exl3_dn_f16_ || !exl3_gemm_act_ || !exl3_gemm_prod_ || !exl3_bounds_h_ || !exl3_fuse_e_ ||
        !exl3_fuse_e_h_ || !exl3_gemm_ptr_ || !exl3_gemm_ptr_h_ || !exl3_fuse_ptr_ || !exl3_fuse_start_ || !exl3_fuse_ng_ ||
        !exl3_fuse_tok_ || !exl3_fuse_dst_)
        throw std::runtime_error("mistral5: uniform EXL3 prompt GEMM scratch is missing");
    if (up_h_.size() < (size_t) (l + 1) * (size_t) NE)
        throw std::runtime_error("mistral5: uniform EXL3 prompt host expert table is missing");
    // Bounds decide the GEMM widths. Token and destination ids stay on the device.
    if (cudaMemcpyAsync(exl3_bounds_h_, eb_.bounds, (size_t) (NE + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st) !=
            cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        throw std::runtime_error("mistral5: uniform EXL3 prompt bounds");
    mark(PrefillStage::Bounds);
    const char* unfit = nullptr;
    if (!prompt_exl3_uniform_fits(g, rows, exl3_bounds_h_, unfit))
        throw std::runtime_error(unfit ? unfit : "mistral5: uniform EXL3 prompt plan exceeds its buffers");

    std::vector<int> fused, gemm;
    prompt_exl3_split(exl3_bounds_h_, NE, fused, gemm);
    const auto grouped = prompt_exl3_use_grouped_gemm();
    auto policy = prompt_exl3_batch_policy(std::getenv("KESTREL_EXL3_PREFILL"), grouped);
    const bool strided = policy.strided;
    if (strided) prompt_exl3_order_by_rows(exl3_bounds_h_, gemm);

    const auto h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const size_t matrix = (size_t) LT * (size_t) F;
    const int tile = kExl3PromptGemmTile;
    const int batch = kExl3PromptDq;
    const int wave_cap = prompt_exl3_wave_rows(batch, tile);
    const int gu = layer.gu_type, dn_type = layer.d_type;
    const size_t up_bytes = cpu::exl3_matrix_bytes(gu, LT, F);
    const size_t blob_bytes = layer.has_per_expert() ? (size_t) layer.blob_size(0) : (size_t) layer.blob_bytes;
    const size_t vec = (blob_bytes ? blob_bytes : (size_t) g.ex_blob_bytes) - cpu::exl3_gateless_vec_bytes(LT, F);
    const size_t suh_u = vec, svh_u = vec + 2 * (size_t) LT;
    const size_t suh_d = vec + 2 * (size_t) (LT + F), svh_d = suh_d + 2 * (size_t) F;

    auto gemm_one = [&](const uint16_t* w, int m, int kdim, const uint16_t* x, int n, float* y) {
        const float one = 1.f, zero = 0.f;
        if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, kdim, &one, w, CUDA_R_16F, kdim, x, CUDA_R_16F, kdim, &zero, y,
                         CUDA_R_32F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("mistral5: uniform EXL3 prompt GEMM");
    };
    Exl3TilePlan tiles;
    bool pipeline = false, swizzle = false;
    if (policy.tile && !gemm.empty() && prompt_exl3_tile_supported(g, gu, dn_type) &&
        rows <= wave_cap && up_ptrs_ && exl3_prefill_hid_ && bk::exl3_tile::ready()) {
        pipeline = policy.pipeline && verify_exl3_pipeline(st, &swizzle);
        for (int e : gemm) {
            const auto* blob = prompt_exl3_host_blob(up_h_, l, e, NE);
            if (reinterpret_cast<uintptr_t>(blob) % 16) pipeline = false;
            if (!blob)
                throw std::runtime_error("mistral5: uniform EXL3 prompt expert blob is missing");
        }
        tiles = prompt_exl3_tiles(exl3_bounds_h_, gemm, pipeline, measure, policy.mixed);
        if (timing && pipeline && tiles.rows) ++timing->pipeline_layers;
    }
    // Preserve legacy scalar/grouped fallback on unsupported or unverified layers.
    if (policy.mixed && !pipeline) policy = prompt_exl3_batch_policy("tile", grouped);
    bk::exl3_tile::UpTiming* up_time = nullptr;
    if (tiles.rows && timing && timing->measuring()) {
        up_time = &exl3_meta_->activation.tile;
        // Accumulate across layers and chunks of this pass on the prompt stream.
        if (!timing->tile_rows && cudaMemsetAsync(up_time, 0, sizeof(*up_time), st) != cudaSuccess)
            throw std::runtime_error("mistral5: reset EXL3 activation timing");
    }
    mark(PrefillStage::Plan);
    if (tiles.rows) {
        // Cast each token once. Both products finish before cuBLAS reuses
        // the activation scratch. Hidden rows use the sorted pair index.
        bk::exl3_f32_to_f16(lat, exl3_gemm_act_, (int64_t) rows * LT, st);
        mark(PrefillStage::Gather);
        bk::exl3_tile::Product product{up_ptrs_ + (size_t) l * NE, eb_.bounds, eb_.tok, eb_.dst,
                                            exl3_gemm_act_, exl3_prefill_hid_, out, up_bytes, vec, g.clamp, up_time};
        for (int b = 0; b < kExpertBins; ++b) {
            const auto& group = tiles.groups[b];
            if (!group.pairs) continue;
            if (measure) {
                ExpertCounts counts{};
                counts[b] = group.pairs;
                timing->begin_group(pipeline ? ExpertPath::Pipeline : ExpertPath::Tile, counts);
                if (!pipeline) {  // legacy tiles only span bins 1..3
                    product.min_rows = kExpertLimits[b - 1] + 1;
                    product.max_rows = kExpertLimits[b];
                }
            }
            auto project = [&](bool up) {
                if (pipeline && swizzle) bk::exl3_tile::swizzled_project(product, group.schedule, up, st);
                else if (pipeline) bk::exl3_tile::pipeline_project(product, group.schedule, up, st);
                else bk::exl3_tile::project(product, NE, up, tiles.small && product.min_rows <= 128,
                                            tiles.large && product.max_rows > 128, st);
            };
            project(true);
            mark(PrefillStage::TileUp);
            project(false);
            mark(PrefillStage::TileDown);
            if (pipeline && swizzle) {
                static thread_local bool reported = false;
                if (!reported) basalt::log::info("basalt", "EXL3 core pipeline enqueued (packed-scale up/down)");
                reported = true;
            }
            if (measure) timing->end_group();
        }
        if (timing) {
            timing->tile_experts += tiles.small + tiles.large;
            timing->tile_rows += tiles.rows;
        }
    }
    for (int i = 0; i < (int) gemm.size(); ) {
        int count = std::min(batch, (int) gemm.size() - i);
        if (measure) count = timing->gemm_group(exl3_bounds_h_, gemm.data() + i, count);
        const int wave_rows = tile;
        const void* blobs[kExl3PromptDq];
        uint16_t *up[kExl3PromptDq], *down[kExl3PromptDq];
        for (int j = 0; j < count; ++j) {
            const int e = gemm[(size_t) (i + j)];
            const void* blob = prompt_exl3_host_blob(up_h_, l, e, NE);
            if (!blob) throw std::runtime_error("mistral5: uniform EXL3 prompt expert blob is missing");
            blobs[j] = blob;
            up[j] = exl3_up_f16_ + (size_t) j * matrix;
            down[j] = exl3_dn_f16_ + (size_t) j * matrix;
        }
        auto dequant_down = [&] {
            bk::exl3_dequant_mat_f16_multi(dn_type, F, LT, up_bytes, suh_d, svh_d, blobs, down, count, st, strided);
        };
        bk::exl3_dequant_mat_f16_multi(gu, LT, F, 0, suh_u, svh_u, blobs, up, count, st, strided);
        // Keep the activated wave hot between up and down. The two
        // weight banks are disjoint, including on the final short batch.
        if (!strided) dequant_down();
        mark(PrefillStage::Dequant);

        for (int skip = 0; ; skip += wave_rows) {
            const auto plan = prompt_exl3_gemm_wave(exl3_bounds_h_, gemm.data() + i, count, skip, strided, wave_rows);
            const int live = plan.live, packed = plan.packed, pitch = plan.pitch;
            if (!live) break;
            if (!prompt_exl3_wave_fits(plan, count, pairs, wave_cap, wave_rows))
                throw std::runtime_error("mistral5: uniform EXL3 prompt GEMM wave exceeds its buffers");
            const auto& wave = plan.wave;
            const auto& nr_of = wave.rows;
            const auto& tok_of = wave.start;
            const auto& pack_of = plan.offset;
            if (pitch) {
                expert_wave_gather(lat, eb_.tok, exl3_gemm_act_, wave, live, pitch, LT, st);
            } else {
                for (int j = 0; j < count; ++j) {
                    if (nr_of[j] <= 0) continue;
                    expert_half(lat, eb_.tok + tok_of[j], exl3_gemm_act_ + (size_t) pack_of[j] * LT, nr_of[j], LT, 0.f, st);
                }
            }
            mark(PrefillStage::Gather);

            auto run_group = [&](bool up_proj) {
                const int m = up_proj ? F : LT;
                const int kdim = up_proj ? LT : F;
                if (pitch) {
                    // All strides are in elements. The activation overwrites the
                    // packed inputs, so the down stride uses F instead of LT.
                    const float one = 1.f, zero = 0.f;
                    const uint16_t* w = up_proj ? up[0] : down[0];
                    const auto status = cublasGemmStridedBatchedEx(
                            h, CUBLAS_OP_T, CUBLAS_OP_N, m, pitch, kdim, &one, w, CUDA_R_16F, kdim, (long long) matrix,
                            exl3_gemm_act_, CUDA_R_16F, kdim, (long long) pitch * kdim, &zero,
                            exl3_gemm_prod_, CUDA_R_32F, m, (long long) pitch * m, live,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    if (status == CUBLAS_STATUS_SUCCESS) {
                        if (timing) ++timing->strided_gemms;
                        return;
                    }
                    if (status != CUBLAS_STATUS_NOT_SUPPORTED)
                        throw std::runtime_error("mistral5: uniform EXL3 strided prompt GEMM");
                    // The gathered layout is padded. Compute every row, including
                    // the zeros consumed by the activation and down projection.
                    for (int j = 0; j < live; ++j)
                        gemm_one(w + j * matrix, m, kdim, exl3_gemm_act_ + (size_t) pack_of[j] * kdim,
                                 pitch, exl3_gemm_prod_ + (size_t) pack_of[j] * m);
                    return;
                }
                auto individual = [&] {
                    for (int j = 0; j < count; ++j) {
                        if (nr_of[j] <= 0) continue;
                        const uint16_t* w = up_proj ? up[j] : down[j];
                        const uint16_t* x = exl3_gemm_act_ + (size_t) pack_of[j] * (size_t) kdim;
                        float* y = exl3_gemm_prod_ + (size_t) pack_of[j] * (size_t) m;
                        gemm_one(w, m, kdim, x, nr_of[j], y);
                    }
                };
                if (live == 1 || !policy.grouped || !basalt::platform::cublas_gemm_grouped_batched_ex_available())
                    return individual();
                cublasOperation_t transa[kExl3PromptDq], transb[kExl3PromptDq];
                int m_a[kExl3PromptDq], n_a[kExl3PromptDq], k_a[kExl3PromptDq];
                int lda[kExl3PromptDq], ldb[kExl3PromptDq], ldc[kExl3PromptDq], gsz[kExl3PromptDq];
                float alpha[kExl3PromptDq], beta[kExl3PromptDq];
                int g = 0;
                const int slot = exl3_ptr_slot_ & 1;
                exl3_ptr_slot_ ^= 1;
                if (exl3_ptr_ev_[slot] && cudaEventSynchronize(exl3_ptr_ev_[slot]) != cudaSuccess)
                    throw std::runtime_error("mistral5: uniform EXL3 prompt GEMM pointer wait");
                void** ptr_h = exl3_gemm_ptr_h_ + (size_t) slot * 3 * (size_t) batch;
                for (int j = 0; j < count; ++j) {
                    if (nr_of[j] <= 0) continue;
                    transa[g] = CUBLAS_OP_T;
                    transb[g] = CUBLAS_OP_N;
                    m_a[g] = m;
                    n_a[g] = nr_of[j];
                    k_a[g] = kdim;
                    lda[g] = kdim;
                    ldb[g] = kdim;
                    ldc[g] = m;
                    gsz[g] = 1;
                    alpha[g] = 1.f;
                    beta[g] = 0.f;
                    ptr_h[g] = up_proj ? (void*) up[j] : (void*) down[j];
                    ptr_h[live + g] = exl3_gemm_act_ + (size_t) pack_of[j] * (size_t) kdim;
                    ptr_h[2 * live + g] = exl3_gemm_prod_ + (size_t) pack_of[j] * (size_t) m;
                    ++g;
                }
                if (cudaMemcpyAsync(exl3_gemm_ptr_, ptr_h, (size_t) 3 * (size_t) live * sizeof(void*),
                                    cudaMemcpyHostToDevice, st) != cudaSuccess ||
                    cudaEventRecord(exl3_ptr_ev_[slot], st) != cudaSuccess)
                    throw std::runtime_error("mistral5: uniform EXL3 prompt GEMM pointers");
                if (timing) ++timing->grouped_attempts;
                const auto status = cublasGemmGroupedBatchedEx(
                    h, transa, transb, m_a, n_a, k_a, alpha, exl3_gemm_ptr_, CUDA_R_16F, lda, exl3_gemm_ptr_ + live,
                    CUDA_R_16F, ldb, beta, exl3_gemm_ptr_ + 2 * live, CUDA_R_32F, ldc, live, gsz, CUBLAS_COMPUTE_32F);
                if (status == CUBLAS_STATUS_NOT_SUPPORTED) return individual();
                if (status != CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("mistral5: uniform EXL3 grouped prompt GEMM");
                if (timing) ++timing->grouped_gemms;
            };

            run_group(true);
            mark(PrefillStage::Up);
            if (pitch && policy.vector_activation) {
                expert_wave_activation(exl3_gemm_prod_, exl3_gemm_act_, packed, F, g.clamp, st);
                if (timing) ++timing->vector_activations;
            } else
                expert_half(exl3_gemm_prod_, nullptr, exl3_gemm_act_, packed, F, g.clamp, st);
            mark(PrefillStage::Activation);
            if (timing) {
                timing->gemm_rows += packed;
                for (int j = 0; j < live; ++j)
                    if (pitch) timing->padding_rows += pitch - nr_of[j];
            }
            if (strided && skip == 0) {
                // Reconstruct once per batch, including multi-tile batches.
                dequant_down();
                mark(PrefillStage::Dequant);
            }
            run_group(false);
            mark(PrefillStage::Down);
            if (pitch) {
                expert_wave_scatter(exl3_gemm_prod_, eb_.dst, out, wave, live, pitch, LT, st);
            } else {
                for (int j = 0; j < count; ++j) {
                    if (nr_of[j] <= 0) continue;
                    expert_scatter(exl3_gemm_prod_ + (size_t) pack_of[j] * LT, eb_.dst + tok_of[j], out, nr_of[j], LT, st);
                }
            }
            mark(PrefillStage::Scatter);
        }
        if (measure) timing->end_group();
        i += count;
    }

    if (!fused.empty()) {
        std::vector<unsigned long long> ptr(fused.size());
        std::vector<int32_t> start(fused.size() + 1);
        int32_t row = 0;
        for (size_t gidx = 0; gidx < fused.size(); ++gidx) {
            const int e = fused[gidx];
            const void* blob = prompt_exl3_host_blob(up_h_, l, e, NE);
            if (!blob) throw std::runtime_error("mistral5: uniform EXL3 prompt expert blob is missing");
            ptr[gidx] = (unsigned long long) blob;
            start[gidx] = row;
            exl3_fuse_e_h_[gidx] = e;
            row += exl3_bounds_h_[e + 1] - exl3_bounds_h_[e];
        }
        if (measure) timing->begin_group(ExpertPath::Small, {row});
        start[fused.size()] = row;
        const int32_t ng = (int32_t) fused.size();
        const int64_t fuse_cap = std::min<int64_t>((int64_t) rows_ * k, (int64_t) kExl3PromptFusedRows * NE);
        if (row < 0 || (int64_t) row > fuse_cap)
            throw std::runtime_error("mistral5: uniform EXL3 prompt fused plan exceeds its buffers");
        if (cudaMemcpyAsync(exl3_fuse_ptr_, ptr.data(), ptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice,
                            st) != cudaSuccess ||
            cudaMemcpyAsync(exl3_fuse_start_, start.data(), start.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st) !=
                cudaSuccess ||
            cudaMemcpyAsync(exl3_fuse_ng_, &ng, sizeof(ng), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(exl3_fuse_e_, exl3_fuse_e_h_, fused.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st) !=
                cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess)
            throw std::runtime_error("mistral5: uniform EXL3 prompt fused plan");
        if (row > 0)
            expert_fuse_compact(eb_.tok, eb_.dst, eb_.bounds, exl3_fuse_e_, exl3_fuse_start_, exl3_fuse_tok_,
                                exl3_fuse_dst_, ng, st);
        const bk::NativeExpertLayout L = expert_layout_for(g);
        bk::native_expert_grouped(L, exl3_fuse_ptr_, exl3_fuse_start_, exl3_fuse_ng_, exl3_fuse_dst_, exl3_fuse_tok_, ng,
                                  row, lat, exl3_scr_, out, st, 0, mid);
        if (timing) timing->small_rows += row;
        mark(PrefillStage::Small);
        if (measure) timing->end_group();
    }
}

void PromptPath::quantize_latent(const float* lat, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    if (cpu::exl3_supported(g.ex_gu_type)) return;
    const int LT = g.n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st, bool lat_ready) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    const bool exl3 = cpu::exl3_supported(g.ex_gu_type);
    const bool exl3_v8 = exl3 && prompt_exl3_v8(m_.pack());
    if (!exl3 && !lat_ready) quantize_latent(lat, rows, st);
    if (!exl3 && staging_ && routed_) return experts_routed(l, lat, ids, rows, out, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l % banks_], 0);
    if (exl3) mark(PrefillStage::Staging);
    if (exl3_v8) {
        exl3_products(l, lat, ids, rows, out, st);
    } else if (exl3) {
        exl3_uniform_prompt(l, lat, ids, rows, out, st);
    } else {
        const bool colmajor_dn = m_.tier() && m_.tier()->fmt(l).sparse_down;
        expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                        reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, ids, rows,
                        (int64_t) rows * g.n_used, out, st, colmajor_dn, m_.tier() && m_.tier()->fmt(l).down_sectors);
    }
    if (l == 0) pass_rows_ += rows;
    if (staging_ && !hold_ && l + 1 == g.n_moe && pass_timed_ && cudaEventRecord(pass_ev_[1], st) == cudaSuccess) timed_rows_ = pass_rows_;
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l % banks_], st);   // only the last chunk releases the layer's staging
        // Let the first sort and products launch before another transfer can block their first use.
        if (l + 1 < g.n_moe) {
            std::string err;
            if (!issue(l + 1, rows, st, err)) throw std::runtime_error(err);
        }
    }
}

bool PromptPath::prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                                    uint32_t*& k_panels, float*& q_panels, cudaStream_t st) {
    k_panels = nullptr;
    q_panels = nullptr;
    const Geometry& g = m_.geo();
    const int n_panel = (rows / 32) * 32;
    if (!began_ || heads != 4 || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k || pos_end > INT32_MAX)
        return false;
    const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256_b(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel);
    const size_t go_bytes =
        (size_t) w_->R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    if (key_aligned + q_bytes > go_bytes) return false;
    // w_->go is dead once idx_prepare finishes, but verify qf does not overlap [w_->go, w_->go + go_bytes).
    const uintptr_t go0 = reinterpret_cast<uintptr_t>(w_->go), go1 = go0 + go_bytes;
    const uintptr_t qf0 = reinterpret_cast<uintptr_t>(qf);
    const uintptr_t qf1 = qf0 + (size_t) rows * (size_t) heads * (size_t) g.idx_dim * 4u;
    if (qf0 < go1 && qf1 > go0) return false;
    k_panels = reinterpret_cast<uint32_t*>(w_->go);
    q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w_->go) + key_aligned);
    if (((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 || ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    idx_panels(c, (int) pos_end, qf, n_panel, k_panels, q_panels, st);
    return true;
}

void PromptPath::experts_fp32(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, LT = g.n_latent, k = g.n_used;
    const int pairs = rows * k;
    if (native_prefill_uses_mxfp8(true, rows))
        throw std::runtime_error("mistral5 native official prompt selected the MXFP8 projection path");
    if (staging_) cudaStreamWaitEvent(st, copied_[l % banks_], 0);
    bk::moe_sort(ids, rows, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
    Work& w = *w_;
    const int32_t n_groups = NE;
    cudaMemcpyAsync(w.ex_ng, &n_groups, sizeof n_groups, cudaMemcpyHostToDevice, st);
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, LT, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    L.colmajor_down = m_.tier() && m_.tier()->fmt(l).sparse_down;
    L.down_sectors = m_.tier() && m_.tier()->fmt(l).down_sectors;
    native_expert_grouped_fp32(L, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE), eb_.bounds,
                               w.ex_ng, eb_.dst, eb_.tok, NE, pairs, lat, w.ex_scr, out, st);
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l % banks_], st);
        if (l + 1 < g.n_moe) {
            std::string err;
            if (!issue(l + 1, rows, st, err)) throw std::runtime_error(err);
        }
    }
}

}  // namespace basalt::models::mistral5
