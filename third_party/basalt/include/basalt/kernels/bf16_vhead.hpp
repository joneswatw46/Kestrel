// include/basalt/kernels/bf16_vhead.hpp - two-stage verify head for a BF16 output head.
// The 2-bit proxy uses the same int8 tensor-core layout as mx_vhead. Scoring reuses
// mx_vhead_score. Candidate rows are rescored with the restored BF16 weights and
// FP32 activations, matching bf16_gemv_fp32_mmvf on those rows. Official native
// weights stay BF16; this packer never reads or writes MXFP8 head rows.
#pragma once

#include "basalt/kernels/mx_vhead.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Same byte count and layout as mx_vproxy_bytes: n_in in {2048, 3072, 4096}, n a multiple of 16.
inline size_t bf16_vproxy_bytes(int n_in, int64_t n) { return mx_vproxy_bytes(n_in, n); }

/// Fit a 2-bit proxy from BF16 head rows [n][n_in]. Does not accept MXFP8 rows.
void bf16_vproxy_pack(const uint16_t* bf16_rows, int n_in, int64_t n, void* proxy, void* stream);

inline bool bf16_vhead_supported(int n_in, int n_out, int ncols) { return mx_vhead_supported(n_in, n_out, ncols); }

/// Score every row with the 2-bit proxy (q8_1 activations), then exactly rescore
/// candidate rows with the BF16 head and FP32 activations `x`. Graph-capturable:
/// no host sync. `scratch` is mx_vhead_scratch_bytes(), zeroed once.
void bf16_vhead(const void* proxy, const uint16_t* bf16_weights, const float* x, const void* x_q8_1, float* y, int n_in,
                int n_out, int ncols, void* scratch, void* stream, float depth = 0.0f);

}  // namespace basalt::kernels
