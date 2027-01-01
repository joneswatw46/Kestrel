// CPU reference for the fused EXL3 prefill GEMM: reconstruct original-basis FP16
// tiles the same way the prompt dequantizer does, then multiply. Used by the
// tp1 numerics check; the GPU kernel follows this math.
#pragma once

#include <cstdint>

namespace basalt::kernels::cpu {

/// Reconstruct W[n_out][n_in] in the original basis, rounded once to FP16.
/// `trellis` is the output-major mul1 matrix, `suh`/`svh` the FP16 scale vectors.
void exl3_reconstruct_f16(int type, int n_in, int n_out, const uint8_t* trellis, const uint16_t* suh,
                          const uint16_t* svh, uint16_t* w_f16);

/// y[rows][n_out] = x[rows][n_in] * W^T, W the reconstructed FP16 matrix, FP32 accum.
void exl3_prefill_gemm_ref(int type, int n_in, int n_out, const uint8_t* trellis, const uint16_t* suh,
                           const uint16_t* svh, const uint16_t* x_f16, int rows, float* y);

/// Same product, walking 128x128 weight tiles and 32/64-row activation tiles.
void exl3_prefill_gemm_tiled(int type, int n_in, int n_out, const uint8_t* trellis, const uint16_t* suh,
                             const uint16_t* svh, const uint16_t* x_f16, int rows, float* y);

}  // namespace basalt::kernels::cpu
