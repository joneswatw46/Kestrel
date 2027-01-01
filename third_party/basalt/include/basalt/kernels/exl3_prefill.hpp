// Fused EXL3 trellis prefill for uniform long prompt chunks. Decode kernels,
// mixed-rate v8, short-prompt fused rows, and MXFP4 stay on their own paths.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

namespace exl3_tile { struct UpTiming; }

// Used only by the up projection when profiling a whole-chunk fallback.
// fused has an in-kernel epilogue. fused2 launches a separate output
// kernel and invokes the host callback just before enqueueing it.
struct Exl3PrefillTiming {
    exl3_tile::UpTiming* fused = nullptr;
    void* context = nullptr;
    void (*before_output)(void*) = nullptr;
};

struct Exl3PrefillTile {
    int32_t expert = 0;
    int32_t start = 0;
    int32_t count = 0;
};

/// Device plan: expert-major 32/64-row tiles from moe_sort bounds. No host sync.
void exl3_prefill_plan(const int32_t* bounds, int n_expert, Exl3PrefillTile* tiles, int32_t* n_tiles, int max_tiles,
                       void* stream);

/// y[rows][ld_y] = x[rows][n_in] * W^T. The default entry is the register-decode
/// kernel. `KESTREL_EXL3_PREFILL=fused` keeps the shared-memory reconstruct kernel.
void exl3_prefill_dense(int type, int n_in, int n_out, const void* trellis, const void* suh, const void* svh,
                        const uint16_t* x, int rows, float* y, int ld_y, void* stream);

void exl3_prefill_dense_fused2(int type, int n_in, int n_out, const void* trellis, const void* suh, const void* svh,
                               const uint16_t* x, int rows, float* y, int ld_y, void* stream);

/// Expert-major MoE product. `tok` gathers float activation rows when non-null.
/// `x_f16` is used when `tok` is null. `dst` scatters outputs when non-null.
/// `relu2_cap > 0` writes FP16 hidden after the prompt relu2; otherwise `out_f32`.
void exl3_prefill_moe(int type, int n_in, int n_out, size_t mat_off, size_t suh_off, size_t svh_off,
                      const unsigned long long* blobs, const Exl3PrefillTile* tiles, const int32_t* n_tiles,
                      int max_tiles, int pair_rows, const float* x_f32, const uint16_t* x_f16, const int32_t* tok,
                      const int32_t* dst, int x_width, float* out_f32, uint16_t* out_f16, int out_width, float relu2_cap,
                      void* stream);

void exl3_prefill_moe_timed(int type, int n_in, int n_out, size_t mat_off, size_t suh_off, size_t svh_off,
                            const unsigned long long* blobs, const Exl3PrefillTile* tiles, const int32_t* n_tiles,
                            int max_tiles, int pair_rows, const float* x_f32, const uint16_t* x_f16, const int32_t* tok,
                            const int32_t* dst, int x_width, float* out_f32, uint16_t* out_f16, int out_width, float relu2_cap,
                            void* stream, Exl3PrefillTiming timing);

void exl3_prefill_moe_fused2(int type, int n_in, int n_out, size_t mat_off, size_t suh_off, size_t svh_off,
                             const unsigned long long* blobs, const Exl3PrefillTile* tiles, const int32_t* n_tiles,
                             int max_tiles, int pair_rows, const float* x_f32, const uint16_t* x_f16, const int32_t* tok,
                             const int32_t* dst, int x_width, float* out_f32, uint16_t* out_f16, int out_width,
                             float relu2_cap, void* stream);

void exl3_prefill_moe_fused2_timed(int type, int n_in, int n_out, size_t mat_off, size_t suh_off, size_t svh_off,
                                   const unsigned long long* blobs, const Exl3PrefillTile* tiles, const int32_t* n_tiles,
                                   int max_tiles, int pair_rows, const float* x_f32, const uint16_t* x_f16, const int32_t* tok,
                                   const int32_t* dst, int x_width, float* out_f32, uint16_t* out_f16, int out_width,
                                   float relu2_cap, void* stream, Exl3PrefillTiming timing);

}  // namespace basalt::kernels
