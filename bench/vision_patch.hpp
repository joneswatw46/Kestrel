#pragma once

#include "vision_weights.hpp"

namespace vision {
enum class PatchPrecision { reference, bf16 };

// Device views, FP32 CHW in and FP32 [patch row, patch column, 2048] out.
// Supply the stream owned by the current Weights::use call.
void patch_conv(const Views& weights, const float* pixels, int width, int height,
                float* output, cudaStream_t stream,
                PatchPrecision precision = PatchPrecision::reference);

// In-place ln_pre on widened BF16 convolution outputs.
void patch_pre_norm(const Views& weights, float* features, int patches, cudaStream_t stream);

// Six [rows * columns, 2048] planes: norm, Q, K, V, rotated Q and rotated K.
// Dimensions are in patches. Preserve the original residual in features.
void first_attention_inputs(const Views& weights, const float* features, int rows, int columns,
                            float* planes, cudaStream_t stream);

// Consume one image's six input planes. Return context and WO in planes
// 0 and 1 and add WO to the original residual in features.
void first_attention_output(const Views& weights, float* features, int patches,
                            float* planes, cudaStream_t stream);

// Reuse the attention workspace for norm, gated product (3 planes) and
// down projection. Update features with the second residual.
void first_ffn(const Views& weights, float* features, int patches,
               float* planes, cudaStream_t stream);

inline constexpr int encoder_depth = 30;

// Apply one layer in place on one image using the same six-plane workspace.
// The caller supplies ln_pre for layer 0 and the prior layer output thereafter.
void encoder_layer(const Views& weights, int layer, float* features, int rows, int columns,
                   float* planes, cudaStream_t stream);

// Views into the existing six-plane workspace, valid until it is reused.
// Each 2x2 tile produces one 3072-channel output vector.
struct Projected {
    const float *norm, *packed, *merged, *hidden, *activated, *output;
};
Projected project(const Views& weights, const float* features, int rows, int columns,
                  float* planes, cudaStream_t stream);
} // namespace vision
