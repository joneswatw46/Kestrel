#pragma once

#include "vision_weights.hpp"

namespace vision {
// Device views, FP32 CHW in and FP32 [patch row, patch column, 2048] out.
// Supply the stream owned by the current Weights::use call.
void patch_conv(const Views& weights, const float* pixels, int width, int height,
                float* output, cudaStream_t stream);
} // namespace vision
