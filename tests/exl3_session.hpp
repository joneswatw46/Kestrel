#pragma once

#include "models/mistral5/prefill_timing.hpp"

#include <cuda_runtime.h>

#include <functional>

namespace exl3_case {

// A view valid on the session stream at one production stage boundary.
struct LayerView {
    cudaStream_t stream;
    const float *lat, *ffh, *routed, *streams;
};

using Observe = std::function<void(basalt::models::mistral5::PrefillStage, const LayerView&)>;
void run_layer(int rows, int capacity, bool mixed, bool independent, const Observe& observe);

}  // namespace exl3_case
