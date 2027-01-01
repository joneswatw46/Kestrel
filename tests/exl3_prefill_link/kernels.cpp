#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/exl3_prefill.hpp"
#include "cuda_runtime.h"

// Keep the device query out of line so the compiler retains the benchmark calls.
cudaError_t cudaGetDeviceCount(int* count) {
    *count = 0;
    return cudaSuccess;
}

namespace basalt::kernels {
void exl3_prefill_dense_fused2(int, int, int, const void*, const void*, const void*, const uint16_t*, int, float*, int,
                               void*) {}
void exl3_dequant_slice_f16(int, int64_t, int64_t, const void*, const void*, const void*, uint16_t*, void*) {}
}  // namespace basalt::kernels
