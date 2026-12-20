#include "vision_patch.hpp"
#include "text.cuh"
#include <cuda_bf16.h>

namespace vision {
namespace {
constexpr int side = 14, plane = side * side, inputs = 3 * plane, channels = 2048;

__device__ float rounded(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

template<bool bf16>
__global__ void patch_kernel(text::Weight filters, const float* image, int width, int height,
                             float* output) {
    int patch = blockIdx.y, channel = blockIdx.x;
    int x = (patch % (width / side)) * side;
    int y = (patch / (width / side)) * side;
    double dot = 0;
    for (int i = threadIdx.x; i < inputs; i += 128) {
        int row = y + (i % plane) / side;
        int col = x + i % side;
        float pixel = image[((i / plane) * height + row) * width + col];
        if constexpr (bf16) pixel = rounded(pixel);
        dot += double(text::bf(filters, channel * inputs + i)) * pixel;
    }
    dot = text::sum(dot);
    if (!threadIdx.x)
        output[patch * channels + channel] = bf16 ? rounded(float(dot)) : float(dot);
}

__global__ void pre_norm_kernel(text::Weight scale, float* features) {
    float* row = features + blockIdx.x * channels;
    double sum = 0;
    for (int i = threadIdx.x; i < channels; i += 128) sum += double(row[i]) * row[i];
    // Fix the reduction independently of the runtime's native RMSNorm dispatch.
    const float mean = float(text::sum(sum) / channels);
    const float inv = __fdiv_rn(1.f, __fsqrt_rn(mean + 1e-5f));
    for (int i = threadIdx.x; i < channels; i += 128)
        row[i] = rounded(rounded(row[i] * inv) * text::bf(scale, i));
}
} // namespace

void patch_conv(const Views& weights, const float* pixels, int width, int height,
                float* output, cudaStream_t stream, PatchPrecision precision) {
    if (!pixels || !output || width <= 0 || height <= 0 || width > 1540 || height > 1540 ||
        width % (2 * side) || height % (2 * side))
        throw std::invalid_argument("invalid Nano patch input");
    auto filter = weights.at("vision_encoder.patch_conv.weight");
    if (!filter.data || filter.bytes != channels * inputs * sizeof(std::uint16_t))
        throw std::invalid_argument("invalid Nano patch filter");
    dim3 grid(channels, (width / side) * (height / side));
    auto matrix = reinterpret_cast<text::Weight>(filter.data);
    if (precision == PatchPrecision::bf16)
        patch_kernel<true><<<grid, 128, 0, stream>>>(matrix, pixels, width, height, output);
    else
        patch_kernel<false><<<grid, 128, 0, stream>>>(matrix, pixels, width, height, output);
    device::check(cudaGetLastError());
}

void patch_pre_norm(const Views& weights, float* features, int patches, cudaStream_t stream) {
    auto norm = weights.at("vision_encoder.ln_pre.weight");
    if (!features || patches < 1 || patches > 110 * 110 ||
        !norm.data || norm.bytes != channels * sizeof(std::uint16_t))
        throw std::invalid_argument("invalid Nano ln_pre input");
    pre_norm_kernel<<<patches, 128, 0, stream>>>(reinterpret_cast<text::Weight>(norm.data), features);
    device::check(cudaGetLastError());
}
} // namespace vision
