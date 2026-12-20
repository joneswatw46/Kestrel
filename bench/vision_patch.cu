#include "vision_patch.hpp"
#include "text.cuh"

namespace vision {
namespace {
constexpr int side = 14, plane = side * side, inputs = 3 * plane, channels = 2048;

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
        dot += double(text::bf(filters, channel * inputs + i)) * pixel;
    }
    dot = text::sum(dot);
    if (!threadIdx.x) output[patch * channels + channel] = float(dot);
}
} // namespace

void patch_conv(const Views& weights, const float* pixels, int width, int height,
                float* output, cudaStream_t stream) {
    if (!pixels || !output || width <= 0 || height <= 0 || width > 1540 || height > 1540 ||
        width % (2 * side) || height % (2 * side))
        throw std::invalid_argument("invalid Nano patch input");
    auto filter = weights.at("vision_encoder.patch_conv.weight");
    if (!filter.data || filter.bytes != channels * inputs * sizeof(std::uint16_t))
        throw std::invalid_argument("invalid Nano patch filter");
    dim3 grid(channels, (width / side) * (height / side));
    patch_kernel<<<grid, 128, 0, stream>>>(reinterpret_cast<text::Weight>(filter.data),
                                          pixels, width, height, output);
    device::check(cudaGetLastError());
}
} // namespace vision
