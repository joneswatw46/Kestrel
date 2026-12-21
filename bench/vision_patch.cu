#include "vision_patch.hpp"
#include "text.cuh"
#include <cuda_bf16.h>

namespace vision {
namespace {
constexpr int side = 14, plane = side * side, inputs = 3 * plane, channels = 2048;
constexpr int hidden = 6144;

struct Layer {
    const Views& weights;
    int index;

    text::Weight operator()(const char* suffix, std::size_t count) const {
        auto name = "vision_encoder.transformer.layers." + std::to_string(index) + "." + suffix + ".weight";
        auto view = weights.at(name);
        if (!view.data || view.bytes != count * sizeof(std::uint16_t))
            throw std::invalid_argument("invalid vision weight: " + name);
        return reinterpret_cast<text::Weight>(view.data);
    }
};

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

template<int width = channels, int outputs = channels>
__global__ void projection_kernel(text::Weight matrix, const float* norm, float* result) {
    const int patch = blockIdx.y, row = blockIdx.x;
    double dot = 0;
    for (int i = threadIdx.x; i < width; i += 128)
        dot += double(text::bf(matrix, row * width + i)) * norm[patch * width + i];
    dot = text::sum(dot);
    if (!threadIdx.x) result[patch * outputs + row] = rounded(float(dot));
}

__global__ void pack_kernel(const float* norm, int columns, float* packed) {
    const int tile = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    const int top = (tile / (columns / 2)) * 2 * columns + (tile % (columns / 2)) * 2;
    for (int i = 0; i < 4; ++i)
        packed[(tile * channels + c) * 4 + i] = norm[(top + i / 2 * columns + i % 2) * channels + c];
}

__global__ void gelu_kernel(const float* hidden_values, float* activated) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const double x = hidden_values[i];
    const double argument = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    activated[i] = rounded(float(0.5 * x * (1. + tanh(argument))));
}

__global__ void gated_kernel(text::Weight w1, text::Weight w3, const float* norm, float* product) {
    const int patch = blockIdx.y, row = blockIdx.x;
    double gate = 0, up = 0;
    for (int i = threadIdx.x; i < channels; i += 128) {
        const double x = norm[patch * channels + i];
        gate += double(text::bf(w1, row * channels + i)) * x;
        up += double(text::bf(w3, row * channels + i)) * x;
    }
    gate = rounded(float(text::sum(gate)));
    up = rounded(float(text::sum(up)));
    if (!threadIdx.x)
        product[patch * hidden + row] = rounded(float(gate * text::sigmoid(gate) * up));
}

__global__ void rotate_kernel(const float* source, int columns, float* result) {
    const int patch = blockIdx.x;
    const int pair = threadIdx.x;
    // Each 128-channel head has 32 adjacent pairs per axis. The row
    // takes even frequency indices and the column takes odd indices.
    const int freq = (pair % 32) * 2 + pair / 32;
    const int pos = pair < 32 ? patch / columns : patch % columns;
    const double angle = pos * pow(10000., -double(freq) / 64.);
    const float c = float(cos(angle)), s = float(sin(angle));
    for (int head = 0; head < 16; ++head) {
        const int i = patch * channels + head * 128 + pair * 2;
        const float x = source[i], y = source[i + 1];
        result[i] = rounded(__fmul_rn(x, c) - __fmul_rn(y, s));
        result[i + 1] = rounded(__fmul_rn(x, s) + __fmul_rn(y, c));
    }
}

// One block per (query, head). All keys belong to the same image, including
// keys after the query. Stream tiles so scratch is independent of image size.
__global__ void attention_kernel(const float* q, const float* k, const float* v,
                                 int patches, float* context) {
    constexpr int dim = 128;
    const int head = blockIdx.x * dim, row = blockIdx.y * channels + head;
    const int i = threadIdx.x, lane = i % 32;
    __shared__ double scores[dim], maxima[dim];
    double maximum = -CUDART_INF, total = 0, value = 0;
    for (int base = 0; base < patches; base += dim) {
        const int count = min(dim, patches - base);
        // One complete warp per dot, even in the partial final tile.
        for (int j = i / 32; j < count; j += 4) {
            const int key = (base + j) * channels + head;
            double dot = 0;
            for (int d = lane; d < dim; d += 32)
                dot += double(q[row + d]) * k[key + d];
            for (int shift = 16; shift; shift /= 2)
                dot += __shfl_down_sync(0xffffffffu, dot, shift);
            if (!lane) scores[j] = dot / sqrt(double(dim));
        }
        __syncthreads();
        maxima[i] = i < count ? scores[i] : -CUDART_INF;
        __syncthreads();
        for (int step = dim / 2; step; step /= 2) {
            if (i < step) maxima[i] = fmax(maxima[i], maxima[i + step]);
            __syncthreads();
        }
        const double next = fmax(maximum, maxima[0]);
        const double rescale = exp(maximum - next);
        maximum = next;
        const double weight = i < count ? exp(scores[i] - maximum) : 0.;
        scores[i] = weight;
        total = total * rescale + text::sum(weight);
        value *= rescale;
        for (int j = 0; j < count; ++j)
            value += scores[j] * v[(base + j) * channels + head + i];
        __syncthreads();
    }
    context[row + i] = rounded(float(value / total));
}

__global__ void residual_kernel(float* features, const float* update) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    features[i] = rounded(features[i] + update[i]);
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

namespace {
void attention_inputs(Layer layer, const float* features, int rows, int columns,
                      float* planes, cudaStream_t stream) {
    if (!features || !planes || rows < 1 || rows > 110 || columns < 1 || columns > 110)
        throw std::invalid_argument("invalid Nano attention input");
    const int patches = rows * columns, stride = patches * channels;
    auto scale = layer("attention_norm", channels);
    const text::Weight matrices[] = {layer("attention.wq", channels * channels),
                                     layer("attention.wk", channels * channels),
                                     layer("attention.wv", channels * channels)};
    device::check(cudaMemcpyAsync(planes, features, stride * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
    pre_norm_kernel<<<patches, 128, 0, stream>>>(scale, planes);
    device::check(cudaGetLastError());
    const dim3 grid(channels, patches);
    for (int i = 0; i < 3; ++i) {
        float* projection = planes + (1 + i) * stride;
        projection_kernel<<<grid, 128, 0, stream>>>(matrices[i], planes, projection);
        device::check(cudaGetLastError());
        if (i < 2) {
            rotate_kernel<<<patches, 64, 0, stream>>>(projection, columns, planes + (4 + i) * stride);
            device::check(cudaGetLastError());
        }
    }
}

void attention_output(Layer layer, float* features, int patches, float* planes, cudaStream_t stream) {
    if (!features || !planes || patches < 1 || patches > 110 * 110)
        throw std::invalid_argument("invalid Nano attention output arguments");
    auto wo = layer("attention.wo", channels * channels);
    const int stride = patches * channels;
    float* context = planes;
    float* projected = planes + stride;
    attention_kernel<<<dim3(16, patches), 128, 0, stream>>>(
        planes + 4 * stride, planes + 5 * stride, planes + 3 * stride, patches, context);
    device::check(cudaGetLastError());
    projection_kernel<<<dim3(channels, patches), 128, 0, stream>>>(wo, context, projected);
    device::check(cudaGetLastError());
    residual_kernel<<<stride / 128, 128, 0, stream>>>(features, projected);
    device::check(cudaGetLastError());
}

void ffn(Layer layer, float* features, int patches, float* planes, cudaStream_t stream) {
    if (!features || !planes || patches < 1 || patches > 110 * 110)
        throw std::invalid_argument("invalid Nano FFN input");
    auto scale = layer("ffn_norm", channels);
    auto gate = layer("feed_forward.w1", hidden * channels);
    auto up = layer("feed_forward.w3", hidden * channels);
    auto down = layer("feed_forward.w2", channels * hidden);
    const int stride = patches * channels;
    float* product = planes + stride;
    float* projected = product + patches * hidden;
    device::check(cudaMemcpyAsync(planes, features, stride * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
    pre_norm_kernel<<<patches, 128, 0, stream>>>(scale, planes);
    device::check(cudaGetLastError());
    gated_kernel<<<dim3(hidden, patches), 128, 0, stream>>>(gate, up, planes, product);
    device::check(cudaGetLastError());
    projection_kernel<hidden><<<dim3(channels, patches), 128, 0, stream>>>(down, product, projected);
    device::check(cudaGetLastError());
    residual_kernel<<<stride / 128, 128, 0, stream>>>(features, projected);
    device::check(cudaGetLastError());
}
} // namespace

void first_attention_inputs(const Views& weights, const float* features, int rows, int columns,
                            float* planes, cudaStream_t stream) {
    attention_inputs({weights, 0}, features, rows, columns, planes, stream);
}

void first_attention_output(const Views& weights, float* features, int patches,
                            float* planes, cudaStream_t stream) {
    attention_output({weights, 0}, features, patches, planes, stream);
}

void first_ffn(const Views& weights, float* features, int patches,
               float* planes, cudaStream_t stream) {
    ffn({weights, 0}, features, patches, planes, stream);
}

void encoder_layer(const Views& weights, int layer, float* features, int rows, int columns,
                   float* planes, cudaStream_t stream) {
    if (layer < 0 || layer >= encoder_depth)
        throw std::invalid_argument("invalid Nano vision layer");
    const Layer current{weights, layer};
    attention_inputs(current, features, rows, columns, planes, stream);
    attention_output(current, features, rows * columns, planes, stream);
    ffn(current, features, rows * columns, planes, stream);
}

Projected project(const Views& weights, const float* features, int rows, int columns,
                  float* planes, cudaStream_t stream) {
    if (!features || !planes || rows < 2 || columns < 2 || rows > 110 || columns > 110 ||
        rows % 2 || columns % 2)
        throw std::invalid_argument("invalid Nano projection grid");
    constexpr int width = 3072;
    auto tensor = [&](const char* name, int count) {
        auto view = weights.at(name);
        if (!view.data || view.bytes != count * sizeof(std::uint16_t))
            throw std::invalid_argument(std::string("invalid projector weight: ") + name);
        return reinterpret_cast<text::Weight>(view.data);
    };
    auto scale = tensor("pre_mm_projector_norm.weight", channels);
    auto merge = tensor("patch_merger.merging_layer.weight", 4 * channels * channels);
    auto win = tensor("vision_language_adapter.w_in.weight", width * channels);
    auto wout = tensor("vision_language_adapter.w_out.weight", width * width);
    const int patches = rows * columns, tiles = patches / 4;
    float* packed = planes + patches * channels;
    float* merged = packed + patches * channels;
    float* projected = merged + tiles * channels;
    float* activated = projected + tiles * width;
    float* output = activated + tiles * width;
    device::check(cudaMemcpyAsync(planes, features, patches * channels * sizeof(float),
                                  cudaMemcpyDeviceToDevice, stream));
    pre_norm_kernel<<<patches, 128, 0, stream>>>(scale, planes);
    device::check(cudaGetLastError());
    pack_kernel<<<dim3(channels / 128, tiles), 128, 0, stream>>>(planes, columns, packed);
    device::check(cudaGetLastError());
    projection_kernel<4 * channels><<<dim3(channels, tiles), 128, 0, stream>>>(merge, packed, merged);
    device::check(cudaGetLastError());
    const dim3 grid(width, tiles);
    projection_kernel<channels, width><<<grid, 128, 0, stream>>>(win, merged, projected);
    device::check(cudaGetLastError());
    gelu_kernel<<<tiles * width / 128, 128, 0, stream>>>(projected, activated);
    device::check(cudaGetLastError());
    projection_kernel<width, width><<<grid, 128, 0, stream>>>(wout, activated, output);
    device::check(cudaGetLastError());
    return {planes, packed, merged, projected, activated, output};
}
} // namespace vision
