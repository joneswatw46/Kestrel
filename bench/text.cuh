#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <type_traits>

// Single-token reference kernels for the fixed 8b1fcd46 text geometry.
namespace text {
using Weight = const std::uint16_t*;
constexpr int width = 3072, heads = 24, steps = 3, key = 128, value = 64;
constexpr int qdim = heads * key, kdim = steps * qdim, out = heads * value;
constexpr int vdim = steps * out, channels = qdim + kdim + vdim;
constexpr int hidden = 12288, streams = 3, vocab = 262144;
constexpr int query_heads = 16, head_dim = 256, query_width = query_heads * head_dim;
constexpr int top_k = 2048;
constexpr int experts = 512, selected = 10;

__device__ float bf(Weight w, int i) { return __uint_as_float(unsigned(w[i]) << 16); }
__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// All callers use exactly 128 lanes, including lanes with a zero contribution.
template<class T>
__device__ T sum(T x) {
    __shared__ T partial[128];
    int i = threadIdx.x;
    partial[i] = x;
    __syncthreads();
    for (int stride = 64; stride; stride /= 2) {
        if (i < stride) partial[i] += partial[i + stride];
        __syncthreads();
    }
    T result = partial[0];
    __syncthreads();
    return result;
}

__global__ void embed(Weight table, int token, float* residual) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width * streams) residual[i] = bf(table, token * width + i % width);
}

template<class Acc = float>
__global__ void read_mix(const float* residual, Weight gates, Weight norm, float* x) {
    Acc* mixed;
    if constexpr (std::is_same_v<Acc, double>) {
        __shared__ double extended[width];
        mixed = extended;
    } else mixed = x;
    Acc ss = 0;
    for (int i = threadIdx.x; i < width; i += 128) {
        Acc v = 0;
        for (int s = 0; s < streams; ++s) {
            Acc gate = bf(gates, s);
            if constexpr (std::is_same_v<Acc, double>) gate = 1. / (1. + exp(-gate));
            else gate = sigmoid(gate);
            v += residual[s * width + i] * gate;
        }
        mixed[i] = v;
        ss += v * v;
    }
    Acc scale;
    if constexpr (std::is_same_v<Acc, double>) scale = 1. / sqrt(sum(ss) / width + 1e-6);
    else scale = rsqrtf(sum(ss) / width + 1e-6f);
    for (int i = threadIdx.x; i < width; i += 128) x[i] = mixed[i] * (scale * bf(norm, i));
}

template<class Acc = float>
__global__ void write_mix(float* residual, Weight retain, Weight write, const float* update) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= streams * width) return;
    const int s = i / width;
    if constexpr (std::is_same_v<Acc, double>)
        residual[i] = residual[i] * (1. - .1 / (1. + exp(double(bf(retain, s)))))
                    + update[i % width] * (2. / (1. + exp(-double(bf(write, s)))));
    else
        residual[i] = residual[i] * (1.f - 0.1f * sigmoid(-bf(retain, s)))
                    + update[i % width] * (2.f * sigmoid(bf(write, s)));
}

template<class Acc = float>
__global__ void project(Weight matrix, const float* x, int cols, float* y) {
    int row = blockIdx.x;
    Acc a = 0;
    for (int i = threadIdx.x; i < cols; i += 128)
        a += Acc(bf(matrix, row * cols + i)) * x[i];
    float dot = float(sum(a));
    if (!threadIdx.x) y[row] = dot;
}

__global__ void activation(float* data) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float t = 16.f * tanhf(data[i] / 16.f);
    data[i] = t > 0 ? t * t : 0;
}

// One channel owns its three previous raw projections, oldest first.
__global__ void convolve(float* x, Weight taps, float* history, int size, bool normalize) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float z = 0;
    if (i < size) {
        float* h = history + 3 * i;
        z = x[i] * bf(taps, i * 4 + 3);
        for (int j = 0; j < 3; ++j) z += h[j] * bf(taps, i * 4 + j);
        h[0] = h[1];
        h[1] = h[2];
        h[2] = x[i];
        z *= sigmoid(z);
    }
    if (normalize) z *= rsqrtf(sum(z * z) + 1e-6f);
    if (i < size) x[i] = z;
}

// Read-only diagnostic replica; the original convolve kernel stays unchanged.
// Four planes: accumulated taps, SiLU, normalization scale, final result.
__global__ void convolve_probe(const float* x, Weight taps, const float* history,
                               int size, bool normalize, float* trace, int stride) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float z = 0;
    if (i < size) {
        z = x[i] * bf(taps, i * 4 + 3);
        for (int j = 0; j < 3; ++j) z += history[3 * i + j] * bf(taps, i * 4 + j);
        trace[i] = z;
        z *= sigmoid(z);
        trace[stride + i] = z;
    }
    float scale = normalize ? rsqrtf(sum(z * z) + 1e-6f) : 1.f;
    if (i < size) {
        trace[2 * stride + i] = scale;
        trace[3 * stride + i] = z * scale;
    }
}

// Each block owns one row of a head's [value, key] state. Apply decay once,
// then update that row sequentially for the three Householder steps.
__global__ void delta(const float* qkv, const float* ab, Weight log_a, Weight bias,
                      float* state, float* y) {
    int row = blockIdx.x, h = row / value, col = threadIdx.x;
    int pos = row * key + col;
    float dt = ab[h] + bf(bias, h);
    float softplus = fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt)));
    float a = state[pos] * expf(-expf(bf(log_a, h)) * softplus);
    for (int j = 0; j < steps; ++j) {
        int p = h * steps + j;
        float k = qkv[qdim + p * key + col];
        float v = qkv[qdim + kdim + p * value + row % value];
        float error = v - sum(a * k);
        a += k * sigmoid(ab[heads + p]) * error;
    }
    state[pos] = a;
    float dot = sum(a * qkv[h * key + col]);
    if (!col) y[row] = dot * rsqrtf(float(key));
}

__global__ void gate_norm(float* y, const float* gate, Weight norm) {
    int i = blockIdx.x * value + threadIdx.x;
    float z = threadIdx.x < value ? y[i] * gate[i] * sigmoid(gate[i]) : 0.f;
    float scale = rsqrtf(sum(z * z) / value + 1e-6f);
    if (threadIdx.x < value) y[i] = z * scale * bf(norm, i);
}
// Before top-k pruning starts, all keys in [0, count) participate.
// Each block computes one query head against the same KV head.
template<class T = float>
__global__ void attend(const float* query, const float* keys, const float* values,
                       int count, float* result) {
    __shared__ T scores[top_k];
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const float* q = query + h * head_dim;
    T maximum = -CUDART_INF_F;
    for (int t = 0; t < count; ++t) {
        const float* k = keys + t * head_dim;
        T dot = sum(T(q[i]) * T(k[i]) + T(q[i + 128]) * T(k[i + 128]));
        T score = dot * rsqrtf(float(head_dim));
        if (i == 0) scores[t] = score;
        maximum = maximum > score ? maximum : score;
    }
    __syncthreads();
    T total = 0, lo = 0, hi = 0;
    for (int t = 0; t < count; ++t) {
        T weight;
        if constexpr (std::is_same_v<T, float>) weight = expf(scores[t] - maximum);
        else weight = exp(scores[t] - maximum);
        const float* v = values + t * head_dim;
        lo += weight * v[i];
        hi += weight * v[i + 128];
        total += weight;
    }
    result[h * head_dim + i] = lo / total;
    result[h * head_dim + i + 128] = hi / total;
}
struct Routing {
    int ids[selected];
    float weights[selected];
};

// A fixed-order reference selection. Each candidate counts strictly better
// scores, breaking ties by expert index. Bias affects rank only.
__global__ void route(const float* logits, const float* bias, Routing* choice) {
    __shared__ float ranks[experts];
    __shared__ float scores[selected];
    int e = threadIdx.x;
    float score = sigmoid(logits[e]);
    ranks[e] = score + bias[e];
    __syncthreads();
    int rank = 0;
    for (int i = 0; i < experts && rank < selected; ++i)
        rank += ranks[i] > ranks[e] || (ranks[i] == ranks[e] && i < e);
    if (rank < selected) {
        choice->ids[rank] = e;
        scores[rank] = score;
    }
    __syncthreads();
    if (e < selected) {
        float total = 0.f;
        for (int j = 0; j < selected; ++j) total += scores[j];
        choice->weights[e] = 3.16f * scores[e] / total;
    }
}
} // namespace text
