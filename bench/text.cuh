#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <type_traits>

// Fixed 8b1fcd46 text geometry. The y grid indexes independent target rows.
namespace text {
using Weight = const std::uint16_t*;
constexpr int width = 3072, heads = 24, steps = 3, key = 128, value = 64;
constexpr int qdim = heads * key, kdim = steps * qdim, out = heads * value;
constexpr int vdim = steps * out, channels = qdim + kdim + vdim;
constexpr int hidden = 12288, streams = 3, vocab = 262144;
constexpr int query_heads = 16, head_dim = 256, query_width = query_heads * head_dim;
constexpr int top_k = 2048;
constexpr int experts = 512, selected = 10;

__device__ inline float bf(Weight w, int i) { return __uint_as_float(unsigned(w[i]) << 16); }
__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ inline double sigmoid(double x) { return 1. / (1. + exp(-x)); }

__device__ inline float inv_norm(float ss) { return rsqrtf(ss + 1e-6f); }
__device__ inline double inv_norm(double ss) { return 1. / sqrt(ss + 1e-6); }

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

template<class T>
__global__ void embed(Weight table, int token, T* residual) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width * streams) residual[i] = bf(table, token * width + i % width);
}

template<class Acc = float, class T>
__global__ void read_mix(const T* residual, Weight gates, Weight norm, T* x, double eps) {
    residual += blockIdx.y * streams * width;
    x += blockIdx.y * width;
    Acc* mixed;
    if constexpr (std::is_same_v<Acc, double>) {
        __shared__ double extended[width];
        mixed = extended;
    } else {
        static_assert(std::is_same_v<T, float>);
        mixed = x;
    }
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
    if constexpr (std::is_same_v<Acc, double>) scale = 1. / sqrt(sum(ss) / width + eps);
    else scale = rsqrtf(sum(ss) / width + float(eps));
    for (int i = threadIdx.x; i < width; i += 128) x[i] = mixed[i] * (scale * bf(norm, i));
}

template<class Acc = float, class T>
__global__ void write_mix(T* residual, Weight retain, Weight write, const T* update) {
    residual += blockIdx.y * streams * width;
    update += blockIdx.y * width;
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

template<class Acc = float, class T>
__global__ void project(Weight matrix, const T* x, int cols, T* y) {
    x += blockIdx.y * cols;
    y += blockIdx.y * gridDim.x;
    int row = blockIdx.x;
    Acc a = 0;
    for (int i = threadIdx.x; i < cols; i += 128)
        a += Acc(bf(matrix, row * cols + i)) * x[i];
    Acc dot = sum(a);
    if (!threadIdx.x) y[row] = dot;
}

template<class T>
__global__ void activation(T* data) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    data += blockIdx.y * hidden;
    T t = 16 * tanh(data[i] / 16);
    data[i] = t > 0 ? t * t : 0;
}

// One channel owns its three previous raw projections, oldest first.
template<class T>
__global__ void convolve(T* x, Weight taps, T* history, int size, bool normalize) {
    int i = blockIdx.x * 128 + threadIdx.x;
    T z = 0;
    if (i < size) {
        T* h = history + 3 * i;
        z = x[i] * bf(taps, i * 4 + 3);
        for (int j = 0; j < 3; ++j) z += h[j] * bf(taps, i * 4 + j);
        h[0] = h[1];
        h[1] = h[2];
        h[2] = x[i];
        z *= sigmoid(z);
    }
    if (normalize) z *= inv_norm(sum(z * z));
    if (i < size) x[i] = z;
}

// Read-only diagnostic replica; the original convolve kernel stays unchanged.
// Four planes: accumulated taps, SiLU, normalization scale, final result.
template<class T>
__global__ void convolve_probe(const T* x, Weight taps, const T* history,
                               int size, bool normalize, float* trace, int stride) {
    int i = blockIdx.x * 128 + threadIdx.x;
    T z = 0;
    if (i < size) {
        z = x[i] * bf(taps, i * 4 + 3);
        for (int j = 0; j < 3; ++j) z += history[3 * i + j] * bf(taps, i * 4 + j);
        trace[i] = z;
        z *= sigmoid(z);
        trace[stride + i] = z;
    }
    T scale = normalize ? inv_norm(sum(z * z)) : 1;
    if (i < size) {
        trace[2 * stride + i] = scale;
        trace[3 * stride + i] = z * scale;
    }
}

// Each block owns one row of a head's [value, key] state. Apply decay once,
// then update that row sequentially for the three Householder steps.
template<class T>
__global__ void delta(const T* qkv, const T* ab, Weight log_a, Weight bias,
                      T* state, T* y) {
    int row = blockIdx.x, h = row / value, col = threadIdx.x;
    int pos = row * key + col;
    T dt = ab[h] + bf(bias, h);
    T softplus = fmax(dt, T(0)) + log1p(exp(-fabs(dt)));
    T a = state[pos] * exp(-exp(T(bf(log_a, h))) * softplus);
    for (int j = 0; j < steps; ++j) {
        int p = h * steps + j;
        T k = qkv[qdim + p * key + col];
        T v = qkv[qdim + kdim + p * value + row % value];
        T error = v - sum(a * k);
        a += k * sigmoid(ab[heads + p]) * error;
    }
    state[pos] = a;
    T dot = sum(a * qkv[h * key + col]);
    if (!col) y[row] = dot * rsqrt(T(key));
}

template<class T>
__global__ void gate_norm(T* y, const T* gate, Weight norm, double eps) {
    int i = blockIdx.x * value + threadIdx.x;
    T z = threadIdx.x < value ? y[i] * gate[i] * sigmoid(gate[i]) : 0.f;
    T variance = sum(z * z) / value;
    T scale;
    if constexpr (std::is_same_v<T, double>) scale = 1. / sqrt(variance + eps);
    else scale = rsqrtf(variance + float(eps));
    if (threadIdx.x < value) y[i] = z * scale * bf(norm, i);
}
// Before top-k pruning starts, all keys in [0, count) participate.
// Each block computes one query head against the same KV head.
template<class T = float, class Storage>
__global__ void attend(const Storage* query, const Storage* keys, const Storage* values,
                       int count, Storage* result) {
    __shared__ T scores[top_k];
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const Storage* q = query + h * head_dim;
    T maximum = -CUDART_INF_F;
    for (int t = 0; t < count; ++t) {
        const Storage* k = keys + t * head_dim;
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
        const Storage* v = values + t * head_dim;
        lo += weight * v[i];
        hi += weight * v[i + 128];
        total += weight;
    }
    result[h * head_dim + i] = float(lo / total);
    result[h * head_dim + i + 128] = float(hi / total);
}
template<class T>
struct Routing {
    int ids[selected];
    T weights[selected];
};

// A fixed-order reference selection. Each candidate counts strictly better
// scores, breaking ties by expert index. Bias affects rank only.
template<class T>
__global__ void route(const T* logits, const float* bias, Routing<T>* choice) {
    __shared__ T ranks[experts];
    __shared__ T scores[selected];
    int e = threadIdx.x;
    T score = sigmoid(logits[e]);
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
        T total = 0;
        for (int j = 0; j < selected; ++j) total += scores[j];
        choice->weights[e] = T(3.16) * scores[e] / total;
    }
}
} // namespace text
