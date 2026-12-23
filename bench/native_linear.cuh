#pragma once
#include "native.hpp"
#include "native_prefill.hpp"
#include "device.hpp"
#include <climits>
#include "text.cuh"
#include "round.cuh"

namespace sm120_native {
struct Dispatch {
    unsigned long long single = 0, multi = 0, expert = 0;
};

// A warp owns 128 logical lanes in four register banks. First join
// (0,64) and (32,96), then stride 32, exactly as in text::sum.
__device__ inline double warp_dot(const double (&v)[4]) {
    double x = (v[0] + v[2]) + (v[1] + v[3]);
    #pragma unroll
    for (int offset=16; offset; offset/=2)
        x += __shfl_down_sync(0xffffffffu, x, offset);
    return x;
}

// Four independent output channels per SM120 block, no shared memory or
// inter-warp barriers. Specialize the live row count for single-token decode.
template<int Rows, bool Scaled>
__global__ void warp_linear(text::Weight w, const float* scales, const double* x,
                            int cols, double* y, int channels, int rows, int pitch, bool narrow) {
    const int channel = blockIdx.x*4 + threadIdx.x/32;
    const int lane = threadIdx.x%32;
    if (channel >= channels) return;
    double acc[Rows][4]{};
    for (int base=lane; base<cols; base+=128) {
        #pragma unroll
        for (int bank=0; bank<4; ++bank) {
            const int c = base + bank*32;
            const int i = channel*cols + c;
            float weight = text::bf(w, i);
            if constexpr (Scaled) {
                const float scale = scales[i/32];
                weight = e4m3(weight / scale) * scale;
            }
            #pragma unroll
            for (int r=0; r<Rows; ++r)
                if (r < rows) acc[r][bank] += double(weight)*x[r*cols+c];
        }
    }
    #pragma unroll
    for (int r=0; r<Rows; ++r) {
        if (r >= rows) break;
        const double value = warp_dot(acc[r]);
        if (!lane) y[r*pitch+channel] = narrow ? double(float(value)) : value;
    }
}

template<int Rows>
inline void warp_launch(text::Weight w, const float* scales, const double* x, int cols,
                        double* y, int channels, int rows, int pitch, bool narrow) {
    const int blocks = (channels+3)/4;
    if (scales)
        warp_linear<Rows,true><<<blocks,128>>>(w,scales,x,cols,y,channels,rows,pitch,narrow);
    else
        warp_linear<Rows,false><<<blocks,128>>>(w,nullptr,x,cols,y,channels,rows,pitch,false);
}

// cuBLAS is not a drop-in for these group-32 scales and the reference's
// FP32 narrowing points. Check its replacement against this tile per shape.
// One CTA owns one output channel across a short tile. Reuse each BF16
// or scaled E4M3 weight across rows without changing the 128-lane sum tree.
template<bool scaled, bool narrow>
__global__ void tile(text::Weight w, const float* scales, const double* x,
                     int cols, double* y, int rows, int pitch) {
    double accum[kestrel::native::max_chunk]{};
    const int channel = blockIdx.x;
    for (int c = threadIdx.x; c < cols; c += 128) {
        int i = channel * cols + c;
        float weight = text::bf(w,i);
        if constexpr (scaled) {
            float scale = scales[i / 32];
            weight = e4m3(weight / scale) * scale;
        }
        #pragma unroll
        for (int r = 0; r < kestrel::native::max_chunk; ++r)
            if (r < rows) accum[r] += double(weight) * x[r * cols + c];
    }
    for (int r = 0; r < rows; ++r) {
        const auto dot = text::sum(accum[r]);
        if (!threadIdx.x) y[r * pitch + channel] = narrow ? double(float(dot)) : dot;
    }
}

inline void linear(text::Weight w, const float* scales, const double* x,
                   int cols, double* y, int channels, int rows, bool narrow = false, int pitch = 0,
                   Dispatch* tuned = nullptr) {
    if (!w || !x || !y || rows < 1 || rows > kestrel::native::max_chunk ||
        cols < 1 || cols % 32 || channels < 1 || channels > INT_MAX / cols ||
        rows > INT_MAX / cols || rows > INT_MAX / channels || (!scales && narrow))
        throw std::invalid_argument("invalid native tile");
    pitch = kestrel::native::projection_pitch(rows, channels, pitch);
    if (tuned && cols % 128 == 0) {
        if (rows == 1) {
            warp_launch<1>(w,scales,x,cols,y,channels,rows,pitch,narrow);
            ++tuned->single;
        } else {
            warp_launch<kestrel::native::max_chunk>(w,scales,x,cols,y,channels,rows,pitch,narrow);
            ++tuned->multi;
        }
    } else if (!scales)
        tile<false,false><<<channels,128>>>(w, nullptr, x, cols, y, rows, pitch);
    else if (narrow)
        tile<true,true><<<channels,128>>>(w, scales, x, cols, y, rows, pitch);
    else
        tile<true,false><<<channels,128>>>(w, scales, x, cols, y, rows, pitch);
    device::check(cudaGetLastError());
}

inline void quantized(text::Weight weight, const float* scales, double* input,
                      int cols, double* output, int channels, int rows, Dispatch* tuned = nullptr) {
    if (!weight || !scales || !input || !output || cols <= 0 || cols % 32 ||
        rows <= 0 || rows > kestrel::native::max_chunk || cols > INT_MAX / rows)
        throw std::invalid_argument("invalid Native FP8 projection");
    const int groups = cols * rows / 32;
    dynamic_round<<<(groups+127)/128,128>>>(input, nullptr, input, groups);
    linear(weight, scales, input, cols, output, channels, rows, false, 0, tuned);
}

struct Interval {
    cudaEvent_t start{}, end{};
    Interval() {
        device::check(cudaEventCreate(&start));
        const auto status = cudaEventCreate(&end);
        if (status != cudaSuccess) {
            cudaEventDestroy(start);
            device::check(status);
        }
    }
    Interval(const Interval&) = delete;
    Interval& operator=(const Interval&) = delete;
    ~Interval() { cudaEventDestroy(end); cudaEventDestroy(start); }
    void begin() { device::check(cudaEventRecord(start)); }
    void mark() { device::check(cudaEventRecord(end)); }
    float elapsed() {
        device::check(cudaEventSynchronize(end));
        float ms = 0;
        device::check(cudaEventElapsedTime(&ms, start, end));
        return ms;
    }
    float finish() { mark(); return elapsed(); }
};
} // namespace sm120_native
