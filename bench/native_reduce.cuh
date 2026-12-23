#pragma once
#include "native.hpp"
#include "text.cuh"
#include "device.hpp"
#include <climits>

namespace sm120_native {
using kestrel::native::Choice;
using kestrel::native::best;

struct Report {
    int error;
    int token;
};
static_assert(sizeof(Report) == 8 && sizeof(Choice) == 8);

__global__ void latch(const int* accepted, Report* report, int code) {
    if (*accepted != 1 && !report->error) report->error = code;
}

// Use identical FP32 narrowing and first-index tie breaking to the CPU
// reference. Reject the entire distribution if even one entry is invalid.
template<bool finish>
__global__ void maximum(const double* scores, Choice* partial, Report* result) {
    __shared__ Choice scratch[256];
    const int lane = threadIdx.x;
    Choice winner{-CUDART_INF_F, INT_MAX};
    if constexpr (finish) {
        winner = partial[lane];
    } else {
        bool bad = false;
        for (int i = blockIdx.x * 256 + lane; i < text::vocab; i += 256 * 256) {
            float score = float(scores[i]);
            bad |= !isfinite(score);
            winner = best(winner, {score, i});
        }
        if (__syncthreads_or(bad) && !lane)
            atomicCAS(&result->error, 0, 3);
    }
    scratch[lane] = winner;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (lane < stride) scratch[lane] = best(scratch[lane], scratch[lane+stride]);
        __syncthreads();
    }
    if (!lane) {
        if constexpr (finish) result->token = result->error ? -1 : scratch[0].id;
        else partial[blockIdx.x] = scratch[0];
    }
}

// Same default stream for the projections, verdicts and readout. No page,
// routing or vocabulary buffers need to cross the host boundary.
class Output {
    device::Buffer report{sizeof(Report)}, partial{256 * sizeof(Choice)};
public:
    size_t bytes = 0, copies = 0;
    static constexpr size_t workspace = sizeof(Report) + 256 * sizeof(Choice);
    Output() { device::check(cudaMemset(report.ptr, 0, sizeof(Report))); }
    Report* status() { return reinterpret_cast<Report*>(report.ptr); }
    int greedy(const double* scores) {
        auto* tmp = reinterpret_cast<Choice*>(partial.ptr);
        maximum<false><<<256,256>>>(scores, tmp, status());
        maximum<true><<<1,256>>>(nullptr, tmp, status());
        device::check(cudaGetLastError());
        Report value{};
        device::check(cudaMemcpy(&value, report.ptr, sizeof(value), cudaMemcpyDeviceToHost));
        bytes += sizeof(value);
        ++copies;
        if (value.error || value.token < 0 || value.token >= text::vocab)
            throw std::runtime_error("invalid native output, device status " + std::to_string(value.error));
        return value.token;
    }
};
} // namespace sm120_native
