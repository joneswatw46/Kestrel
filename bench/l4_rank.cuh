#pragma once
#include <cuda_runtime.h>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <vector>

// Independent full audit from host-encoded keys. No production decoder,
// reduction, top-k, scratch or page table is used by this reference.
namespace l4 {
inline bool enabled() {
    const char* mode = std::getenv("KESTREL_L4_RANK");
    if (!mode) return false;
    if (mode[0] != '1' || mode[1]) throw std::invalid_argument("expected KESTREL_L4_RANK=1");
    return true;
}

struct Input {
    float q[512];
    double mix[4];
};

__global__ void reference(const unsigned char* bytes, Input in, double* out, int count) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= count) return;
    auto key = bytes + size_t(r) * 132;
    float scale = *reinterpret_cast<const float*>(key + 128);
    double dots[4] = {};
    bool valid = isfinite(scale) && scale > 0;
    for (int i = 0; i < 128; ++i) {
        unsigned c = key[i], e = (c >> 3) & 15, m = c & 7;
        valid &= (c & 127) != 127;
        float v = ldexpf(float(e ? m + 8 : m), e ? int(e) - 10 : -9);
        float k = __fmul_rn(c & 128 ? -v : v, scale);
        valid &= isfinite(k);
        for (int h = 0; h < 4; ++h)
            dots[h] = __dadd_rn(dots[h], __dmul_rn(double(k), double(in.q[h * 128 + i])));
    }
    double sum = 0;
    for (int h = 0; h < 4; ++h)
        if (dots[h] > 0) sum = __dadd_rn(sum, __dmul_rn(dots[h], in.mix[h]));
    out[r] = valid ? __ddiv_rn(sum, __dsqrt_rn(512.0)) : __longlong_as_double(0x7ff8000000000000LL);
}

inline void require(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

class Buffer {
    unsigned char* bytes = nullptr;
    double* out = nullptr;
    size_t capacity = 0;
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (bytes) cudaFree(bytes); if (out) cudaFree(out); }

    template<class Row>
    std::vector<double> scores(const std::vector<Row>& rows, const float* q, const double* mix) {
        static_assert(sizeof(Row) == 132 && offsetof(Row, scale) == 128);
        auto n = rows.size();
        if (!n || n > 262144) throw std::invalid_argument("L4 row count");
        if (capacity < n) {
            if (bytes) { require(cudaFree(bytes)); bytes = nullptr; }
            if (out) { require(cudaFree(out)); out = nullptr; }
            capacity = 0;
            size_t size = n < 4096 ? 4096 : n * 2;
            require(cudaMalloc(&bytes, 132 * size));
            require(cudaMalloc(&out, sizeof(double) * size));
            capacity = size;
        }
        Input input;
        for (int i = 0; i < 512; ++i) input.q[i] = q[i];
        for (int h = 0; h < 4; ++h) input.mix[h] = mix ? mix[h] : q[512 + h];
        require(cudaMemcpy(bytes, rows.data(), 132 * n, cudaMemcpyHostToDevice));
        reference<<<(n + 127)/128, 128>>>(bytes, input, out, int(n));
        require(cudaGetLastError());
        std::vector<double> result(n);
        require(cudaMemcpy(result.data(), out, n * sizeof(double), cudaMemcpyDeviceToHost));
        return result;
    }
};
} // namespace l4
