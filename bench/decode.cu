#include "device.hpp"

#include <cuda_fp4.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

namespace device {
void init() {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 0) throw std::runtime_error("requires SM120");
    check(cudaSetDevice(0));
}

// One block of 32 logical values shares one exponent. FP4 is low nibble first.
__global__ void decode(const uint8_t* packed, const uint8_t* tiled, float* out,
                       unsigned count, unsigned groups) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned r = i / 32 / groups, g = (i / 32) % groups;
    unsigned tile = (r / 128) * (groups / 4) + g / 4;
    unsigned offset = tile * 512 + (r % 32) * 16 + (r / 32 % 4) * 4 + g % 4;
    auto exponent = tiled[offset];
    auto bits = (packed[i / 2] >> (4 * (i % 2))) & 15;
    __half v = __nv_cvt_fp4_to_halfraw(bits, __NV_E2M1);
    out[i] = exponent == 255 ? nanf("") : ldexpf(__half2float(v), int(exponent) - 127);
}

void verify(const uint8_t* packed, const uint8_t* tiled, const uint8_t* host,
            const uint8_t* linear, unsigned rows, unsigned groups) {
    const unsigned count = rows * groups * 32;
    Buffer output(count * sizeof(float));
    decode<<<(count + 255) / 256, 256>>>(packed, tiled, reinterpret_cast<float*>(output.ptr),
                                         count, groups);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    std::vector<float> actual(count);
    check(cudaMemcpy(actual.data(), output.ptr, count * sizeof(float), cudaMemcpyDeviceToHost));
    constexpr float table[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    for (unsigned i = 0; i < count; ++i) {
        auto code = i % 2 ? host[i / 2] >> 4 : host[i / 2] & 15;
        float v = table[code & 7];
        float ref = std::ldexp(code & 8 ? -v : v, int(linear[i / 32]) - 127);
        if (linear[i / 32] == 255 || !std::isfinite(ref) ||
            std::memcmp(&ref, &actual[i], sizeof(float)) != 0)
            throw std::runtime_error("FP4 mismatch or nonfinite at " + std::to_string(i));
    }
}

void self_test() {
    init();
    constexpr unsigned rows = 128, groups = 4;
    std::vector<uint8_t> packed(rows * groups * 16), scales(rows * groups), tiled(scales.size());
    for (size_t i = 0; i < packed.size(); ++i) packed[i] = i % 256;
    packed[0] = 0x21;
    packed[1] = 0xe7;
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned g = 0; g < groups; ++g) {
            auto e = (r == 127 && g == 3) ? 0 : 127 + (r + g) % 4;
            scales[r * 4 + g] = e;
            tiled[(r % 32 * 4 + r / 32) * 4 + g] = e;
        }
    Buffer w(packed.size()), s(tiled.size());
    check(cudaMemcpy(w.ptr, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(s.ptr, tiled.data(), tiled.size(), cudaMemcpyHostToDevice));
    verify(w.ptr, s.ptr, packed.data(), scales.data(), rows, groups);
    check(cudaMemset(s.ptr, 255, 1));
    float result;
    Buffer one(sizeof(result));
    decode<<<1, 1>>>(w.ptr, s.ptr, reinterpret_cast<float*>(one.ptr), 1, groups);
    check(cudaGetLastError());
    check(cudaMemcpy(&result, one.ptr, sizeof(result), cudaMemcpyDeviceToHost));
    if (!std::isnan(result)) throw std::runtime_error("expected E8M0 NaN");
    std::cout << "SM120 E2M1/E8M0 16384 exact, 0xff NaN PASS\n";
}
} // namespace device
