#include "device.hpp"
#include "sm120.hpp"

#include <cuda_fp4.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace device {
void init() {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    require_sm120(prop.major, prop.minor);
    check(cudaSetDevice(0));
}

__device__ float unpack(uint8_t bits, uint8_t exponent) {
    __half v = __nv_cvt_fp4_to_halfraw(bits, __NV_E2M1);
    return exponent == 255 ? nanf("") : ldexpf(__half2float(v), int(exponent) - 127);
}

// One thread per packed byte. Both nibbles share the same E8M0 scale.
__global__ void decode(const uint8_t* packed, const uint8_t* tiled, float2* out,
                       unsigned groups) {
    const unsigned byte = blockIdx.x * blockDim.x + threadIdx.x;
    const auto exponent = tiled[mxfp4_scale_offset(byte, groups)];
    const auto pair = packed[byte];
    out[byte] = make_float2(unpack(pair & 15, exponent), unpack(pair >> 4, exponent));
}

// L4 reference uses a separate copy of the original linear inputs. Do
// not reuse the device scale permutation or the candidate FP4 intrinsic.
__global__ void verify_linear(const uint8_t* raw, const uint8_t* scales,
                              const float* got, unsigned n, unsigned* first) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    unsigned c = (raw[i / 2] >> (4 * (i % 2))) & 15;
    float v = levels[c & 7];
    float expected = ldexpf(c & 8 ? -v : v, int(scales[i / 32]) - 127);
    if (scales[i / 32] == 255 || !isfinite(expected) ||
        __float_as_uint(expected) != __float_as_uint(got[i])) atomicMin(first, i);
}

void verify(const uint8_t* packed, const uint8_t* tiled, const uint8_t* host,
            const uint8_t* linear, unsigned rows, unsigned groups) {
    const auto launch = mxfp4_launch(rows, groups);
    const unsigned count = launch.values;
    Buffer output(count * sizeof(float));
    decode<<<launch.blocks(), Mxfp4Launch::threads>>>(
        packed, tiled, reinterpret_cast<float2*>(output.ptr), groups);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    if (auto* mode = std::getenv("KESTREL_L4_WEIGHTS")) {
        if (std::strcmp(mode, "1")) throw std::invalid_argument("expected KESTREL_L4_WEIGHTS=1");
        Buffer raw(count / 2), scales(count / 32), first(sizeof(unsigned));
        check(cudaMemcpy(raw.ptr, host, count / 2, cudaMemcpyHostToDevice));
        check(cudaMemcpy(scales.ptr, linear, count / 32, cudaMemcpyHostToDevice));
        check(cudaMemcpy(first.ptr, &count, sizeof(count), cudaMemcpyHostToDevice));
        verify_linear<<<(count - 1) / 256 + 1, 256>>>(
            raw.ptr, scales.ptr, reinterpret_cast<const float*>(output.ptr), count,
            reinterpret_cast<unsigned*>(first.ptr));
        check(cudaGetLastError());
        unsigned bad;
        check(cudaMemcpy(&bad, first.ptr, sizeof(bad), cudaMemcpyDeviceToHost));
        if (bad != count)
            throw std::runtime_error("FP4 mismatch or nonfinite at " + std::to_string(bad));
        // Keep the small self-test as a full CPU cross-check.
        if (count > 16384) return;
    }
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
    if (std::getenv("KESTREL_L4_WEIGHTS")) {
        packed.back() ^= 0x10;
        bool caught = false;
        try {
            verify(w.ptr, s.ptr, packed.data(), scales.data(), rows, groups);
        } catch (const std::runtime_error& e) {
            caught = std::string(e.what()) == "FP4 mismatch or nonfinite at 16383";
        }
        if (!caught) throw std::runtime_error("missed last FP4 mismatch");
    }
    check(cudaMemset(s.ptr, 255, 1));
    float2 result;
    Buffer one(sizeof(result));
    decode<<<1, 1>>>(w.ptr, s.ptr, reinterpret_cast<float2*>(one.ptr), groups);
    check(cudaGetLastError());
    check(cudaMemcpy(&result, one.ptr, sizeof(result), cudaMemcpyDeviceToHost));
    if (!std::isnan(result.x) || !std::isnan(result.y))
        throw std::runtime_error("expected E8M0 NaN");
    std::cout << "SM120 E2M1/E8M0 16384 exact, 0xff NaN PASS\n";
}
} // namespace device
