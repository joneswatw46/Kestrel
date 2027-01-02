// Host-side validation of actual CUDA launches from the synthetic Nano fixture.
#pragma once

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/exl3_core.hpp"
#include "basalt/kernels/exl3_tile.hpp"
#include "../third_party/basalt/tests/kernels/exl3_reference.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace exl3_ab {
namespace bk = basalt::kernels;
namespace exp = bk::exl3_core;

inline void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

inline void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

inline void select(const char* name) {
#ifdef _WIN32
    require(!_putenv_s("KESTREL_EXL3_CORE", name ? name : ""), "set core mode");
#else
    require(!(name ? setenv("KESTREL_EXL3_CORE", name, 1) : unsetenv("KESTREL_EXL3_CORE")), "set core mode");
#endif
}

// Record the actual host stub passed to CUDA. Short slots 0..1 identify
// one/two bands, pipeline slots 2..6 identify the five row capacities.
struct Trace {
    static inline const void* functions[2][2][7]{};
    static inline unsigned mask[2][2]{};
    static inline int waves = 0;
    static inline const void* wave_fn = nullptr;

    static void wave(const void* fn, const bk::exl3_tile::Bucket& page, int x, int threads, int shared) {
        unsigned coverage = 0;
        int largest = 0;
        for (int i = 0; i < page.size; ++i) {
            const int rows = page.segments[i].count;
            require(rows > 0 && rows <= 320, "mixed segment size");
            const int strips = (rows + 63) / 64;
            largest = std::max(largest, strips);
            coverage |= 1u << (1 + strips);
        }
        require(fn && (!wave_fn || wave_fn == fn) && (coverage & (coverage - 1)) &&
                x == 6 && threads == 512 && shared == 59392 + largest * 8192, "mixed grid");
        if (!wave_fn) {
            const char* name = nullptr;
            cudaFuncAttributes a{};
            check(cudaFuncGetName(&name, fn));
            check(cudaFuncGetAttributes(&a, fn));
            require(name && std::strstr(name, "wave_down") && a.numRegs <= 128, "mixed identity");
            std::printf("EXL3 core kernel=wave_down symbol=%s regs=%d local_B=%zu static_B=%zu\n",
                        name, a.numRegs, a.localSizeBytes, a.sharedSizeBytes);
            wave_fn = fn;
        }
        ++waves;
        mask[1][0] |= coverage;  // capacity coverage only, no homogeneous stubs recorded
        std::printf("EXL3 core wave=%d grid=%dx%d threads=%d dynamic_B=%d coverage=%x\n",
                    waves, x, page.size, threads, shared, coverage);
    }

    static void record(const void* fn, bool candidate, bool up, int bands, int rows, int dynamic) {
        const int slot = bands ? bands - 1 : 1 + rows / 64;
        auto& prior = functions[candidate][up][slot];
        require(fn && fn != wave_fn && fn != functions[!candidate][up][slot] && (!prior || fn == prior), "wrong kernel identity");
        mask[candidate][up] |= 1u << slot;
        if (!prior) {
            cudaFuncAttributes attr{};
            check(cudaFuncGetAttributes(&attr, fn));
            std::printf("EXL3 core kernel=%s candidate=%d projection=%s bands=%d capacity=%d "
                        "regs=%d local_B=%zu static_B=%zu dynamic_B=%d\n",
                        bands ? "mul1" : "pipeline", int(candidate), up ? "up" : "down", bands, rows,
                        attr.numRegs, attr.localSizeBytes, attr.sharedSizeBytes, dynamic);
            require(dynamic <= 98 * 1024, "pipeline dynamic shared limit");
            prior = fn;
        }
    }

    static void reset() { waves = 0; std::memset(mask, 0, sizeof(mask)); }
    Trace() {
        reset();
        exp::observe = record;
        bk::exl3_tile::observe_wave = wave;
    }
    ~Trace() {
        exp::observe = nullptr;
        bk::exl3_tile::observe_wave = nullptr;
    }

    void verify(int mode, unsigned short_up, unsigned short_down, unsigned buckets) const {
        for (int up : {0, 1}) {
            const unsigned small = up ? short_up : short_down;
            const unsigned enabled = ((mode & 1) ? small : 0) | ((mode & 2) ? buckets : 0);
            require(mask[1][up] == enabled && mask[0][up] == ((small | buckets) ^ enabled), "unexpected launch mask");
        }
    }
};

// The ten-group decode capture must contain exactly the warmed short
// stubs, paired up then single down. Defer every check until capture ends.
struct DecodeCapture {
    static inline int launches;
    static inline bool matched;

    static void record(const void* fn, bool candidate, bool up, int bands, int rows, int dynamic) noexcept {
        const bool expect_up = launches++ == 0;
        const int expected_bands = expect_up ? 2 : 1;
        matched &= candidate && up == expect_up && bands == expected_bands && !rows && !dynamic &&
                   fn && fn == Trace::functions[1][expect_up][expected_bands - 1];
    }

    DecodeCapture() {
        const auto up = Trace::functions[1][1][1], down = Trace::functions[1][0][0];
        require(up && down && up != down, "missing or aliased short graph kernels");
        launches = 0;
        matched = true;
        exp::observe = record;
    }
    ~DecodeCapture() { exp::observe = nullptr; }
    void verify() const { require(matched && launches == 2, "wrong short graph capture"); }
};

// No CUDA queries inside capture. Compare actual launch stubs after
// EndCapture, including both directions of the dynamic v8 control.
struct V8Trace {
    static inline const void* known[2][2]{};
    static inline const void* seen[2]{};
    static inline int count;
    static inline bool valid, expected;

    static void record(const void* fn, bool candidate, bool up, int warps, int rows, int dynamic) noexcept {
        valid &= count++ == (up ? 0 : 1) && expected == candidate && fn &&
                 warps == (up ? 6 : 4) && !rows && !dynamic;
        seen[up] = fn;
    }
    explicit V8Trace(bool fixed) {
        expected = fixed;
        count = 0;
        valid = true;
        exp::observe = record;
    }
    ~V8Trace() { exp::observe = nullptr; }
    void verify() const {
        require(valid && count == 2 && seen[0] != seen[1], "v8 launch order");
        for (int up : {1, 0}) {
            auto& fn = known[expected][up];
            require(seen[up] != known[!expected][up] && (!fn || fn == seen[up]), "v8 kernel identity");
            if (fn) continue;
            fn = seen[up];
            cudaFuncAttributes a{};
            check(cudaFuncGetAttributes(&a, fn));
            std::printf("EXL3 core kernel=v8 candidate=%d projection=%s warps=%d fn=%p regs=%d local_B=%zu "
                        "static_B=%zu dynamic_B=0\n", int(expected), up ? "up" : "down", up ? 6 : 4,
                        fn, a.numRegs, a.localSizeBytes, a.sharedSizeBytes);
        }
    }
};

inline void identical(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), "bitwise mismatch");
}

template<class T>
inline double l2(const std::vector<T>& ref, const std::vector<float>& got) {
    require(ref.size() == got.size(), "reference length");
    double err = 0, norm = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double delta = double(got[i]) - ref[i];
        err += delta * delta;
        norm += double(ref[i]) * ref[i];
    }
    require(norm > 0 && std::isfinite(norm) && err <= 4e-6 * norm, "relative L2");
    return std::sqrt(err / norm);
}

// FP64 normalized transforms on the CPU, with the product's BF16 clamp.
// Retain only the 24 output rows per expert. Both decoded matrices
// are temporary and released before the next expert is generated.
using ShortRefs = std::array<std::vector<double>, 10>;
inline constexpr int expert_stride = 23;
inline std::vector<double> reference(const std::vector<uint16_t>& blob, const std::vector<float>& x, int up_type = 166) {
    constexpr int d = 768, f = 4096;
    const auto* bytes = reinterpret_cast<const uint8_t*>(blob.data());
    const auto* scales = bytes + 2 * blob.size() - 4 * (d + f);
    std::vector<float> a(d * f), b(d * f);
    std::vector<double> result(24 * d);
    bk::cpu::exl3_dequant_inner(up_type, bytes, d, f, a.data());
    bk::cpu::exl3_dequant_inner(166, scales - d * f * 3 / 8, f, d, b.data());
    std::vector<double> input(d), hidden(f), out(d);
    for (int t = 0; t < 24; ++t) {
        std::copy_n(x.data() + t * d, d, input.data());
        exl3_reference::matrix_d(a, scales, scales + 2 * d, d, f, input.data(), hidden.data());
        for (auto& v : hidden) {
            const float c = bk::f32_from_bf16(bk::bf16_from_f32(float(16 * std::tanh(v / 16))));
            v = c > 0 ? c * c : 0;
        }
        exl3_reference::matrix_d(b, scales + 2 * (d + f), scales + 2 * (d + 2 * f), f, d, hidden.data(), out.data());
        std::copy(out.begin(), out.end(), result.data() + t * d);
    }
    return result;
}

struct Output {
    float* base;
    size_t n;
    cudaStream_t st;
    static constexpr int guard = 256;
    float* data() const { return base + guard; }
    void poison() const { check(cudaMemsetAsync(base, 0xff, (n + 2 * guard) * sizeof(float), st)); }
    std::vector<float> read() const {
        check(cudaStreamSynchronize(st));
        std::vector<float> y(n);
        check(cudaMemcpy(y.data(), data(), n * sizeof(float), cudaMemcpyDeviceToHost));
        for (const auto* p : {base, data() + n}) {
            std::array<unsigned char, guard * sizeof(float)> bytes{};
            check(cudaMemcpy(bytes.data(), p, bytes.size(), cudaMemcpyDeviceToHost));
            for (auto b : bytes) require(b == 0xff, "output canary");
        }
        for (float v : y) require(std::isfinite(v), "missing or non-finite output");
        return y;
    }
};

inline constexpr const char* modes[] = {nullptr, "short", "pipeline", "both", "unknown"};

template<class Invoke>
void bench(const char* label, int rows, const Output& out, Invoke invoke, const std::vector<float>& baseline,
           exp::Mode* session_mode = nullptr) {
    // Correctness and all warm-ups already ran. No observers, transfers
    // or mode changes inside the event interval.
    cudaEvent_t start{}, end{};
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    float times[4][7];
    for (int round = 0; round < 7; ++round) {
        for (int i = 0; i < 4; ++i) {
            const int k = (round + i) % 4;
            select(modes[k]);
            if (session_mode) *session_mode = exp::requested();
            out.poison();
            check(cudaEventRecord(start, out.st));
            invoke();
            check(cudaEventRecord(end, out.st));
            check(cudaEventSynchronize(end));
            check(cudaEventElapsedTime(&times[k][round], start, end));
            require(std::isfinite(times[k][round]) && times[k][round] > 0, "elapsed time");
            if (round == 6) identical(baseline, out.read());
        }
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    for (auto& sample : times) std::sort(sample, sample + 7);
    std::printf("EXL3 core case=%s rows=%d rounds=7 median_ms default=%.6f short=%.6f pipeline=%.6f both=%.6f\n",
                label, rows, times[0][3], times[1][3], times[2][3], times[3][3]);
    select(nullptr);
}
}  // namespace exl3_ab
