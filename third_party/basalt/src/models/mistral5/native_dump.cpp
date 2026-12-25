// Host-only KESTREL_NATIVE_DUMP writer. No CUDA, no kernel math.
#include "models/mistral5/native_dump.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::models::mistral5 {

const char* native_dump_dir() {
    const char* dir = std::getenv("KESTREL_NATIVE_DUMP");
    if (!dir || dir[0] == '\0') return nullptr;
    return dir;
}

bool native_dump_enabled() { return native_dump_dir() != nullptr; }

const char* native_dump_kv_suffix(int kv_fmt) {
    if (kv_fmt == 0) return "fp8";   // KvFmt::Fp8
    if (kv_fmt == 1) return "i8";    // KvFmt::Int8
    if (kv_fmt == 2) return "bf16";  // KvFmt::Bf16
    if (kv_fmt == 3) return "f32";   // KvFmt::Fp32
    return nullptr;
}

bool native_dump_dense_sel(std::int32_t* sel, int top_k, int pos) {
    if (!sel || top_k <= 0 || pos < 0) return false;
    const int n = pos + 1;
    if (n > top_k) return false;
    for (int i = 0; i < n; ++i) sel[i] = i;
    for (int i = n; i < top_k; ++i) sel[i] = -1;
    return true;
}

bool native_dump_write(const char* dir, const char* name, const void* data, std::size_t nbytes,
                       std::size_t expected) {
    if (!dir || dir[0] == '\0' || !name || name[0] == '\0') return false;
    if (std::strchr(name, '/') || std::strchr(name, '\\')) return false;
    if (!data || nbytes == 0) return false;
    if (expected != 0 && nbytes != expected) return false;

    char path[768];
    const int n = std::snprintf(path, sizeof path, "%s/%s", dir, name);
    if (n < 0 || (std::size_t) n >= sizeof path) return false;

    std::FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    const std::size_t wrote = std::fwrite(data, 1, nbytes, f);
    const int closed = std::fclose(f);
    if (wrote != nbytes || closed != 0) {
        std::remove(path);
        return false;
    }
    return true;
}

float native_dump_fp16_to_fp32(std::uint16_t bits) {
    const std::uint32_t sign = (std::uint32_t) (bits >> 15) & 1u;
    const std::uint32_t exp = (std::uint32_t) (bits >> 10) & 0x1fu;
    const std::uint32_t mant = (std::uint32_t) bits & 0x3ffu;
    std::uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign << 31;
        } else {
            // Subnormal half: value = mant * 2^-24. Normalize until the leading 1 sits in bit 10,
            // starting from the unbiased min-normal exponent -14 (biased FP32 113).
            std::uint32_t m = mant;
            std::uint32_t e = 127 - 14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            out = (sign << 31) | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        out = (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.f;
    std::memcpy(&f, &out, sizeof f);
    return f;
}

bool native_dump_decode_q8_1(const void* q8, std::size_t q8_bytes, float* out, std::size_t n) {
    if (!q8 || !out || n == 0 || (n % (std::size_t) kNativeDumpQ8K) != 0) return false;
    const std::size_t blocks = n / (std::size_t) kNativeDumpQ8K;
    if (q8_bytes != blocks * kNativeDumpQ8BlockBytes) return false;
    const auto* bytes = static_cast<const std::uint8_t*>(q8);
    for (std::size_t b = 0; b < blocks; ++b) {
        const std::uint8_t* blk = bytes + b * kNativeDumpQ8BlockBytes;
        const std::uint16_t d_bits = (std::uint16_t) blk[0] | ((std::uint16_t) blk[1] << 8);
        const float d = native_dump_fp16_to_fp32(d_bits);
        const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 4);
        float* dst = out + b * (std::size_t) kNativeDumpQ8K;
        for (int i = 0; i < kNativeDumpQ8K; ++i) dst[i] = d * (float) qs[i];
    }
    return true;
}

bool native_dump_plan_covers_slots(const std::int32_t* dst, int n_entries, int n_used) {
    if (!dst || n_entries <= 0 || n_used <= 0 || n_entries != n_used) return false;
    std::vector<char> seen((std::size_t) n_used, 0);
    for (int e = 0; e < n_entries; ++e) {
        const int slot = dst[e];
        if (slot < 0 || slot >= n_used || seen[(std::size_t) slot]) return false;
        seen[(std::size_t) slot] = 1;
    }
    return true;
}

bool native_dump_scatter_slots(const float* entries, const std::int32_t* dst, int n_entries, int n_used, int width,
                               float* slots) {
    if (!entries || !dst || !slots || n_entries <= 0 || n_used <= 0 || width <= 0) return false;
    std::vector<char> seen((std::size_t) n_used, 0);
    for (int e = 0; e < n_entries; ++e) {
        const int slot = dst[e];
        if (slot < 0 || slot >= n_used || seen[(std::size_t) slot]) return false;
        seen[(std::size_t) slot] = 1;
        std::memcpy(slots + (std::size_t) slot * (std::size_t) width, entries + (std::size_t) e * (std::size_t) width,
                    (std::size_t) width * sizeof(float));
    }
    for (int s = 0; s < n_used; ++s)
        if (!seen[(std::size_t) s]) return false;
    return true;
}

bool native_dump_gateless_w1(const float* gate, const float* up, int n_entries, int n_ff, float* w1) {
    if (!gate || !up || !w1 || n_entries <= 0 || n_ff <= 0 || (n_ff % 2) != 0) return false;
    const int half = n_ff / 2;
    for (int e = 0; e < n_entries; ++e) {
        float* row = w1 + (std::size_t) e * (std::size_t) n_ff;
        const float* g = gate + (std::size_t) e * (std::size_t) half;
        const float* u = up + (std::size_t) e * (std::size_t) half;
        std::memcpy(row, g, (std::size_t) half * sizeof(float));
        std::memcpy(row + half, u, (std::size_t) half * sizeof(float));
    }
    return true;
}

void native_dump_relu2(const float* x, float* y, std::size_t n, float cap) {
    if (!x || !y || n == 0 || !(cap > 0.f)) return;
    for (std::size_t i = 0; i < n; ++i) {
        const float t = cap * std::tanh(x[i] / cap);
        const float r = t > 0.f ? t : 0.f;
        y[i] = r * r;
    }
}

}  // namespace basalt::models::mistral5
