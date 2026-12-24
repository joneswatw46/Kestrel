#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace kestrel {
namespace fp8_kv_detail {
inline void check_width(std::size_t input, std::size_t output) {
    if ((input != 128 && input != 256) || input != output)
        throw std::invalid_argument("expected one Nano DSA or KV vector");
}

// E4M3FN has a 2^-9 step for subnormals and three fraction bits elsewhere.
// Round in units of the current step. A carry into the next exponent also
// advances the byte encoding by one. 464 is the last tie rounding to 448.
inline std::uint8_t encode(float value) {
    const float mag = std::abs(value);
    if (!(mag <= 464.f))
        throw std::invalid_argument("FP8 KV scale would saturate E4M3");
    const int exponent = mag < 0x1p-6f ? -6 : std::ilogb(mag);
    const float units = std::ldexp(mag, 3 - exponent);
    int rounded = static_cast<int>(units);
    const float remainder = units - rounded;
    if (remainder > .5f || (remainder == .5f && (rounded & 1))) ++rounded;
    return static_cast<std::uint8_t>((std::signbit(value) ? 128 : 0)
                                     + (exponent + 6) * 8 + rounded);
}

inline float level(std::uint8_t code) {
    // A causal rank audit decodes every visible key on each query.
    // Tabulate exact multiples of 2^-9, leaving each row's scale separate.
    static constexpr auto levels = [] {
        std::array<float, 256> table{};
        for (int mag = 0; mag < 127; ++mag) {
            const int exponent = mag >> 3;
            const int units = exponent == 0 ? mag : (8 + (mag & 7)) << (exponent - 1);
            table[mag] = float(units) * 0x1p-9f;
            table[mag + 128] = -table[mag];
        }
        table[127] = table[255] = std::numeric_limits<float>::quiet_NaN();
        return table;
    }();
    return levels[code];
}

inline float decode(std::uint8_t code) {
    if ((code & 127) == 127) throw std::invalid_argument("NaN in FP8 KV vector");
    return level(code);
}
} // namespace fp8_kv_detail

// CPU reference for one K, V or DSA key. Return the FP32 dequantization
// scale separately for the page's scale plane. Publish only complete vectors.
inline float encode_fp8_kv(std::span<const float> input, std::span<std::uint8_t> output) {
    fp8_kv_detail::check_width(input.size(), output.size());
    float peak = 0;
    for (float value : input) {
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite FP8 KV input");
        peak = std::max(peak, std::abs(value));
    }
    const float scale = peak == 0 ? 1.f : peak / 448.f;
    if (scale == 0) throw std::invalid_argument("FP8 KV scale underflow");

    std::array<std::uint8_t, 256> bytes;
    for (std::size_t i = 0; i < input.size(); ++i)
        bytes[i] = fp8_kv_detail::encode(input[i] / scale);
    std::copy_n(bytes.begin(), input.size(), output.begin());
    return scale;
}

inline void decode_fp8_kv(std::span<const std::uint8_t> input, float scale, std::span<float> output) {
    fp8_kv_detail::check_width(input.size(), output.size());
    if (!(scale > 0) || !std::isfinite(scale))
        throw std::invalid_argument("invalid FP8 KV scale");

    std::array<float, 256> values;
    // Check the whole row without a branch per lane. On rejection, report
    // the first invalid code or overflow before publishing any output.
    bool invalid = false;
    for (std::size_t i = 0; i < input.size(); ++i) {
        values[i] = fp8_kv_detail::level(input[i]) * scale;
        invalid |= !std::isfinite(values[i]);
    }
    if (invalid) {
        for (float value : std::span(values).first(input.size()))
            if (!std::isfinite(value))
                throw std::invalid_argument(std::isnan(value) ? "NaN in FP8 KV vector"
                                                              : "FP8 KV result overflow");
    }
    std::copy_n(values.begin(), input.size(), output.begin());
}
} // namespace kestrel
