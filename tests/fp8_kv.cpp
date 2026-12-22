#include "fp8_kv.hpp"

#include <array>
#include <limits>
#include <stdexcept>

namespace {
using kestrel::decode_fp8_kv;
using kestrel::encode_fp8_kv;

void check(bool condition) {
    if (!condition) throw std::runtime_error("FP8 KV reference mismatch");
}

template<class T, class F>
void rejects_unchanged(const T& destination, F run) {
    const T before = destination;
    try {
        run();
    } catch (const std::invalid_argument&) {
        check(destination == before);
        return;
    }
    throw std::runtime_error("accepted invalid FP8 KV vector");
}

void levels_and_midpoints() {
    // Enumerate all finite values by walking the spacing between levels.
    std::array<float, 127> level{};
    float step = 0x1p-9f;
    for (int i = 1; i <= 126; ++i) {
        if (i > 16 && i % 8 == 1) step *= 2;
        level[i] = level[i - 1] + step;
    }
    check(level[8] == 0x1p-6f && level[56] == 1 && level[126] == 448);
    std::array<float, 128> input{}, restored{};
    std::array<std::uint8_t, 128> bytes{};
    for (int sign : {0, 128}) {
        for (int i = 0; i <= 126; ++i) input[i] = sign ? -level[i] : level[i];
        check(encode_fp8_kv(input, bytes) == 1);
        decode_fp8_kv(bytes, 1, restored);
        for (int i = 0; i <= 126; ++i) {
            check(bytes[i] == sign + i);
            check(restored[i] == input[i] && std::signbit(restored[i]) == bool(sign));
        }
        // Keep lane 126 at +/-448 to pin the scale while probing every tie.
        for (int side : {-1, 0, 1}) {
            for (int i = 0; i < 126; ++i) {
                float mid = (level[i] + level[i+1]) * .5f;
                if (side) mid = std::nextafter(mid, side < 0 ? level[i] : level[i+1]);
                input[i] = sign ? -mid : mid;
            }
            check(encode_fp8_kv(input, bytes) == 1);
            for (int i = 0; i < 126; ++i)
                check(bytes[i] == sign + i + (side == 0 ? i % 2 : int(side > 0)));
        }
    }
}

void vector_scales() {
    std::array<float, 256> input{}, restored{};
    std::array<std::uint8_t, 256> bytes{};
    input.back() = -0.f;
    check(encode_fp8_kv(input, bytes) == 1);
    check(bytes.front() == 0 && bytes.back() == 128);
    for (float peak : {672.f, std::numeric_limits<float>::max(), 448.f * 0x1p-149f}) {
        input.front() = peak * .5f;
        input.back() = -peak;
        const float scale = encode_fp8_kv(input, bytes);
        check(scale > 0 && scale == peak / 448.f);
        check(bytes.front() == 118 && bytes.back() == 254);
        decode_fp8_kv(bytes, scale, restored);
        check(input == restored);
    }
}

void invalid_vectors() {
    using limits = std::numeric_limits<float>;
    std::array<float, 256> input{}, output{};
    std::array<std::uint8_t, 256> bytes{};
    bytes.fill(42);
    output.fill(12.f);
    for (float value : {limits::infinity(), -limits::infinity(), limits::quiet_NaN(),
                        limits::denorm_min(), 465.f * limits::denorm_min()}) {
        input.back() = value;
        rejects_unchanged(bytes, [&] { encode_fp8_kv(input, bytes); });
    }
    // A subnormal scale can put the peak exactly on the last finite tie.
    input.back() = 464.f * limits::denorm_min();
    check(encode_fp8_kv(input, bytes) == limits::denorm_min());
    check(bytes.back() == 126);
    input.back() = 0;
    for (float scale : {0.f, -1.f, limits::infinity(), limits::quiet_NaN()})
        rejects_unchanged(output, [&] { decode_fp8_kv(bytes, scale, output); });
    bytes.fill(0);
    for (std::uint8_t code : {127, 255}) {
        bytes.back() = code;
        rejects_unchanged(output, [&] { decode_fp8_kv(bytes, 1, output); });
    }
    bytes.back() = 126;
    rejects_unchanged(output, [&] { decode_fp8_kv(bytes, limits::max(), output); });
    for (int length : {0, 127, 128, 255}) {
        auto target = std::span(bytes).first(length);
        rejects_unchanged(bytes, [&] { encode_fp8_kv(input, target); });
        rejects_unchanged(output, [&] { decode_fp8_kv(target, 1, output); });
        if (length != 128) {
            rejects_unchanged(bytes, [&] { encode_fp8_kv(std::span(input).first(length), target); });
            rejects_unchanged(output, [&] { decode_fp8_kv(target, 1, std::span(output).first(length)); });
        }
    }
}
} // namespace

int main() {
    levels_and_midpoints();
    vector_scales();
    invalid_vectors();
}
