#include "fp8_kv.hpp"
#include "kv_page_codec.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>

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
        // Reuse the same codes across rows, including signed underflow.
        for (float scale : {1.f / 448, std::numeric_limits<float>::denorm_min(), 1.25f}) {
            decode_fp8_kv(bytes, scale, restored);
            for (int i = 0; i <= 126; ++i) {
                check(restored[i] == input[i] * scale);
                check(std::signbit(restored[i]) == bool(sign));
            }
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

// Cross-check the codec against the six physical planes, independently of
// locate(). These magnitudes are exactly representable with power-of-two scales.
void page_round_trip() {
    static_assert(sizeof(float) == 4 && kestrel::kPageBytes == 83456);
    std::array<std::uint8_t, 83456> page{};
    constexpr std::size_t length = 262144;
    for (unsigned i = 0; i < 128; ++i) {
        kestrel::KvRow row;
        row.k.fill(448);
        row.v.fill(-224);
        row.dsa.fill(112);
        row.k[i] = 0;
        kestrel::store_row(page, 16383, i / 16, length - 16 + i % 16, length, row);
    }
    for (unsigned i = 0; i < 128; ++i) {
        const auto row = kestrel::load_row(page, 16383, i / 16, length - 16 + i % 16, length);
        for (unsigned j = 0; j < 256; ++j) {
            check(row.k[j] == (i == j ? 0 : 448) && row.v[j] == -224);
            check(page[i * 256 + j] == (i == j ? 0 : 126));
            check(page[32768 + i * 256 + j] == 254);
        }
        for (unsigned j = 0; j < 128; ++j)
            check(row.dsa[j] == 112 && page[65536 + i * 128 + j] == 126);
        for (unsigned plane = 0; plane < 3; ++plane) {
            float scale;
            std::memcpy(&scale, page.data() + 81920 + plane * 512 + i * 4, 4);
            check(scale == std::ldexp(1.f, -int(plane)));
        }
    }
    std::fill_n(page.end() - 4, 4, 0);
    rejects_unchanged(page, [&] {
        kestrel::load_row(page, 16383, 7, length - 1, length);
    });
}

void reject_first_bad_lane() {
    std::array<std::uint8_t, 256> codes{};
    std::array<float, 256> output{};
    output.fill(7.f);
    for (unsigned width : {128, 256}) {
        for (unsigned i = 0; i + 1 < width; ++i) {
            for (bool nan_first : {false, true}) {
                codes.fill(0);
                codes[i] = nan_first ? 255 : 126;
                codes[i + 1] = nan_first ? 254 : 127;
                rejects_unchanged(output, [&] {
                    try {
                        decode_fp8_kv(std::span(codes).first(width), std::numeric_limits<float>::max(),
                                      std::span(output).first(width));
                    } catch (const std::invalid_argument& e) {
                        check(std::string_view(e.what()) == (nan_first ? "NaN in FP8 KV vector"
                                                                       : "FP8 KV result overflow"));
                        throw;
                    }
                });
            }
        }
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
    page_round_trip();
    reject_first_bad_lane();
    invalid_vectors();
}
