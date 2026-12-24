#pragma once
#include "checkpoint.hpp"
#include "tp1.hpp"
#include "sm120.hpp" // same directory for both CUDA entry points

#include <string_view>

namespace kestrel::native {
// Checkpoint owns metadata. The caller owns the immutable device allocation.
// Both projections are row major. MXFP4 stores the even column in the low
// nibble, followed by the odd column, with one UE8M0 per 32 columns.
enum class Projection { expand, reduce };
struct Shape {
    unsigned rows, columns;
    constexpr unsigned packed_stride() const { return columns / 2; }
    constexpr unsigned scale_stride() const { return columns / 32; }
};
constexpr Shape shape(Projection p) {
    switch (p) {
    case Projection::expand: return {4096, 768};
    case Projection::reduce: return {768, 4096};
    }
    throw std::invalid_argument("unknown projection");
}

struct ExpertView {
    const std::uint8_t* packed;
    const std::uint8_t* scales;
};
struct Expert {
    ExpertView expand, reduce;
};

constexpr int max_chunk = 8;
constexpr int curve_limit = 8192;
constexpr unsigned routed_layers = 28, expert_count = 512;
constexpr unsigned selected_count = 10;
constexpr unsigned long long table_bytes = routed_layers * expert_count * sizeof(Expert);

struct Config {
    int chunk;
    DeviceBudget budget;
};

// Inputs come from the validated params/index pair, ResidentLayout and the
// current device. Avoid an allocation probe that can consume the reservation.
inline Config configure(int major, int minor, bool integrated, std::string_view pattern,
                        size_t prompt, DeviceBudget base, std::uint64_t free,
                        std::uint64_t fixed, std::uint64_t per_row, bool curve = false) {
    device::require_sm120(major, minor);
    if (integrated || pattern.size() != 72 || !prompt || prompt > (curve ? curve_limit : 2048u) ||
        !base.weights || !base.reserve || !per_row ||
        std::count(pattern.begin(),pattern.end(),'M') != 32 ||
        std::count(pattern.begin(),pattern.end(),'*') != 8 ||
        std::count(pattern.begin(),pattern.end(),'E') != routed_layers ||
        std::count(pattern.begin(),pattern.end(),'-') != 4)
        throw std::invalid_argument("unsupported Native model or device");
    for (size_t i = 0; i < pattern.size(); ++i)
        if ((pattern[i] == 'E' || pattern[i] == '-') &&
            (!i || (pattern[i-1] != 'M' && pattern[i-1] != '*')))
            throw std::invalid_argument("unpaired Nano stage");
    base.workspace = sum_device_bytes({base.workspace, table_bytes, fixed});
    base.check_resident_capacity(free);
    const auto fit = std::min<std::uint64_t>((free - base.required()) / per_row, prompt);
    if (!fit) throw std::runtime_error("Native row exceeds VRAM");
    const auto rows = std::min<std::uint64_t>(max_chunk, fit);
    base.workspace += rows * per_row;
    return {static_cast<int>(rows), base};
}

inline void matrix(const Tensor& t, std::string_view dtype, unsigned rows, unsigned cols) {
    if (!rows || !cols || t.dtype != dtype || (dtype != "BF16" && dtype != "U8") ||
        t.shape.size() != 2 || t.shape[0] != rows || t.shape[1] != cols ||
        t.size != device_byte_product({rows, cols, dtype == "BF16" ? 2u : 1u}))
        throw std::invalid_argument("invalid Native matrix");
}

inline void validate_pair(const std::string& name, Projection p,
                          const Tensor& weight, const Tensor& scale) {
    const auto dims = shape(p);
    if (!name.ends_with(p == Projection::expand ? ".w1.weight" : ".w2.weight") ||
        weight.scale != name + "_scale" || !scale.scale.empty())
        throw std::invalid_argument("invalid expert scale binding");
    matrix(weight, "U8", dims.rows, dims.packed_stride());
    matrix(scale, "U8", dims.rows, dims.scale_stride());
}

// No implicit switch from the reference/diagnostic modes. Short TP1 only.
inline void require_request(std::span<const int> ids, int outputs, bool tracing,
                            Tp1 = Tp1{}, bool curve = false) {
    const size_t limit = curve ? curve_limit : 2048;
    if (ids.empty() || ids.size() > limit || outputs < 1 || (curve && outputs != 1) ||
        size_t(outputs - 1) > limit - ids.size() || tracing ||
        std::any_of(ids.begin(), ids.end(), [](int id){ return id < 0 || id >= 262144; }))
        throw std::invalid_argument("invalid Native TP1 text length, output or trace");
}

// Stable greedy order is defined on the same FP32 boundary as Reference.
// Device code must also reject nonfinite values before publishing a token.
struct Choice {
    float score;
    int id;
};
#ifdef __CUDACC__
__host__ __device__
#endif
inline Choice best(Choice a, Choice b) {
    return (b.score > a.score || (b.score == a.score && b.id < a.id)) ? b : a;
}
} // namespace kestrel::native
