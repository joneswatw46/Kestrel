#pragma once
#include "native.hpp"
#include <climits>

namespace kestrel::native {
// Offsets in elements. A projection can fill a slice of each packed row.
inline int projection_pitch(int rows, int channels, int pitch) {
    if (!pitch) pitch = channels;
    if (rows < 1 || rows > max_chunk || channels < 1 || pitch < channels ||
        rows - 1 > (INT_MAX - channels) / pitch)
        throw std::invalid_argument("invalid projection pitch");
    return pitch;
}

// Six independent projections share a scratch loan. Only advance updates
// causal state. The returned matrix is consumed before the next expert group.
template<int Q, int K, int V, int Out, int Heads, int Steps>
struct DeltaTile {
    static constexpr int qkv = Q + K + V;
    static constexpr int ab = Heads * (1 + Steps);
    static constexpr int per_row = qkv + Out + ab + Out;

    template<class Layer, class Project, class Advance>
    static double* run(int n, double* base, std::size_t capacity, const Layer& w,
                       Project project, Advance advance) {
        if (!base || n < 2 || n > max_chunk || capacity / per_row < std::size_t(n))
            throw std::invalid_argument("invalid DeltaProduct tile");
        auto* gate = base + n*qkv;
        auto* terms = gate + n*Out;
        auto* mixed = terms + n*ab;
        project(w.wq, base, Q, qkv);
        project(w.wk, base + Q, K, qkv);
        project(w.wv, base + Q + K, V, qkv);
        project(w.gate, gate, Out, Out);
        project(w.decay, terms, Heads, ab);
        project(w.beta, terms + Heads, Heads*Steps, ab);
        for (int i = 0; i < n; ++i)
            advance(base + i*qkv, gate + i*Out, terms + i*ab, mixed + i*Out);
        return mixed;
    }
};
} // namespace kestrel::native
