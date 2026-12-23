#pragma once
#include "native_table.cuh"
#include "native_linear.cuh"
#include "native_reduce.cuh"
#include "moe.cuh"
#include <map>
#include <ostream>
#include <string>

namespace sm120_native {
using Picks = text::Routing<double>;
static_assert(text::experts == expert_count && text::selected == selected_count);
static_assert(text::latent == shape(Projection::expand).columns &&
              text::expert_hidden == shape(Projection::expand).rows);

__global__ void top(const double* logits, const float* bias, Picks* choices, Report* report) {
    using namespace text;
    const int row = blockIdx.x, e = threadIdx.x;
    const double x = logits[row*experts+e];
    const auto score = sigmoid(x);
    __shared__ double rank_score[experts], values[selected];
    // Keep valid indices even after a failed row. The latch prevents publication.
    const bool bad = __syncthreads_or(!isfinite(x) || !isfinite(bias[e]));
    if (bad) {
        if (!e) atomicCAS(&report->error,0,4);
        if (e < selected) {
            choices[row].ids[e] = e;
            choices[row].weights[e] = 0;
        }
        return;
    }
    rank_score[e] = score + bias[e];
    __syncthreads();
    int rank = 0;
    for (int i=0; i<experts && rank<selected; ++i)
        rank += rank_score[i] > rank_score[e] || (rank_score[i] == rank_score[e] && i < e);
    if (rank < selected) {
        choices[row].ids[rank] = e;
        values[rank] = score;
    }
    __syncthreads();
    if (e < selected) {
        double total = 0;
        for (int j=0; j<selected; ++j) total += values[j];
        if (!(total > 0)) atomicCAS(&report->error,0,5);
        choices[row].weights[e] = total > 0 ? 3.16 * values[e] / total : 0.;
    }
}

// One grid per projection over all (row, selected expert) pairs. No host
// routing or per-expert launches. Preserve the 128-lane reference order.
template<bool expand>
__global__ void grouped(const Expert* table, const Picks* choices,
                        const double* x, double* y, Report* report) {
    using namespace text;
    constexpr int cols = expand ? latent : expert_hidden;
    constexpr int channels = expand ? expert_hidden : latent;
    const int pair = blockIdx.y, r = pair/selected, k = pair%selected;
    const int id = choices[r].ids[k];
    const ExpertView w = expand ? table[id].expand : table[id].reduce;
    x += (expand ? r : pair) * cols;
    double dot = 0;
    for (int c = threadIdx.x; c < cols; c += 128) {
        const int i = blockIdx.x * cols + c;
        const unsigned bits = (w.packed[i/2] >> (4*(i%2))) & 15;
        const __half v = __nv_cvt_fp4_to_halfraw(bits, __NV_E2M1);
        const auto scale = w.scales[i/32];
        const float a = scale == 255 ? nanf("") : ldexpf(__half2float(v), int(scale)-127);
        dot += double(a)*x[c];
    }
    const auto total = sum(dot);
    if (!threadIdx.x) {
        if (!isfinite(total)) atomicCAS(&report->error,0,6);
        y[pair*channels+blockIdx.x] = total;
    }
}

// Pair consecutive occurrences in stable (row, rank) order. The logits
// buffer is dead after top(). A negative entry is owned by an earlier row.
static __global__ void pair_routes(const Picks* picks, int count, int* partner, int* pairs) {
    const int p = threadIdx.x;
    if (p >= count) return;
    constexpr int k = text::selected;
    const int id = picks[p/k].ids[p%k];
    int rank = 0;
    for (int j=0; j<p; ++j) rank += picks[j/k].ids[j%k] == id;
    if (rank & 1) {
        partner[p] = -1;
        return;
    }
    int other = p;
    for (int j=p+1; j<count; ++j)
        if (picks[j/k].ids[j%k] == id) { other = j; break; }
    partner[p] = other;
    if (other != p) atomicAdd(pairs,1);
}

// Logical lane 2*i and 2*i+1 share a packed byte. Reduce across stride
// 64 locally, then across strides 32..2, and only then combine parity.
__device__ inline double byte_dot(const double (&v)[4]) {
    double even = v[0]+v[2], odd = v[1]+v[3];
    #pragma unroll
    for (int offset=16; offset; offset/=2) {
        even += __shfl_down_sync(0xffffffffu,even,offset);
        odd += __shfl_down_sync(0xffffffffu,odd,offset);
    }
    return even+odd;
}

template<int Cols, bool Two>
__device__ __forceinline__ void byte_project(ExpertView w, int channel,
        const double* x, const double* second, double* y, double* other, Report* report) {
    const int lane = threadIdx.x%32;
    double a[4]{}, b[4]{};
    #pragma unroll 2
    for (int base=lane*2; base<Cols; base+=128) {
        #pragma unroll
        for (int j=0; j<2; ++j) {
            const int c = base+64*j;
            const int i = channel*Cols+c;
            const unsigned packed = w.packed[i/2], s = w.scales[i/32];
            const float scale = s == 255 ? nanf("") : __uint_as_float(s<<23);
            #pragma unroll
            for (int k=0; k<2; ++k) {
                const __half h = __nv_cvt_fp4_to_halfraw((packed>>(4*k))&15,__NV_E2M1);
                const float v = __half2float(h);
                const double weight = s ? v*scale : ldexpf(v,-127);
                a[2*j+k] += weight*x[c+k];
                if constexpr (Two) b[2*j+k] += weight*second[c+k];
            }
        }
    }
    const double first = byte_dot(a);
    if (!lane) {
        if (!isfinite(first)) atomicCAS(&report->error,0,6);
        *y = first;
    }
    if constexpr (Two) {
        const double next = byte_dot(b);
        if (!lane) {
            if (!isfinite(next)) atomicCAS(&report->error,0,6);
            *other = next;
        }
    }
}

// Each warp consumes consecutive low/high nibbles and a uniform UE8M0
// scale per register bank. Keep the exceptional exponent encodings.
template<bool expand, bool reuse = false, bool paired = false>
__global__ void warp_expert(const Expert* table, const Picks* choices,
                            const double* x, double* y, Report* report, const int* partners = nullptr) {
    using namespace text;
    constexpr int cols = expand ? latent : expert_hidden;
    constexpr int channels = expand ? expert_hidden : latent;
    static_assert(cols%128 == 0);
    const int pair = blockIdx.y, row = pair/selected, lane = threadIdx.x%32;
    const int channel = blockIdx.x*4 + threadIdx.x/32;
    if (channel >= channels) return;
    const int other = paired ? partners[pair] : pair;
    if (other < 0) return;
    const double* second = x + (expand ? other/selected : other)*cols;
    const Expert& e = table[choices[row].ids[pair%selected]];
    const ExpertView w = expand ? e.expand : e.reduce;
    x += (expand ? row : pair)*cols;
    if constexpr (reuse) {
        if (other == pair)
            byte_project<cols,false>(w,channel,x,nullptr,y+pair*channels+channel,nullptr,report);
        else
            byte_project<cols,true>(w,channel,x,second,y+pair*channels+channel,y+other*channels+channel,report);
        return;
    }
    double acc[4]{};
    #pragma unroll 2
    for (int base=lane; base<cols; base+=128) {
        #pragma unroll
        for (int bank=0; bank<4; ++bank) {
            const int c = base + bank*32;
            const int i = channel*cols + c;
            const unsigned code = (w.packed[i/2] >> (4*(i%2))) & 15;
            const unsigned scale = w.scales[i/32];
            const __half v = __nv_cvt_fp4_to_halfraw(code, __NV_E2M1);
            const float a = scale == 255 ? nanf("") : scale == 0 ?
                ldexpf(__half2float(v),-127) : __half2float(v)*__uint_as_float(scale<<23);
            acc[bank] += double(a)*x[c];
        }
    }
    const double total = warp_dot(acc);
    if (!lane) {
        if (!isfinite(total)) atomicCAS(&report->error,0,6);
        y[pair*channels+channel] = total;
    }
}

// Diagnostic only. Record boundaries in default-stream order and read the
// timestamps after a whole tile, never synchronize between layers.
struct StageProfile {
    static constexpr int capacity = 512;
    Interval events[capacity];
    const char* names[capacity]{};
    int used = 0;
    struct Total { double ms = 0; int calls = 0; };
    std::map<std::string,Total> totals[2];

    void begin() { used = 0; events[0].begin(); }
    void cut(const char* name) {
        if (used + 1 >= capacity) throw std::logic_error("stage profile overflow");
        names[used++] = name;
        events[used].begin();
    }
    void collect(bool decode) {
        device::check(cudaEventSynchronize(events[used].start));
        for (int i=0; i<used; ++i) {
            float ms = 0;
            device::check(cudaEventElapsedTime(&ms, events[i].start, events[i+1].start));
            auto& t = totals[decode][names[i]];
            t.ms += ms;
            ++t.calls;
        }
    }
    void write(std::ostream& os, int sample) {
        for (int p=0; p<2; ++p) {
            for (const auto& entry : totals[p])
                os << "native_stage sample=" << sample << " phase=" << (p ? "decode" : "prefill")
                   << " stage=" << entry.first << " calls=" << entry.second.calls
                   << " gpu_ms=" << entry.second.ms << '\n';
            totals[p].clear();
        }
    }
};

struct Batch {
    std::unique_ptr<device::Buffer> reuse_count;
    unsigned grouped_tiles = 0, single_tiles = 0;
    StageProfile* profile = nullptr;
    Dispatch* tuned = nullptr;
    const std::size_t hidden_elements;
    device::Buffer logits, picks, input, hidden, rows, merged, normalized, routed;
    Output output;

    explicit Batch(int n) :
        hidden_elements(n*text::selected*text::expert_hidden),
        logits(n*text::experts*sizeof(double)), picks(n*sizeof(Picks)),
        input(n*text::latent*sizeof(double)),
        hidden(hidden_elements*sizeof(double)),
        rows(n*text::selected*text::latent*sizeof(double)),
        merged(n*text::latent*sizeof(double)), normalized(n*text::latent*sizeof(double)),
        routed(n*text::width*sizeof(double)) {}

    static double* data(device::Buffer& b) { return reinterpret_cast<double*>(b.ptr); }

    template<class Session, class Router, class Moe>
    void shortcut(Session& s, Router& router, Moe& moe, const Expert* table, int n) {
        using namespace text;
        auto* routes = reinterpret_cast<Picks*>(picks.ptr);
        read_mix<double><<<dim3(1,n),128>>>(s.residual.data(), router.reader, router.norm,
                                             s.input.data(), s.eps);
        linear(router.gate, nullptr, s.input.data(), width, data(logits), experts, n, false, 0, tuned);
        top<<<n,experts>>>(data(logits), router.bias.data(), routes, output.status());
        static_assert(kestrel::native::max_chunk*selected <= 128 && experts >= selected);
        int* partners = reinterpret_cast<int*>(logits.ptr);
        if (reuse_count && n > 1) {
            pair_routes<<<1,128>>>(routes,n*selected,partners,reinterpret_cast<int*>(reuse_count->ptr));
            ++grouped_tiles;
        } else if (reuse_count) ++single_tiles;
        linear(moe.down, nullptr, s.input.data(), width, data(input), latent, n, false, 0, tuned);
        if (profile) profile->cut("route");
        if (tuned) {
            const dim3 grid((expert_hidden+3)/4,n*selected);
            if (reuse_count && n>1) warp_expert<true,true,true><<<grid,128>>>(
                table,routes,data(input),data(hidden),output.status(),partners);
            else if (reuse_count) warp_expert<true,true><<<grid,128>>>(
                table,routes,data(input),data(hidden),output.status());
            else warp_expert<true><<<grid,128>>>(
                table, routes, data(input), data(hidden), output.status());
            ++tuned->expert;
        } else grouped<true><<<dim3(expert_hidden,n*selected),128>>>(
            table, routes, data(input), data(hidden), output.status());
        if (profile) profile->cut("expand");
        expert_activation<<<n*selected*expert_hidden/128,128>>>(data(hidden));
        if (profile) profile->cut("activation");
        if (tuned) {
            const dim3 grid((latent+3)/4,n*selected);
            if (reuse_count && n>1) warp_expert<false,true,true><<<grid,128>>>(
                table,routes,data(hidden),data(rows),output.status(),partners);
            else if (reuse_count) warp_expert<false,true><<<grid,128>>>(
                table,routes,data(hidden),data(rows),output.status());
            else warp_expert<false><<<grid,128>>>(
                table, routes, data(hidden), data(rows), output.status());
            ++tuned->expert;
        } else grouped<false><<<dim3(latent,n*selected),128>>>(
            table, routes, data(hidden), data(rows), output.status());
        if (profile) profile->cut("reduce");
        for (int i=0; i<n; ++i)
            expert_combine<double><<<1,128>>>(data(rows)+i*selected*latent, routes+i, moe.norm,
                data(merged)+i*latent, data(normalized)+i*latent, s.eps);
        linear(moe.up, nullptr, data(normalized), latent, data(routed), width, n, false, 0, tuned);
        if (profile) profile->cut("combine");
    }

    template<class Session, class Shared>
    void finish(Session& s, Shared& f, int n) {
        using namespace text;
        read_mix<double><<<dim3(1,n),128>>>(s.residual.data(), f.read, f.norm, s.input.data(), s.eps);
        quantized(f.up, f.up_scale.data(), s.input.data(), width, s.scratch.data(), expert_hidden, n, tuned);
        expert_activation<<<n*expert_hidden/128,128>>>(s.scratch.data());
        quantized(f.down, f.down_scale.data(), s.scratch.data(), expert_hidden, s.update.data(), width, n, tuned);
        add_routed<<<n*width/128,128>>>(s.update.data(), data(routed));
        write_mix<double><<<dim3(streams*width/128,n),128>>>(s.residual.data(), f.retain, f.write, s.update.data());
        device::check(cudaGetLastError());
    }
};
} // namespace sm120_native
