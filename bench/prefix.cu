#include "checkpoint.hpp"
#include "device.hpp"
#include "fp8_scales.hpp"
#include "sm120.hpp"
#include "native.hpp"
#include "native_linear.cuh"
#include "native_reduce.cuh"
#include "text.cuh"
#include "moe.cuh"
#include "plan.hpp"
#include "startup.hpp"
#include "tp1.hpp"
#include "round.cuh"
#include "image_prompt.hpp"
#include "indexer_key.hpp"
#include "dsa_audit.hpp"
#include "dsa_score.cuh"
#include "dsa_select.cuh"
#include "kv_attention.cuh"
#include "kv_capacity.hpp"
#include "kv_page.cuh"
#include "kv_storage.cuh"
#include "resident.hpp"
#include "native_table.cuh"
#include "native_moe.cuh"
#include "native_metrics.hpp"
#include "native_curve.hpp"
#include "resident_options.hpp"
#ifdef KESTREL_IMAGE_CHAT
#include "draft_replay.hpp"
#include "png_prompt.hpp"
#include "vision_prefill.hpp"
#endif
#ifdef KESTREL_TEKKEN
#include "tekken.hpp"
#endif

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <vector>

#ifdef KESTREL_TEST_VISION
void test_vision_between_tokens(const kestrel::Checkpoint&, int);
#endif

namespace {
using namespace text;
using device::check;
using device::Buffer;

template<class T>
struct Values : Buffer {
    explicit Values(size_t n) : Buffer(n * sizeof(T)) {}
    T* data() { return reinterpret_cast<T*>(ptr); }
};
using Floats = Values<float>;

struct FloatView {
    std::unique_ptr<Floats> owned;
    const float* borrowed = nullptr;
    FloatView() = default;
    explicit FloatView(std::unique_ptr<Floats> o) : owned(std::move(o)), borrowed(nullptr) {}
    explicit FloatView(const float* b) : owned(nullptr), borrowed(b) {}
    const float* data() const { return owned ? owned->data() : borrowed; }
    explicit operator bool() const { return owned || borrowed; }
};

template<class T>
__global__ void embed_image(const float* row, T* residual) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    residual[i] = row[i % width];
}

// Diagnostic scores and traces cross the same FP32 boundary before argmax.
template<class T>
std::vector<float> trace_values(const T* data, size_t count) {
    std::vector<T> host(count);
    check(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost));
    if constexpr (std::is_same_v<T, float>) return host;
    else return std::vector<float>(host.begin(), host.end());
}

template<class Acc, bool keep = false, class T>
__global__ void scaled_project(Weight w, const float* scale, const T* x, int cols, T* y);

// One --logits sequence contains at most 2048 rows (24 MiB in FP32).
// Publish a complete history without replacing an existing capture.
template<size_t Columns>
struct Indexer12Trace : bench::IndexerRows<Columns> {
    static_assert(top_k == kestrel::kDsaTopK);
    void publish(const char* path, size_t rows) const {
        size_t remaining = this->bytes(rows);
        std::string tmp = std::string(path) + ".tmp.XXXXXX";
        int fd = ::mkstemp(tmp.data());
        if (fd < 0) throw std::runtime_error("cannot create indexer trace");
        const auto* bytes = reinterpret_cast<const char*>(this->values.data());
        while (remaining) {
            const auto n = ::write(fd, bytes, remaining);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            bytes += n;
            remaining -= n;
        }
        const bool ok = ::close(fd) == 0 && !remaining && ::link(tmp.c_str(), path) == 0;
        if (::unlink(tmp.c_str()) || !ok) throw std::runtime_error("cannot publish indexer trace");
    }
};

struct Weights {
    const kestrel::Checkpoint& source;
    std::vector<std::unique_ptr<Buffer>> storage;
    startup::Upload* upload;
    const device::Resident* resident = nullptr;

    FloatView scales(const std::string& name, size_t count, bool attention = true) {
        const auto& scale_name = source.at(name).scale;
        const auto scale_size = source.at(scale_name).size;
        if (count == 0 || scale_size / sizeof(float) != count || scale_size % sizeof(float) != 0)
            throw std::runtime_error(attention ? "invalid attention FP8 scale count"
                                               : "invalid FP8 scale count");
        if (resident) {
            const auto* p = resident->at(scale_name);
            if (!p) throw std::runtime_error("missing resident FP8 scale: " + scale_name);
            return FloatView(reinterpret_cast<const float*>(p));
        }
        auto result = std::make_unique<Floats>(count);
        source.read_chunks(scale_name, std::size_t{4} << 20,
            [&](std::uint64_t offset, std::span<const std::uint8_t> piece) {
                if (!bench::valid_fp8_scales(piece))
                    throw std::runtime_error(attention ? "invalid attention FP8 scale value"
                                                       : "invalid FP8 scale value");
                check(cudaMemcpy(result->ptr + offset, piece.data(), piece.size(), cudaMemcpyHostToDevice));
            });
        return FloatView(std::move(result));
    }

    Weight load(const std::string& name, std::vector<uint64_t> shape) {
        const auto& t = source.at(name);
        if (t.dtype != "BF16" || t.shape != shape)
            throw std::runtime_error("unexpected BF16 layout: " + name);
        if (resident) {
            const auto* p = resident->at(name);
            if (!p) throw std::runtime_error("missing resident BF16 tensor: " + name);
            return reinterpret_cast<Weight>(p);
        }
        auto& w = storage.emplace_back(std::make_unique<Buffer>(t.size));
        if (upload) upload->copy(t, w->ptr);
        else {
            source.read_chunks(name, std::size_t{4} << 20,
                [&](std::uint64_t offset, std::span<const std::uint8_t> piece) {
                    check(cudaMemcpy(w->ptr + offset, piece.data(), piece.size(), cudaMemcpyHostToDevice));
                });
        }
        return reinterpret_cast<Weight>(w->ptr);
    }
};

// The independent reference consumes the captured FP32 reader. Round
// only a copy, before the ordinary in-place QKV quantizer.
__global__ void indexer_reader(const double* x, double* copy) {
    for (int i = threadIdx.x; i < width; i += 128) copy[i] = double(float(x[i]));
}

__global__ void indexer_key_norm(double* key_row, Weight gain, Weight bias) {
    const int i = threadIdx.x;
    const double value = key_row[i];
    const double centered = value - sum(value) / 128.;
    const double variance = sum(centered * centered) / 128.;
    key_row[i] = centered * inv_norm(variance) * bf(gain, i) + bf(bias, i);
}

// Only the diagnostic consumes both alternatives. The page writer still
// owns its production scale and saturation checks.
__global__ void indexer_key_scales(const double* row, float* out) {
    float peak = 0.f;
    for (int i = 0; i < 128; ++i) peak = fmaxf(peak, fabsf(float(row[i])));
    out[0] = dynamic_fp8_scale(peak);
    out[1] = peak == 0.f ? 1.f : __fdiv_rn(peak, 448.f);
}

struct IndexKey {
    Weight wk, gain, bias;

    IndexKey(Weights& weights, const std::string& prefix) {
        bench::indexer_key_bytes(weights.source.tensors(), prefix);
        wk = weights.load(prefix + "wk.weight", {128, width});
        gain = weights.load(prefix + "k_norm.weight", {128});
        bias = weights.load(prefix + "k_norm.bias", {128});
    }

    void compute(const double* x, double* scratch, double* row) const {
        static_assert(width <= query_width);
        indexer_reader<<<1, 128>>>(x, scratch);
        project<double><<<128, 128>>>(wk, scratch, width, row);
        indexer_key_norm<<<1, 128>>>(row, gain, bias);
        check(cudaGetLastError());
    }
};

struct Indexer12Keys : IndexKey {
    Indexer12Trace<128> trace;

    explicit Indexer12Keys(Weights& weights) : IndexKey(weights, "layers.12.attention.indexer.") {}

    void append(size_t position, const double* x, double* scratch, float* capture) {
        static_assert(width + 128 <= query_width);
        auto* row = scratch + width;
        compute(x, scratch, row);
        if (capture) indexer_key_scales<<<1, 1>>>(row, capture + width / 32);
        check(cudaGetLastError());
        trace.append(position, trace_values(row, 128));
    }
};

// One 128-lane block owns the diagnostic reader copy until it is rounded.
__global__ void indexer_query_norm(double* row, Weight gain, Weight bias) {
    double total = 0;
    for (int i = threadIdx.x; i < width; i += 128) total += row[i];
    const double mean = sum(total) / width;
    double ss = 0;
    for (int i = threadIdx.x; i < width; i += 128) {
        const double centered = row[i] - mean;
        ss += centered * centered;
    }
    const double denom = sqrt(sum(ss) / width + 1e-6);
    for (int i = threadIdx.x; i < width; i += 128)
        row[i] = (row[i] - mean) / denom * bf(gain, i) + bf(bias, i);
}

struct IndexQueryProjection {
    Weight gain, bias, head_weights, wq;
    FloatView scales;

    IndexQueryProjection(Weights& weights, const std::string& prefix) {
        bench::indexer_query_bytes(weights.source.tensors(), prefix);
        gain = weights.load(prefix + "q_input_norm.weight", {width});
        bias = weights.load(prefix + "q_input_norm.bias", {width});
        head_weights = weights.load(prefix + "weights_proj.weight", {4, width});
        wq = weights.load(prefix + "wq_b.weight", {512, width});
        scales = weights.scales(prefix + "wq_b.weight", 512 * width / 32);
    }

    const double* compute(const double* x, double* scratch, float* capture) const {
        static_assert(width + 512 + 4 <= query_width);
        auto* row = scratch + width;
        indexer_reader<<<1, 128>>>(x, scratch);
        // Head mixing consumes the original reader, before Q normalization.
        project<double><<<4, 128>>>(head_weights, scratch, width, row + 512);
        indexer_query_norm<<<1, 128>>>(scratch, gain, bias);
        dynamic_round<<<1, 128>>>(scratch, capture, scratch, width / 32);
        scaled_project<double><<<512, 128>>>(wq, scales.data(), scratch, width, row);
        check(cudaGetLastError());
        return row;
    }
};

struct Indexer12Queries : IndexQueryProjection {
    Indexer12Trace<516> trace;

    explicit Indexer12Queries(Weights& weights)
        : IndexQueryProjection(weights, "layers.12.attention.indexer.") {}

    void append(size_t position, const double* x, double* scratch, float* capture) {
        trace.append(position, trace_values(compute(x, scratch, capture), 516));
    }
};

template<class T>
struct Gate {
    Weight gate;
    FloatView bias;
    Values<T> logits{experts};
    Buffer result{sizeof(Routing<T>)};

    Gate(Weights& w, const std::string& p) {
        gate = w.load(p + "gate.weight", {experts, width});
        const std::string name = p + "router_biases";
        const auto& t = w.source.at(name);
        if (t.dtype != "F32" || t.shape != std::vector<uint64_t>{experts})
            throw std::runtime_error("unexpected router bias layout");
        if (w.resident) {
            const auto* rp = w.resident->at(name);
            if (!rp) throw std::runtime_error("missing resident router bias");
            bias = FloatView(reinterpret_cast<const float*>(rp));
            return;
        }
        auto host = w.source.read(name);
        float values[experts];
        std::memcpy(values, host.data(), sizeof(values));
        for (float v : values)
            if (!std::isfinite(v)) throw std::runtime_error("invalid router bias");
        auto owned = std::make_unique<Floats>(experts);
        check(cudaMemcpy(owned->ptr, host.data(), host.size(), cudaMemcpyHostToDevice));
        bias = FloatView(std::move(owned));
    }

    template<class Acc = float>
    void select(const T* x, bool report) {
        project<Acc><<<experts, 128>>>(gate, x, width, logits.data());
        check(cudaGetLastError());
        T row[experts];
        check(cudaMemcpy(row, logits.ptr, sizeof(row), cudaMemcpyDeviceToHost));
        for (T v : row)
            if (!std::isfinite(v)) throw std::runtime_error("invalid router logit");
        route<<<1, experts>>>(logits.data(), bias.data(), reinterpret_cast<Routing<T>*>(result.ptr));
        check(cudaGetLastError());
        Routing<T> pick{};
        check(cudaMemcpy(&pick, result.ptr, sizeof(pick), cudaMemcpyDeviceToHost));
        for (T v : pick.weights)
            if (!std::isfinite(v)) throw std::runtime_error("invalid routing weight");
        if (report) {
            // The trace format is FP32 even when routing uses wider intermediates.
            float scores[experts], weights[selected];
            std::copy_n(row, experts, scores);
            std::copy_n(pick.weights, selected, weights);
            std::cout.write(reinterpret_cast<const char*>(scores), sizeof(scores));
            std::cout.write(reinterpret_cast<const char*>(pick.ids), sizeof(pick.ids));
            std::cout.write(reinterpret_cast<const char*>(weights), sizeof(weights));
        }
    }
};

template<class T>
struct Router : Gate<T> {
    Weight reader, norm;

    explicit Router(Weights& w, int layer = 5)
        : Gate<T>(w, "layers." + std::to_string(layer) + ".") {
        const auto p = "layers." + std::to_string(layer) + ".";
        reader = w.load(p + "shortcut_moe_reader.read_logit", {streams});
        norm = w.load(p + "shortcut_moe_pre_norm.weight", {width});
    }

    template<class Acc = float>
    void trace(const T* residual, T* x, double eps, bool report = true) {
        read_mix<Acc><<<1, 128>>>(residual, reader, norm, x, eps);
        this->template select<Acc>(x, report);
    }
};

template<class T>
struct Experts {
    bool reporting = true;
    const kestrel::Checkpoint& source;
    const std::string prefix;
    const device::Resident* resident;
    Weight down, norm, up;
    Values<T> input{latent}, hidden_rows{expert_hidden}, outputs{selected * latent};
    Values<T> merged{latent}, normalized{latent}, result{width};

    explicit Experts(Weights& w, int layer = 5)
        : Experts(w, "layers." + std::to_string(layer) + ".") {}

    Experts(Weights& w, const std::string& p) : source(w.source), prefix(p), resident(w.resident) {
        down = w.load(prefix + "routed_expert_down_proj.weight", {latent, width});
        norm = w.load(prefix + "routed_expert_norm.weight", {latent});
        up = w.load(prefix + "routed_expert_up_proj.weight", {width, latent});
    }

    void trace(const T* data, int count) {
        auto row = trace_values(data, count);
        for (float v : row)
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite expert trace");
        if (reporting) std::cout.write(reinterpret_cast<const char*>(row.data()), count * sizeof(float));
    }

    template<class Acc>
    void matrix(const std::string& name, int rows, int cols, const T* x, T* y) {
        auto check_layout = [&](const std::string& n, int c) {
            const auto& t = source.at(n);
            if (t.dtype != "U8" || t.shape != std::vector<uint64_t>{uint64_t(rows), uint64_t(c)})
                throw std::runtime_error("unexpected MXFP4 layout: " + n);
        };
        check_layout(name, cols / 2);
        check_layout(name + "_scale", cols / 32);
        const uint8_t* packed;
        const uint8_t* scale;
        std::unique_ptr<Buffer> packed_buf, scale_buf;
        if (resident) {
            const auto* p = resident->at(name);
            const auto* s = resident->at(name + "_scale");
            if (!p || !s)
                throw std::runtime_error("missing resident MXFP4 tensor: " + name);
            packed = reinterpret_cast<const uint8_t*>(p);
            scale = reinterpret_cast<const uint8_t*>(s);
        } else {
            auto load = [&](const std::string& n) {
                auto host = source.read(n);
                auto b = std::make_unique<Buffer>(host.size());
                check(cudaMemcpy(b->ptr, host.data(), host.size(), cudaMemcpyHostToDevice));
                return b;
            };
            packed_buf = load(name);
            scale_buf = load(name + "_scale");
            packed = reinterpret_cast<const uint8_t*>(packed_buf->ptr);
            scale = reinterpret_cast<const uint8_t*>(scale_buf->ptr);
        }
        expert_project<Acc><<<rows, 128>>>(packed, scale, x, cols, y);
        check(cudaGetLastError());
        if (!resident) {
            // Temporary buffers are local to this call; finish its consumer before release.
            check(cudaDeviceSynchronize());
        }
    }

    template<class Acc = float>
    void trace(Gate<T>& router, const T* x, double eps) {
        project<Acc><<<latent, 128>>>(down, x, width, input.data());
        trace(input.data(), latent);
        Routing<T> pick{};
        check(cudaMemcpy(&pick, router.result.ptr, sizeof(pick), cudaMemcpyDeviceToHost));
        for (int j = 0; j < selected; ++j) {
            if (pick.ids[j] < 0 || pick.ids[j] >= experts)
                throw std::runtime_error("invalid expert ID");
            const auto p = prefix + "experts." + std::to_string(pick.ids[j]) + ".";
            matrix<Acc>(p + "w1.weight", expert_hidden, latent, input.data(), hidden_rows.data());
            trace(hidden_rows.data(), expert_hidden);
            expert_activation<<<expert_hidden / 128, 128>>>(hidden_rows.data());
            trace(hidden_rows.data(), expert_hidden);
            matrix<Acc>(p + "w2.weight", latent, expert_hidden, hidden_rows.data(), outputs.data() + j * latent);
            trace(outputs.data() + j * latent, latent);
        }
        expert_combine<Acc><<<1, 128>>>(outputs.data(), reinterpret_cast<Routing<T>*>(router.result.ptr),
                                        norm, merged.data(), normalized.data(), eps);
        trace(merged.data(), latent);
        trace(normalized.data(), latent);
        project<Acc><<<width, 128>>>(up, normalized.data(), latent, result.data());
        check(cudaGetLastError());
        trace(result.data(), width);
    }
};

struct Layer {
    enum class Kind { dense, delta, attention };
    Kind kind;
    int source;
    int state_slot;
    Weight read, norm, write, retain;
    Weight wq{}, wk{}, wv{}, gate{}, decay{}, beta{}, qconv{}, kconv{}, vconv{};
    Weight log_a{}, bias{}, out_norm{}, wo{}, up{}, down{};
    FloatView qscale, kscale, vscale, oscale;

    Layer(Weights& weights, int layer, bool fp8 = false, bool dense_fp8 = false) : source(layer) {
        const auto p = "layers." + std::to_string(layer) + ".";
        const auto& pattern = weights.source.layer_pattern();
        const char symbol = pattern.at(layer);
        if (symbol == 'E') throw std::invalid_argument("MoE must follow a mixer");
        const bool dense = symbol == '-';
        kind = dense ? Kind::dense : symbol == '*' ? Kind::attention : Kind::delta;
        state_slot = std::count(pattern.begin(), pattern.begin() + layer, symbol);
        const auto type = p + (dense ? "ffn" : "attention");
        const auto port = type + "_connection.";
        read = weights.load(port + "reader.read_logit", {streams});
        norm = weights.load(type + "_norm.weight", {width});
        write = weights.load(port + "writer.write_logit", {streams});
        retain = weights.load(port + "writer.discount.retention_logit", {streams});
        if (dense) {
            up = weights.load(p + "ffn.ffn.w1.weight", {hidden, width});
            down = weights.load(p + "ffn.ffn.w2.weight", {width, hidden});
            if (dense_fp8) {
                qscale = weights.scales(p + "ffn.ffn.w1.weight", hidden * width / 32);
                oscale = weights.scales(p + "ffn.ffn.w2.weight", width * hidden / 32);
            }
            return;
        }
        const auto a = p + "attention.";
        if (kind == Kind::attention) {
            wq = weights.load(a + "wq.weight", {query_width, width});
            wk = weights.load(a + "wk.weight", {head_dim, width});
            wv = weights.load(a + "wv.weight", {head_dim, width});
            wo = weights.load(a + "wo.weight", {width, query_width});
            if (fp8) {
                qscale = weights.scales(a + "wq.weight", query_width * width / 32);
                kscale = weights.scales(a + "wk.weight", head_dim * width / 32);
                vscale = weights.scales(a + "wv.weight", head_dim * width / 32);
                oscale = weights.scales(a + "wo.weight", width * query_width / 32);
            }
            return;
        }
        wq = weights.load(a + "wq.weight", {qdim, width});
        wk = weights.load(a + "wk.weight", {kdim, width});
        wv = weights.load(a + "wv.weight", {vdim, width});
        gate = weights.load(a + "wo_gate.weight", {out, width});
        decay = weights.load(a + "w_decay.weight", {heads, width});
        beta = weights.load(a + "w_beta.weight", {heads * steps, width});
        qconv = weights.load(a + "q_conv1d.weight", {qdim, 4});
        kconv = weights.load(a + "k_conv1d.weight", {kdim, 4});
        vconv = weights.load(a + "v_conv1d.weight", {vdim, 4});
        log_a = weights.load(a + "decay.A_log", {heads});
        bias = weights.load(a + "decay.dt_bias", {heads});
        out_norm = weights.load(a + "o_norm.weight", {out});
        wo = weights.load(a + "wo.weight", {width, out});
    }
};

// Keep the base projection immutable. The two passes share a rank-sized vector.
__global__ void lora_dot(const float* w, const float* x, int cols, float* y,
                         bool add, float scale) {
    const int row = blockIdx.x;
    float dot = 0;
    for (int i = threadIdx.x; i < cols; i += 128) dot += w[row * cols + i] * x[i];
    dot = sum(dot);
    if (threadIdx.x == 0) y[row] = add ? y[row] + scale * dot : dot;
}

struct Adapter {
    Floats a, b, temp;
    unsigned rank;
    float scale;

    explicit Adapter(const kestrel::Lora& l)
        : a(l.a.size()), b(l.b.size()), temp(l.rank), rank(l.rank), scale(l.scale) {
        check(cudaMemcpy(a.ptr, l.a.data(), l.a.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(b.ptr, l.b.data(), l.b.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    void apply(const float* x, float* y) {
        lora_dot<<<rank, 128>>>(a.data(), x, width, temp.data(), false, 1.f);
        lora_dot<<<qdim, 128>>>(b.data(), temp.data(), rank, y, true, scale);
        check(cudaGetLastError());
    }
};

void verify_metadata(const std::filesystem::path& root) {
    auto verify = [&](const char* name, const char* sha) {
        const auto path = root / name;
        auto n = std::filesystem::file_size(path);
        if (n > 16 * 1024 * 1024) throw std::runtime_error("unexpected base metadata size");
        kestrel::Bytes bytes(n);
        std::ifstream in(path, std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(bytes.data()), n) || bench::digest(bytes) != sha)
            throw std::runtime_error("base metadata mismatch: " + std::string(name));
    };
    verify("params.json", "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297");
    verify("consolidated.safetensors.index.json",
           "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c");
}

// A profile is opt-in. In particular, an unset mode keeps the original
// complete diagnostics and does not read a clock in the per-layer checks.
struct DsaProfile {
    using Clock = std::chrono::steady_clock;
    using Millis = std::chrono::duration<double, std::milli>;
    std::string_view mode;
    size_t audited = 0;
    Millis reference{}, verify{};
    Clock::time_point ready{}, first{}, second{};

    bool audit(size_t token, size_t rows) const {
        return mode.empty() || mode == "full" || (mode == "quick" && bench::sample_dsa(token, rows));
    }

    Clock::time_point start() const { return mode.empty() ? Clock::time_point{} : Clock::now(); }

    void charge(Clock::time_point begin, bool cpu = false) {
        if (mode.empty()) return;
        const Millis elapsed = Clock::now() - begin;
        verify += elapsed;
        if (cpu) reference += elapsed;
    }
};

// Selected attention scores the full history but attends at most kDsaTopK rows.
// Reference checks each verdict immediately. Native keeps the verdicts
// ordered on one stream and discards the whole request on any error.
struct ShortKv {
    static constexpr size_t scratch_bytes = sizeof(device::ShortKvScratch) + sizeof(int);
    Values<device::ShortKvScratch> scratch{1};
    std::optional<Values<device::SelectedKvScratch>> selected;
    std::optional<Values<float>> long_scores;
    size_t selected_calls = 0;
    bool warp_qk = false;
    size_t warp_qk_calls = 0;
    using FinalRanks = std::array<bench::CurveRank,kestrel::kLayers>;
    std::unique_ptr<FinalRanks> curve_ranks;
    DsaProfile profile;
    Values<int> accepted{1};
    sm120_native::Report* deferred = nullptr;
    device::KvStorage pool;
    const int capacity;
    std::vector<IndexKey> index_keys;
    std::vector<IndexQueryProjection> index_queries;
    bench::IndexQuery query;
    bench::IndexHeads mixing;
    std::array<size_t, kestrel::kLayers> indexed_rows{};
    std::optional<bench::IndexReadback> readback;
    std::optional<Indexer12Trace<bench::projection_words>> projections;

    void check_pages() {
        if (!readback) return;
        const auto start = profile.start();
        readback->finish([&](size_t n, std::span<std::uint8_t> host) {
            check(cudaMemcpy(host.data(), pool.page(n).data(), host.size(), cudaMemcpyDeviceToHost));
        });
        profile.charge(start);
    }

    ShortKv(int size, kestrel::DeviceBudget pending) : pool(size, pending), capacity(size) {
        if (size > int(kestrel::kDsaTopK)) long_scores.emplace(size);
    }

    void require_accepted(const char* error, int code) {
        if (deferred) {
            sm120_native::latch<<<1,1>>>(accepted.data(), deferred, code);
            check(cudaGetLastError());
            return;
        }
        int status = 0;
        check(cudaMemcpy(&status, accepted.ptr, sizeof(status), cudaMemcpyDeviceToHost));
        if (status != 1) throw std::runtime_error(error);
    }

    void project_index(size_t layer, const double* x, double* q, double* context) {
        index_keys.at(layer).compute(x, q, context);
        if (index_queries.empty() || (curve_ranks && indexed_rows.at(layer)<kestrel::kDsaTopK))
            return;
        const auto* projected = index_queries.at(layer).compute(x, q, nullptr);
        if (selected) {
            // The normal attention projection overwrites q next. Save the
            // original mixing weights in the same transfer as the query.
            std::array<double, 516> row;
            check(cudaMemcpy(row.data(), projected, row.size() * sizeof(double), cudaMemcpyDeviceToHost));
            mixing = bench::selected_query(row, query);
        } else {
            auto values = trace_values(projected, query.size());
            std::copy(values.begin(), values.end(), query.begin());
        }
        if (projections)
            bench::append_projection(*projections, layer, trace_values(x, width),
                                     trace_values(context, 128), query);
        bench::round_index_query(query);
    }

    std::span<const std::uint32_t> check_rank(size_t layer, size_t token) {
        // Attention has not started. Keep the query in the second half of
        // short scratch until both device selections finish on this stream.
        constexpr size_t limit = kestrel::kDsaTopK;
        static_assert(sizeof(device::ShortKvScratch::context) >=
                      limit * (sizeof(float) + sizeof(std::uint32_t)));
        static_assert(sizeof(query) <= limit * sizeof(std::uint32_t));
        if (token >= size_t(capacity)) throw std::out_of_range("resident rank too long");
        const auto count = token + 1;
        const auto keep = std::min(count, limit);
        const bool audit = profile.audit(token, capacity);
        auto* scores = long_scores ? long_scores->data() : scratch.data()->context;
        auto* input = scratch.data()->context + limit;
        if (selected) {
            static_assert(sizeof(device::SelectedQuery) <= limit * sizeof(std::uint32_t));
            static_assert((offsetof(device::ShortKvScratch, context) + limit * sizeof(float) +
                           offsetof(device::SelectedQuery, heads)) % alignof(double) == 0);
            const auto packed = device::SelectedQuery::pack(query, mixing);
            check(cudaMemcpy(input, &packed, sizeof(packed), cudaMemcpyHostToDevice));
        } else {
            check(cudaMemcpy(input, query.data(), query.size() * sizeof(float), cudaMemcpyHostToDevice));
            device::score_dsa(pool.pages(), layer, token, pool.table(), {input, 512},
                              {input + 512, 4}, {scores, count});
        }
        auto* ids = reinterpret_cast<std::uint32_t*>(input);
        auto* ranked = selected ? selected->data()->rows : ids;
        std::vector<std::uint32_t> order;
        std::vector<float> rounded;
        if (audit) {
            const auto start = profile.start();
            if (selected) {
                auto* weights = reinterpret_cast<const double*>(input + 512);
                device::score_dsa<double>(pool.pages(), layer, token, pool.table(), {input, 512},
                                          {weights, 4}, {scores, count});
            }
            device::select_dsa({scores, count}, token, {ranked, keep}, accepted.data());
            require_accepted("resident DSA selection rejected", 4);
            order.resize(keep);
            check(cudaMemcpy(order.data(), ranked, keep * sizeof(*ranked), cudaMemcpyDeviceToHost));
            rounded = trace_values(scores, count);
            profile.charge(start);
        }
        if (!selected) {
            readback->check_rank(layer, query, rounded, order);
            return {ids, keep};
        }

        // The first half of short scratch can now hold a tile of doubles.
        // Reuse the selected attention context and rows for the running top K.
        constexpr size_t chunk = device::dsa_detail::chunk;
        static_assert(chunk * sizeof(double) <= limit * sizeof(float));
        static_assert(sizeof(device::ShortKvScratch::context) >= limit * sizeof(double));
        static_assert(offsetof(device::ShortKvScratch, context) == 0 &&
                      offsetof(device::SelectedKvScratch, attention) == 0);
        auto* tile = reinterpret_cast<double*>(scratch.data()->context);
        auto* winners = reinterpret_cast<double*>(selected->data()->attention.context);
        auto* weights = reinterpret_cast<const double*>(input + 512);
        for (size_t base = 0; base < count; base += chunk) {
            const auto n = std::min(chunk, count - base);
            device::score_dsa<double, double>(pool.pages(), layer, base + n - 1, pool.table(),
                {input, 512}, {weights, 4}, {tile, n}, nullptr, base);
            device::select_dsa_exact({tile, n}, base, {winners, limit}, {ranked, limit},
                                     &selected->data()->valid, nullptr, !audit);
        }
        // Read the verdict and only the visible IDs in one synchronization.
        // map_selected overwrites both fields after the checked IDs move to ids.
        device::SelectedRank result;
        const auto* verdict = reinterpret_cast<const std::byte*>(selected->data()) +
                              offsetof(device::SelectedKvScratch, valid);
        check(cudaMemcpy(&result, verdict, device::SelectedRank::bytes(keep), cudaMemcpyDeviceToHost));
        auto exact = result.checked_rows(keep);
        if (curve_ranks && count == size_t(capacity)) {
            auto& last = curve_ranks->at(layer);
            last.query = query;
            last.heads = mixing;
            last.ranked.assign(exact.begin(),exact.end());
        }
        if (audit) {
            const auto start = profile.start();
            try {
                readback->check_rank(layer, query, rounded, order, &mixing, exact);
            } catch (const bench::IndexScoreMismatch& mismatch) {
                throw std::runtime_error(mismatch.diagnostic(pool, [](void* dst, const void* src, size_t n) {
                    check(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost));
                }));
            }
            profile.charge(start, true);
            ++profile.audited;
        }
        // Every mode consumes the same device-selected FP64 set. Restore
        // causal accumulation order and free selected scratch for attention.
        kestrel::order_dsa_positions(exact, count);
        check(cudaMemcpy(ids, exact.data(), keep * sizeof(*ids), cudaMemcpyHostToDevice));
        return {ids, keep};
    }

    void attend(size_t layer, size_t token, const double* q, const double* k,
                const double* v, double* context) {
        const size_t page = token / kestrel::kPageTokens;
        if (index_keys.empty())
            device::store_short_kv(pool.page(page), page, layer, token, token + 1,
                                   k, v, accepted.data());
        else
            device::store_projected_kv(pool.page(page), page, layer, token, token + 1,
                                       k, v, context, accepted.data());
        require_accepted("FP8 KV encoding rejected", 1);
        // The projected key still occupies context until attention starts.
        if (readback) {
            const auto start = profile.start();
            readback->append(layer, token, trace_values(context, 128));
            profile.charge(start);
        }
        std::span<const std::uint32_t> ids;
        const bool dense_prefix = curve_ranks && token < kestrel::kDsaTopK;
        if (!index_queries.empty() && !dense_prefix) ids = check_rank(layer, token);
        if (selected && !dense_prefix) {
            // ids lives in scratch until the verdict. Mapping and publication
            // use a disjoint buffer, including on cancellation and reset.
            device::attend_selected_kv(pool.pages(), layer, token + 1, token, ids, pool.table(),
                                       {q, query_width}, {context, query_width},
                                       selected->data(), accepted.data());
        } else {
            device::attend_short_kv(pool.pages(), layer, token + 1,
                                    {q, query_width}, {context, query_width},
                                    scratch.data(), accepted.data(), nullptr, warp_qk);
            if (warp_qk) ++warp_qk_calls;
        }
        require_accepted("FP8 KV attention rejected", 2);
        if (selected && !dense_prefix) ++selected_calls;
        if (!index_keys.empty()) ++indexed_rows.at(layer);
    }
};

template<class T>
struct Session {
    struct KV {
        Values<T> keys, values;
        int position = 0;
        int capacity;
        explicit KV(int size) : keys(size * head_dim), values(size * head_dim), capacity(size) {}
    };
    std::unique_ptr<Adapter> adapter;
    static constexpr int state_size = out * key + channels * 3;
    static constexpr size_t probe_size = 4 * channels;
    Values<T> cache, residual, input, update, scratch;
    Values<T> gates{out}, ab{heads * (1 + steps)}, mixed{out};
    std::vector<std::unique_ptr<KV>> attention_cache;
    std::unique_ptr<ShortKv> short_kv;
    sm120_native::Dispatch* tuned = nullptr;

    bool wide;
    const double eps;
    std::ostream* const trace_out;
    std::ofstream mixer_trace;
    std::ofstream conv_trace;
    std::optional<Indexer12Trace<width>> indexer_trace;
    std::optional<Indexer12Keys> indexer_keys;
    std::optional<Indexer12Queries> indexer_queries;
    static constexpr size_t scale_columns = width / 32 + 2;
    std::optional<Floats> scale_row;
    Indexer12Trace<scale_columns> indexer_scales;
    std::unique_ptr<Floats> conv_probe;
    const int delta_slots, max_rows;
    Session(int capacity, bool wide, int slots, int attentions, double eps, std::ostream* trace_out,
            const std::optional<std::string>& conv_path, int rows = 1,
            std::optional<kestrel::DeviceBudget> pending_kv = {})
        : cache(slots * state_size), residual(rows * streams * width), input(rows * width),
          update(rows * width), scratch(std::max(channels, rows * hidden)),
          wide(wide), eps(eps), trace_out(trace_out), delta_slots(slots), max_rows(rows) {
        // The paged path retains just one K/V projection row per layer.
        for (int i = 0; i < attentions; ++i)
            attention_cache.push_back(std::make_unique<KV>(pending_kv ? 1 : capacity));
        if (const char* path = std::getenv("KESTREL_MIXER_TRACE")) {
            mixer_trace.open(path, std::ios::binary | std::ios::out);
            if (!mixer_trace) throw std::runtime_error("cannot open mixer trace");
        }
        if (conv_path) {
            conv_trace.open(*conv_path, std::ios::binary | std::ios::out);
            if (!conv_trace) throw std::runtime_error("cannot open convolve trace");
            conv_probe = std::make_unique<Floats>(probe_size);
        }
        if (pending_kv) short_kv = std::make_unique<ShortKv>(capacity, *pending_kv);
    }

    // Opt-in first-mixer diagnostics. Synchronous copies preserve the normal
    // stdout protocol and observe storage boundaries without changing kernels.
    void observe(const T* data, size_t count, int slot) {
        if (slot != 0 || !mixer_trace.is_open()) return;
        auto host = trace_values(data, count);
        mixer_trace.write(reinterpret_cast<const char*>(host.data()), count * sizeof(float));
        if (!mixer_trace) throw std::runtime_error("cannot write mixer trace");
    }

    // Avoid magnifying upstream reduction error at an E4M3 midpoint in the shared oracle.
    void linear(int rows, Weight w, const T* x, int cols, T* y) {
        if constexpr (std::is_same_v<T,double>) {
            if (tuned) return sm120_native::linear(w,nullptr,x,cols,y,rows,1,false,0,tuned);
        }
        if (wide) project<double><<<rows, 128>>>(w, x, cols, y);
        else project<T><<<rows, 128>>>(w, x, cols, y);
    }

    void reset() {
        // Previous KV entries become unreachable. Each position is overwritten
        // before the inclusive attention read. DeltaProduct has no such cursor.
        for (auto& kv : attention_cache) kv->position = 0;
        check(cudaMemset(cache.ptr, 0, delta_slots * state_size * sizeof(T)));
    }

    void finish_request(bool cancelled) {
        if (short_kv) short_kv->check_pages();
        if (cancelled) {
            for (auto& kv : attention_cache) {
                const size_t bytes = kv->capacity * head_dim * sizeof(T);
                check(cudaMemset(kv->keys.ptr, 0, bytes));
                check(cudaMemset(kv->values.ptr, 0, bytes));
            }
            if (short_kv) {
                auto pages = short_kv->pool.pages();
                check(cudaMemset(pages.data(), 0, pages.size()));
            }
        }
        reset();
        // The cancellation acknowledgement must follow all device writes.
        check(cudaDeviceSynchronize());
        if (trace_out) trace_out->flush();
    }

    void mixer(const Layer& w, int slot, T* x, T* y) {
        if (slot < 0 || slot >= delta_slots) throw std::runtime_error("invalid DeltaProduct slot");
        T* state = cache.data() + slot * state_size;
        T* history = state + out * key;
        T* qkv = scratch.data();
        observe(x, width, slot);
        linear(qdim, w.wq, x, width, qkv);
        if constexpr (std::is_same_v<T, float>) {
            if (slot == 0 && adapter) adapter->apply(x, qkv);
        }
        linear(kdim, w.wk, x, width, qkv + qdim);
        linear(vdim, w.wv, x, width, qkv + qdim + kdim);
        linear(out, w.gate, x, width, gates.data());
        linear(heads, w.decay, x, width, ab.data());
        linear(heads * steps, w.beta, x, width, ab.data() + heads);
        observe(qkv, channels, slot);
        observe(gates.data(), out, slot);
        observe(ab.data(), heads * (1 + steps), slot);
        if (slot == 0 && conv_probe) {
            convolve_probe<<<qdim / 128, 128>>>(qkv, w.qconv, history, qdim, true,
                                               conv_probe->data(), channels);
            convolve_probe<<<kdim / 128, 128>>>(qkv + qdim, w.kconv, history + 3 * qdim,
                                               kdim, true, conv_probe->data() + qdim, channels);
            convolve_probe<<<vdim / 128, 128>>>(qkv + qdim + kdim, w.vconv,
                history + 3 * (qdim + kdim), vdim, false, conv_probe->data() + qdim + kdim, channels);
            std::vector<float> host(4 * channels);
            check(cudaMemcpy(host.data(), conv_probe->data(), host.size() * sizeof(float), cudaMemcpyDeviceToHost));
            conv_trace.write(reinterpret_cast<const char*>(host.data()), host.size() * sizeof(float));
            if (!conv_trace) throw std::runtime_error("cannot write convolve trace");
        }
        recur(w, slot, state, qkv, gates.data(), ab.data(), mixed.data());
        linear(width, w.wo, mixed.data(), out, y);
        observe(y, width, slot);
    }

    void recur(const Layer& w, int slot, T* state, T* qkv, T* gate, T* terms, T* result) {
        T* history = state + out * key;
        convolve<<<qdim / 128, 128>>>(qkv, w.qconv, history, qdim, true);
        convolve<<<kdim / 128, 128>>>(qkv + qdim, w.kconv, history + 3 * qdim, kdim, true);
        convolve<<<vdim / 128, 128>>>(qkv + qdim + kdim, w.vconv,
                                      history + 3 * (qdim + kdim), vdim, false);
        observe(qkv, channels, slot);
        observe(state, out * key, slot);
        delta<<<out, 128>>>(qkv, terms, w.log_a, w.bias, state, result);
        observe(state, out * key, slot);
        observe(result, out, slot);
        gate_norm<<<heads, 128>>>(result, gate, w.out_norm, eps);
        observe(result, out, slot);
    }

    void mixer_tile(const Layer& w, int rows, sm120_native::Batch& batch) {
        const int slot = w.state_slot;
        if (slot < 0 || slot >= delta_slots) throw std::runtime_error("invalid DeltaProduct slot");
        using Tile = kestrel::native::DeltaTile<qdim,kdim,vdim,out,heads,steps>;
        static_assert(Tile::per_row <= selected * expert_hidden);
        // shortcut's reduction has consumed hidden on this stream. The routed
        // output lives separately until finish. No concurrent use is permitted.
        auto* result = Tile::run(rows, batch.data(batch.hidden), batch.hidden_elements, w,
            [&](Weight weight, double* dst, int size, int pitch) {
                sm120_native::linear(weight, nullptr, input.data(), width, dst, size, rows, false, pitch, tuned);
            },
            [&](double* qkv, double* gate, double* terms, double* dst) {
                recur(w, slot, cache.data() + slot * state_size, qkv, gate, terms, dst);
            });
        sm120_native::linear(w.wo, nullptr, result, out, update.data(), width, rows, false, 0, tuned);
    }

    void attention(const Layer& w, T* x, T* y) {
        if (w.state_slot < 0 || size_t(w.state_slot) >= attention_cache.size())
            throw std::runtime_error("invalid attention slot");
        auto& kv = *attention_cache[w.state_slot];
        auto& keys = kv.keys;
        auto& values = kv.values;
        auto& position = kv.position;
        const int row = short_kv ? 0 : position;
        if (position >= (short_kv ? short_kv->capacity : kv.capacity))
            throw std::runtime_error("attention capacity exceeded");
        T* q = scratch.data();
        T* context = q + query_width;
        // Observe the attention reader before QKV quantizes x in place.
        // Only the host copy is narrowed to the --history FP32 format.
        if (indexer_trace && w.source == 12) {
            indexer_trace->append(position, trace_values(x, width));
            if constexpr (std::is_same_v<T, double>) {
                float* capture = scale_row ? scale_row->data() : nullptr;
                if (indexer_keys) indexer_keys->append(position, x, q, capture);
                if (indexer_queries) indexer_queries->append(position, x, q, capture);
                if (capture) indexer_scales.append(position, trace_values(capture, scale_columns));
            }
        }
        if constexpr (std::is_same_v<T, double>) {
            // Keep the index key in the first 128 context lanes until the
            // page write completes, before attention reuses those lanes.
            if (short_kv && !short_kv->index_keys.empty())
                short_kv->project_index(w.state_slot, x, q, context);
        }
        if (w.qscale) {
            dynamic_round<<<1, 128>>>(x, nullptr, x, width / 32);
            scaled_project<double><<<query_width, 128>>>(w.wq, w.qscale.data(), x, width, q);
            scaled_project<double><<<head_dim, 128>>>(w.wk, w.kscale.data(), x, width, keys.data() + row * head_dim);
            scaled_project<double><<<head_dim, 128>>>(w.wv, w.vscale.data(), x, width, values.data() + row * head_dim);
        } else {
            linear(query_width, w.wq, x, width, q);
            linear(head_dim, w.wk, x, width, keys.data() + row * head_dim);
            linear(head_dim, w.wv, x, width, values.data() + row * head_dim);
        }
        if (short_kv) {
            if constexpr (std::is_same_v<T, double>)
                short_kv->attend(w.state_slot, position, q, keys.data(), values.data(), context);
            else throw std::logic_error("short KV requires double projections");
        } else if (w.qscale) {
            attend<double><<<query_heads, 128>>>(q, keys.data(), values.data(), position + 1, context);
        } else {
            attend<><<<query_heads, 128>>>(q, keys.data(), values.data(), position + 1, context);
        }
        ++position;
        if (w.qscale) {
            dynamic_round<<<1, 128>>>(context, nullptr, context, query_width / 32);
            scaled_project<double><<<width, 128>>>(w.wo, w.oscale.data(), context, query_width, y);
        } else {
            linear(width, w.wo, context, query_width, y);
        }
    }

    void dense_projection(Weight w, const float* scales, T* x, int cols, T* y, int channels, int rows) {
        if constexpr (std::is_same_v<T,double>) {
            if (short_kv && short_kv->deferred)
                return sm120_native::linear(w, scales, x, cols, y, channels, rows, true, 0, tuned);
        }
        scaled_project<double><<<dim3(channels, rows), 128>>>(w, scales, x, cols, y);
    }

    void step(const Layer& w, int rows = 1, sm120_native::Batch* loan = nullptr) {
        if (rows < 1 || rows > max_rows || (rows > 1 && !wide))
            throw std::logic_error("invalid target batch");
        if (wide) read_mix<double><<<dim3(1, rows), 128>>>(residual.data(), w.read, w.norm, input.data(), eps);
        else read_mix<T><<<1, 128>>>(residual.data(), w.read, w.norm, input.data(), eps);
        if (w.kind == Layer::Kind::dense) {
            if (rows > 1 && (!w.qscale || !w.oscale))
                throw std::logic_error("missing batch projection scales");
            if (w.qscale) {
                dynamic_round<<<(rows * width / 32 + 127) / 128, 128>>>(input.data(), nullptr, input.data(), rows * width / 32);
                dense_projection(w.up, w.qscale.data(), input.data(), width, scratch.data(), hidden, rows);
            } else linear(hidden, w.up, input.data(), width, scratch.data());
            activation<<<dim3(hidden / 128, rows), 128>>>(scratch.data());
            if (w.oscale) {
                dynamic_round<<<(rows * hidden / 32 + 127) / 128, 128>>>(scratch.data(), nullptr, scratch.data(), rows * hidden / 32);
                dense_projection(w.down, w.oscale.data(), scratch.data(), hidden, update.data(), width, rows);
            } else linear(width, w.down, scratch.data(), hidden, update.data());
        } else if (loan && w.kind == Layer::Kind::delta && rows > 1) {
            if constexpr (std::is_same_v<T,double>) mixer_tile(w, rows, *loan);
            else throw std::logic_error("native tile requires double");
        } else {
            // A layer owns one causal history. Advance its rows in order before
            // the next layer sees any of them, including on a rejected suffix.
            for (int i = 0; i < rows; ++i) {
                auto* x = input.data() + i * width;
                auto* y = update.data() + i * width;
                if (w.kind == Layer::Kind::attention) attention(w, x, y);
                else mixer(w, w.state_slot, x, y);
            }
        }
        if (wide) write_mix<double><<<dim3(streams * width / 128, rows), 128>>>(residual.data(), w.retain, w.write, update.data());
        else write_mix<T><<<streams * width / 128, 128>>>(residual.data(), w.retain, w.write, update.data());
        check(cudaGetLastError());
    }

    void trace(std::ostream* sink, int i = 0) {
        if (!sink) return;
        auto row = trace_values(residual.data() + i * streams * width, streams * width);
        for (float x : row)
            if (!std::isfinite(x)) throw std::runtime_error("nonfinite residual");
        sink->write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(float));
    }
};

// Dense and attention projections store FP32. Shared experts retain the
// accumulator until activation rounding or the residual update.
template<class Acc, bool keep, class T>
__global__ void scaled_project(Weight w, const float* scale, const T* x, int cols, T* y) {
    x += blockIdx.y * cols;
    y += blockIdx.y * gridDim.x;
    int row = blockIdx.x;
    Acc dot = 0;
    for (int i = threadIdx.x; i < cols; i += 128) {
        int at = row * cols + i;
        float s = scale[at / 32];
        dot += Acc(e4m3(bf(w, at) / s) * s) * Acc(x[i]);
    }
    Acc result = sum(dot);
    if (threadIdx.x == 0) y[row] = keep ? result : float(result);
}

// The draft has one residual stream and its own KV. Its inputs are the next
// token's embedding and the target readout, never the target attention cache.
template<class T, class Out>
__global__ void draft_norm(const T* x, Weight norm, Out* y) {
    auto value = [=](int i) -> double {
        if constexpr (std::is_same_v<T, std::uint16_t>) return bf(x, i);
        else return x[i];
    };
    double ss = 0;
    for (int i = threadIdx.x; i < width; i += 128) {
        const double v = value(i);
        ss += v * v;
    }
    const double scale = 1. / sqrt(sum(ss) / width + 1e-5);
    for (int i = threadIdx.x; i < width; i += 128) y[i] = value(i) * scale * bf(norm, i);
}

__global__ void draft_merge(double* routed, const float* shared, const float* residual) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    routed[i] = residual[i] + (routed[i] + shared[i]);
}

struct DraftProjection {
    int rows, cols;
    Weight weight;
    FloatView scales;

    DraftProjection(Weights& w, const std::string& name, int m, int n)
        : rows(m), cols(n), weight(w.load(name, {uint64_t(m), uint64_t(n)})),
          scales(w.scales(name, m * n / 32)) {}

    void apply(const float* rounded, float* out) {
        scaled_project<double><<<rows, 128>>>(weight, scales.data(), rounded, cols, out);
    }
};

struct DraftMoE {
    const std::string p = "mtp_layers.0.";
    // Rounding the routed branch before the final norm can flip an FP8
    // midpoint on the next recursive step. Only narrow its diagnostic trace.
    Gate<double> gate;
    Experts<double> routed;
    Values<double> shortcut_input{width};
    Weight shortcut, ffn, final_norm;
    DraftProjection up, down;
    Floats x{width}, hidden{expert_hidden}, shared{width};

    explicit DraftMoE(Weights& w)
        : gate(w, p), routed(w, p),
          shortcut(w.load(p + "shortcut_moe_pre_norm.weight", {width})),
          ffn(w.load(p + "ffn_norm.weight", {width})),
          final_norm(w.load("mtp_norm.weight", {width})),
          up(w, p + "shared_experts.w1.weight", expert_hidden, width),
          down(w, p + "shared_experts.w2.weight", width, expert_hidden) {
        routed.reporting = false;
    }

    template<class Emit>
    const float* step(const float* fused, float* residual, Emit emit, bool trace_gate) {
        // Single stream: the shortcut bypasses attention, only the shared
        // expert sees its update. WO has already been emitted.
        draft_norm<<<1, 128>>>(fused, shortcut, shortcut_input.data());
        gate.select<double>(shortcut_input.data(), trace_gate);
        routed.trace<double>(gate, shortcut_input.data(), 1e-5);
        emit(routed.result.data(), width);
        add_routed<<<width / 128, 128>>>(residual, fused);
        draft_norm<<<1, 128>>>(residual, ffn, x.data());
        dynamic_round<<<1, 128>>>(x.data(), nullptr, x.data(), width / 32);
        up.apply(x.data(), hidden.data());
        expert_activation<<<expert_hidden / 128, 128>>>(hidden.data());
        dynamic_round<<<1, 128>>>(hidden.data(), nullptr, hidden.data(), expert_hidden / 32);
        down.apply(hidden.data(), shared.data());
        check(cudaGetLastError());
        emit(shared.data(), width);
        draft_merge<<<width / 128, 128>>>(routed.result.data(), shared.data(), residual);
        draft_norm<<<1, 128>>>(routed.result.data(), final_norm, x.data());
        check(cudaGetLastError());
        emit(x.data(), width);
        return x.data();
    }
};

struct DraftDecoder {
    Weight table, head, e, h, norm;
    const std::string a = "mtp_layers.0.attention.";
    DraftProjection fuse, q, k, v, o;
    std::unique_ptr<DraftMoE> moe;
    std::unique_ptr<Floats> logits;
    Floats input{2 * width}, fused{width}, query{query_width}, context{query_width}, output{width};

    DraftDecoder(Weights& w, Weight embedding, Weight readout, bool with_moe)
        : table(embedding), head(readout), e(w.load("mtp_norm_e.weight", {width})),
          h(w.load("mtp_norm_h.weight", {width})),
          norm(w.load("mtp_layers.0.attention_norm.weight", {width})),
          fuse(w, "mtp_linear.weight", width, 2 * width),
          q(w, a + "wq.weight", query_width, width),
          k(w, a + "wk.weight", head_dim, width),
          v(w, a + "wv.weight", head_dim, width),
          o(w, a + "wo.weight", width, query_width),
          moe(with_moe ? std::make_unique<DraftMoE>(w) : nullptr),
          logits(head ? std::make_unique<Floats>(vocab) : nullptr) {}

    // Rebuilding committed history only needs the fusion and KV projections.
    void append(float* k_base, float* v_base, unsigned position, unsigned token,
                const float* state) {
        draft_norm<<<1, 128>>>(table + token * width, e, input.data());
        draft_norm<<<1, 128>>>(state, h, input.data() + width);
        dynamic_round<<<2, 128>>>(input.data(), nullptr, input.data(), 2 * width / 32);
        fuse.apply(input.data(), fused.data());
        draft_norm<<<1, 128>>>(fused.data(), norm, input.data());
        dynamic_round<<<1, 128>>>(input.data(), nullptr, input.data(), width / 32);
        // Rewinding invalidates the suffix. Overwrite this row before the inclusive read.
        auto key_row = k_base + position * head_dim;
        auto value_row = v_base + position * head_dim;
        k.apply(input.data(), key_row);
        v.apply(input.data(), value_row);
        check(cudaGetLastError());
    }

    template<class Emit>
    unsigned step(float* k_base, float* v_base, unsigned position, unsigned token,
                  const float* state, Emit emit, bool trace_gate) {
        append(k_base, v_base, position, token, state);
        auto key_row = k_base + position * head_dim;
        auto value_row = v_base + position * head_dim;
        q.apply(input.data(), query.data());
        attend<double><<<query_heads, 128>>>(query.data(), k_base, v_base,
                                            position + 1, context.data());
        check(cudaGetLastError());
        emit(fused.data(), width);
        emit(query.data(), query_width);
        emit(key_row, head_dim);
        emit(value_row, head_dim);
        emit(context.data(), query_width);
        dynamic_round<<<1, 128>>>(context.data(), nullptr, context.data(), query_width / 32);
        o.apply(context.data(), output.data());
        check(cudaGetLastError());
        emit(output.data(), width);
        if (!moe) return 0u;
        // Gate writes its own binary record, independently of the row emitter.
        const float* hidden = moe->step(fused.data(), output.data(), emit, trace_gate);
        if (head) {
            project<double><<<vocab, 128>>>(head, hidden, width, logits->data());
            check(cudaGetLastError());
            auto scores = emit(logits->data(), vocab);
            return static_cast<unsigned>(std::max_element(scores.begin(), scores.end()) - scores.begin());
        }
        return 0u;
    }
};

void draft_attention(const std::filesystem::path& root, std::string_view mode) {
    struct Row {
        uint32_t position, token;
        float hidden[width];
    };
    static_assert(sizeof(Row) == (width + 2) * 4);
    const bool paired = mode == "--mtp-pair";
    const bool recursive = paired || mode == "--mtp-recursive";
    struct Seed { Row row; uint32_t steps = 1, lane = 0; };
    std::vector<Seed> rows;
    unsigned lengths[2]{}, capacity = 0, total = 0;
    while (std::cin.peek() != std::char_traits<char>::eof()) {
        auto& [r, steps, lane] = rows.emplace_back();
        // Pair records begin with a lane (0/1) or a standalone cancel (2/3).
        // Validate the entire stream before emitting any diagnostic rows.
        if (paired) {
            uint32_t op;
            if (!std::cin.read(reinterpret_cast<char*>(&op), sizeof(op)) || op > 3)
                throw std::invalid_argument("invalid draft lane");
            lane = op % 2;
            if (op >= 2) {
                if (!lengths[lane]) throw std::invalid_argument("inactive draft lane");
                lengths[lane] = 0;
                steps = 0;
                continue;
            }
        }
        auto& length = lengths[lane];
        if (!std::cin.read(reinterpret_cast<char*>(&r), sizeof(r)) ||
            (recursive && !std::cin.read(reinterpret_cast<char*>(&steps), sizeof(steps))) ||
            r.position > length || r.token >= vocab || !steps || steps > top_k - total)
            throw std::invalid_argument("invalid draft row");
        for (float v : r.hidden)
            if (!std::isfinite(v)) throw std::invalid_argument("nonfinite draft input");
        total += steps;
        length = r.position + steps;
        capacity = std::max(capacity, length);
    }
    if (rows.empty() || std::cin.bad()) throw std::invalid_argument("invalid draft stream");
    verify_metadata(root);
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    device::require_sm120(prop.major, prop.minor);
    kestrel::Checkpoint cp(root);
    Weights w{cp, {}, nullptr};
    auto table = w.load("tok_embeddings.weight", {vocab, width});
    Weight head = (recursive || mode == "--mtp-logits") ? w.load("output.weight", {vocab, width}) : nullptr;
    DraftDecoder decoder(w, table, head, mode != "--mtp-attention");
    Floats target(width);
    const size_t stride = capacity * head_dim;
    const size_t elements = paired ? 2 * stride : stride;
    Floats keys(elements), values(elements);
    auto emit = [](const auto* data, int size) {
        auto host = trace_values(data, size);
        for (float x : host)
            if (!std::isfinite(x)) throw std::runtime_error("nonfinite draft output");
        if (!std::cout.write(reinterpret_cast<const char*>(host.data()), size * sizeof(float)))
            throw std::runtime_error("draft trace write failed");
        return host;
    };
    for (const auto& [r, steps, lane] : rows) {
        auto k_base = keys.data() + lane * stride;
        auto v_base = values.data() + lane * stride;
        if (!steps) {
            check(cudaMemset(k_base, 0, stride * sizeof(float)));
            check(cudaMemset(v_base, 0, stride * sizeof(float)));
            check(cudaDeviceSynchronize());
            continue;
        }
        check(cudaMemcpy(target.ptr, r.hidden, sizeof(r.hidden), cudaMemcpyHostToDevice));
        unsigned token = r.token;
        for (unsigned i = 0; i < steps; ++i) {
            // The next fusion consumes the normalized draft state before the
            // next MoE call reuses that buffer on the same stream.
            token = decoder.step(k_base, v_base, r.position + i, token,
                                 i ? decoder.moe->x.data() : target.data(), emit, true);
        }
    }
}

struct Shared {
    Weight read, norm, up, down, write, retain;
    FloatView up_scale, down_scale;
    static FloatView scales(Weights& w, const std::string& name) {
        return w.scales(name, width * expert_hidden / 32, false);
    }
    explicit Shared(Weights& w, bool fp8, int layer = 5) {
        const auto p = "layers." + std::to_string(layer) + ".";
        read = w.load(p + "ffn_connection.reader.read_logit", {streams});
        norm = w.load(p + "ffn_norm.weight", {width});
        up = w.load(p + "shared_experts.w1.weight", {expert_hidden, width});
        down = w.load(p + "shared_experts.w2.weight", {width, expert_hidden});
        if (fp8) {
            up_scale = scales(w, p + "shared_experts.w1.weight");
            down_scale = scales(w, p + "shared_experts.w2.weight");
        }
        write = w.load(p + "ffn_connection.writer.write_logit", {streams});
        retain = w.load(p + "ffn_connection.writer.discount.retention_logit", {streams});
    }
    template<class Acc, class T>
    static void apply(Weight w, const FloatView& scale, T* input, int cols, int rows, T* output) {
        if (!scale) {
            project<T><<<rows, 128>>>(w, input, cols, output);
            return;
        }
        // Each thread owns its entire group, so the scratch input can be reused in place.
        dynamic_round<<<(cols / 32 + 127) / 128, 128>>>(input, nullptr, input, cols / 32);
        scaled_project<Acc, true><<<rows, 128>>>(w, scale.data(), input, cols, output);
    }
    template<class Acc, class T>
    void step(Session<T>& s, T* residual, T* routed, std::ostream* sink) {
        if (up_scale) read_mix<double><<<1, 128>>>(residual, read, norm, s.input.data(), s.eps);
        else read_mix<T><<<1, 128>>>(residual, read, norm, s.input.data(), s.eps);
        apply<Acc>(up, up_scale, s.input.data(), width, expert_hidden, s.scratch.data());
        expert_activation<<<expert_hidden / 128, 128>>>(s.scratch.data());
        apply<Acc>(down, down_scale, s.scratch.data(), expert_hidden, width, s.update.data());
        if (down_scale && sink) {
            auto row = trace_values(s.update.data(), width);
            for (float x : row)
                if (!std::isfinite(x)) throw std::runtime_error("nonfinite shared output");
            sink->write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(float));
        }
        add_routed<<<width / 128, 128>>>(s.update.data(), routed);
        write_mix<Acc><<<streams * width / 128, 128>>>(residual, retain, write, s.update.data());
        check(cudaGetLastError());
    }
};

// An E consumes the preceding mixer's shortcut and post-mixer residual.
// Dense stages have their own source index and no shortcut.
template<class T>
struct Stage {
    Layer layer;
    std::unique_ptr<Router<T>> router;
    std::unique_ptr<Experts<T>> moe;
    std::unique_ptr<Shared> shared;

    Stage(Weights& weights, int source, bool paired)
        : layer(weights, source, true, true) {
        if (!paired) return;
        if (layer.kind == Layer::Kind::dense) throw std::invalid_argument("invalid MoE pairing");
        router = std::make_unique<Router<T>>(weights, source);
        moe = std::make_unique<Experts<T>>(weights, source);
        moe->reporting = false;
        shared = std::make_unique<Shared>(weights, true, source);
    }
};

template<class T>
struct Readout {
    Weight read, norm, output;
    Values<T> scores;

    explicit Readout(Weights& w, int rows)
        : read(w.load("wide_residual_readout.read_logit", {streams})),
          norm(w.load("norm.weight", {width})),
          output(w.load("output.weight", {vocab, width})), scores(rows * vocab) {}

    void mix(Session<T>& s, int rows = 1) {
        read_mix<double><<<dim3(1, rows), 128>>>(s.residual.data(), read, norm, s.input.data(), s.eps);
        check(cudaGetLastError());
    }

    void project_rows(Session<T>& s, int rows) {
        mix(s, rows);
        project<double><<<dim3(vocab, rows), 128>>>(output, s.input.data(), width, scores.data());
        check(cudaGetLastError());
    }

    int prediction(Session<T>& s, int i) {
        auto logits = trace_values(scores.data() + i * vocab, vocab);
        for (float v : logits)
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite logit");
        if (s.trace_out) {
            auto hidden_row = trace_values(s.input.data() + i * width, width);
            s.trace_out->write(reinterpret_cast<const char*>(hidden_row.data()), width * sizeof(float));
            s.trace_out->write(reinterpret_cast<const char*>(logits.data()), vocab * sizeof(float));
        }
        return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    int next(Session<T>& s) {
        project_rows(s, 1);
        return prediction(s, 0);
    }
};

int parse(std::string_view s) {
    return bench::token_id(s, vocab);
}

#ifdef KESTREL_IMAGE_CHAT
template<class T>
__global__ void store_seed(const T* input, float* dest) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    dest[i] = float(input[i]);
}

// The target owns the history, including provisional rows until rollback.
// Draft row p uses hidden[p] with the token consumed at p+1.
struct LiveDraft : bench::DraftHistory {
    DraftDecoder decoder;
    Floats hidden, keys, values;
    size_t capacity;
    std::ofstream trace;

    LiveDraft(Weights& w, Weight table, Weight head, size_t n)
        : decoder(w, table, head, true), hidden(n * width),
          keys(n * head_dim), values(n * head_dim), capacity(n) {
        tokens.reserve(n);
        if (const char* path = std::getenv("KESTREL_DRAFT_TRACE")) {
            trace.exceptions(std::ios::badbit | std::ios::failbit);
            trace.open(path, std::ios::binary);
        }
    }

    template<class T>
    void record(int token, const T* input) {
        if (tokens.size() >= capacity) throw std::out_of_range("target history full");
        store_seed<<<width / 128, 128>>>(input, hidden.data() + tokens.size() * width);
        check(cudaGetLastError());
        tokens.push_back(token);
    }

    std::vector<int> propose(size_t depth, bench::DraftRequests* requests) {
        if (tokens.size() < 2 || !depth || depth > capacity - tokens.size())
            throw std::out_of_range("invalid live draft window");
        if (requests) requests->depths.push_back(depth);
        auto scores = [&](const auto* data, int size) {
            if (size != vocab) return std::vector<float>{};
            auto host = trace_values(data, vocab);
            for (float x : host)
                if (!std::isfinite(x)) throw std::runtime_error("nonfinite draft score");
            if (trace.is_open())
                trace.write(reinterpret_cast<const char*>(host.data()), vocab * sizeof(float));
            return host;
        };
        return generate(depth, bench::image_eos,
            [&](size_t row, int token) {
                decoder.append(keys.data(), values.data(), row, token, hidden.data() + row * width);
            },
            [&](size_t row, int token, bool recursive) {
                const float* state = recursive ? decoder.moe->x.data() : hidden.data() + row * width;
                return decoder.step(keys.data(), values.data(), row, token, state, scores, false);
            });
    }
};

std::vector<size_t> image_cuts(std::string_view spec, const std::vector<bench::ImagePrompt>& prompts) {
    std::vector<size_t> cuts;
    for (;;) {
        auto comma = spec.find(',');
        size_t end = parse(spec.substr(0, comma));
        if (!end || (!cuts.empty() && end <= cuts.back()) || end >= top_k)
            throw std::invalid_argument("expected increasing interior image cuts");
        cuts.push_back(end);
        if (comma == spec.npos) break;
        spec.remove_prefix(comma + 1);
    }
    for (const auto& prompt : prompts)
        if (cuts.back() >= prompt.tokens.size())
            throw std::invalid_argument("image cut outside prompt");
    return cuts;
}

// Alternate complete chunks, never individual kernels. A slot owns its history
// and projections until completion or cancellation. Only scratch and weights
// used by advance/readout can be shared across the two synchronized calls.
template<class T, class Advance>
void image_chunks(const kestrel::Checkpoint& cp, const std::vector<bench::ImagePrompt>& prompts,
                  std::span<const size_t> cuts, Session<T>& first, Session<T>* second,
                  Readout<T>& readout, int count, Advance advance) {
    const size_t lanes = second ? 2 : 1;
    for (size_t base = 0; base < prompts.size(); base += lanes) {
        std::optional<bench::ImageRows> images[2];
        for (size_t lane = 0; lane < lanes; ++lane) {
            images[lane].emplace(cp, prompts[base + lane]);
            (lane ? *second : first).reset();
        }
        for (size_t part = 0; part <= cuts.size(); ++part) {
            const bool final = part == cuts.size();
            const size_t start = part ? cuts[part - 1] : 0;
            for (size_t lane = 0; lane < lanes; ++lane) {
                if (!images[lane]) continue;
                auto& slot = lane ? *second : first;
                const auto& tokens = prompts[base + lane].tokens;
                const size_t end = final ? tokens.size() : cuts[part];
                for (size_t pos = start; pos < end; ++pos) {
                    advance(slot, tokens[pos], images[lane]->at(pos));
                    if (slot.trace_out && pos + 1 < tokens.size()) readout.next(slot);
                }
                check(cudaDeviceSynchronize());
                for (const auto& kv : slot.attention_cache)
                    if (size_t(kv->position) != end)
                        throw std::runtime_error("image prefill KV position mismatch");
                if (final) {
                    if (second) std::cout << "slot " << lane << ' ';
                    for (int n = 0; n < count; ++n) {
                        int id = readout.next(slot);
                        std::cout << id << (n + 1 == count ? '\n' : ' ') << std::flush;
                        if (n + 1 < count) advance(slot, id, nullptr);
                    }
                    continue;
                }
                if (slot.trace_out) slot.trace_out->flush();
                if (second) std::cout << "slot " << lane << ' ';
                std::cout << "prefilled " << end << '\n' << std::flush;
                std::string action;
                if (!std::getline(std::cin, action) || std::cin.eof() ||
                    (action != "next" && action != "cancel"))
                    throw std::invalid_argument("expected next or cancel followed by newline");
                if (action == "cancel") {
                    slot.finish_request(true);
                    images[lane].reset();
                    if (second) std::cout << "slot " << lane << ' ';
                    std::cout << "cancelled\n" << std::flush;
                }
            }
        }
    }
}
#endif
} // namespace

// Existing modes keep their FP32 buffers and their original accumulator choices.
template<class T>
void run(int argc, char** argv, const std::vector<bench::ImagePrompt>& prompts = {},
         std::span<const size_t> cuts = {}, bool fp8_kv = false, bool index_keys = false,
         bool check_index = false, bool rank_index = false, bool selected_index = false,
         std::string_view dsa_mode = {}) {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    const bool compare_dsa = mode == "--native-dsa";
    const bool curve = mode == "--native-curve";
    const bool fixed_samples = mode == "--native-bench" || curve;
    const bool generate_native = mode == "--native" || fixed_samples;
    const bool native_forward = mode == "--native-layers" || compare_dsa || generate_native;
    const bool native_core = mode == "--native-check" || mode == "--native-layout" || native_forward;
    const bool resident_greedy = mode == "--resident-greedy" || native_core;
    const bool resident_step = mode == "--resident-step";
    const bool resident = resident_greedy || resident_step;
    if (fp8_kv && (!resident || !std::is_same_v<T, double>))
        throw std::invalid_argument("FP8 KV requires resident double decoding");
    const bool through = mode == "--through-stage";
    const bool stepped = mode == "--step" || resident_step;
    const bool rewind = mode == "--image-rewind";
    const bool policy = mode == "--image-policy";
    const bool live = policy && std::string_view(argv[6]) == "live";
    const bool trial = mode == "--image-trial" || policy;
    const bool stop_at_eos = mode == "--image-answer" || rewind || trial;
    const bool greedy = stepped || mode == "--greedy" || resident_greedy || !prompts.empty();
    const bool text_output = greedy || mode == "--logits";
    const bool block12 = text_output || through || (argc > 1 && std::string_view(argv[1]) == "--block12");
    const bool attention12 = block12 || (argc > 1 && std::string_view(argv[1]) == "--attention12");
    const bool delta11 = attention12 || (argc > 1 && std::string_view(argv[1]) == "--delta11");
    const bool block9 = delta11 || (argc > 1 && std::string_view(argv[1]) == "--block9");
    const bool delta9 = block9 || (argc > 1 && std::string_view(argv[1]) == "--delta9");
    const bool block7 = delta9 || (argc > 1 && std::string_view(argv[1]) == "--block7");
    const bool delta7 = block7 || (argc > 1 && std::string_view(argv[1]) == "--delta7");
    const bool prefix_fp8 = delta7 || (argc > 1 && std::string_view(argv[1]) == "--prefix-fp8");
    const bool dense_fp8 = prefix_fp8 || (argc > 1 && std::string_view(argv[1]) == "--dense-fp8");
    const bool block_fp8 = prefix_fp8 || (argc > 1 && std::string_view(argv[1]) == "--block-fp8");
    const bool attention_fp8 = block_fp8 || (argc > 1 && std::string_view(argv[1]) == "--attention-fp8");
    const bool with_attention = attention_fp8 || (argc > 1 && std::string_view(argv[1]) == "--attention");
    const bool with_route = argc > 1 && std::string_view(argv[1]) == "--route";
    const bool with_experts = argc > 1 && std::string_view(argv[1]) == "--experts";
    const bool fp8 = block_fp8 || (argc > 1 && std::string_view(argv[1]) == "--shared-fp8");
    const bool with_block = fp8 || (argc > 1 && std::string_view(argv[1]) == "--block");
    startup::Options options;
    const int root = resident ? bench::resident_root(argc, argv, options.reserve_mib) :
                     through || greedy ? 3 :
                     dense_fp8 || with_attention || with_route || with_experts || with_block ? 2 : options.parse(argc, argv);
    if (argc <= root + 1)
        throw std::invalid_argument("usage: kestrel-prefix [--logits|--greedy N|--step N|--resident-greedy N [--reserve-mib N]|--resident-step N [--reserve-mib N]|--through-stage N|--block12|--attention12|--delta11|--block9|--delta9|--block7|--delta7|--prefix-fp8|--dense-fp8|--attention|--attention-fp8|--route|--experts|--block|--shared-fp8|--block-fp8 | [--lora DIR] [--auto DIR] [--chunk-mib N] [--reserve-mib N]] CHECKPOINT ID [ID|reset ...] (selected --resident-greedy accepts --stdin-ids and selected --resident-step accepts --stdin-prompt or --stdin-replay instead of IDs)");
    const int count = greedy ? parse(argv[2]) : 0;
    if (greedy && (count < 1 || count > top_k))
        throw std::invalid_argument("invalid generation length");
    // The first prediction seeds MTP. The last one has no following input.
    std::vector<int> proposals;
    std::optional<size_t> anchor, retry_anchor;
    if (trial && !live) {
        std::string_view spec(argv[policy ? 6 : 4]);
        for (;;) {
            const auto comma = spec.find(',');
            const int id = parse(spec.substr(0, comma));
            if (id < 1000 || static_cast<int>(proposals.size()) + 2 >= count)
                throw std::invalid_argument("expected interior predictions and ordinary v15 tokens");
            proposals.push_back(id);
            if (comma == spec.npos) break;
            spec.remove_prefix(comma + 1);
        }
    }
    if (policy && std::string_view(argv[4]).starts_with("at=")) {
        const auto offsets = std::string_view(argv[4]).substr(3);
        const auto comma = offsets.find(',');
        anchor = parse(offsets.substr(0, comma));
        const auto requested = size_t(parse(argv[5]));
        if (comma != offsets.npos) {
            const auto* trials = std::getenv("KESTREL_INTERRUPT_TRIALS");
            retry_anchor = parse(offsets.substr(comma + 1));
            if (!live || prompts.size() != 2 || !trials || std::string_view(trials) != "indexed" ||
                *retry_anchor == *anchor || *retry_anchor + requested + 2 > size_t(count))
                throw std::invalid_argument("expected two distinct indexed live windows");
        }
        if (*anchor + requested + 2 > size_t(count) || (!live && proposals.size() != requested))
            throw std::invalid_argument("invalid anchored window");
    }
    const int last = text_output ? 71 : through ? parse(argv[2]) : block12 ? 13 : attention12 ? 12 : delta11 ? 11 :
                     block9 ? 10 : delta9 ? 9 : block7 ? 8 : delta7 ? 7 : with_block ? 6 :
                     with_attention ? 5 : 4;
    if (through && (last < 14 || last >= 72))
        throw std::invalid_argument("expected a stage from 14 to 71");
    const int branch_limit = rewind ? parse(argv[4]) : 0;
    if (rewind && (branch_limit < 1 || branch_limit > top_k))
        throw std::invalid_argument("invalid branch length");
    std::vector<int> tokens;
    std::vector<int> branch_prefixes;
    // Only the checked selected path can consume a history longer than
    // the dense kernel. The final prediction occupies no page but is
    // still part of the logical context.
    const int history_limit = curve ? kestrel::native::curve_limit :
                              selected_index ? int(kestrel::kMaxTokens) - 1 : top_k;
    bench::KvCapacity kv_capacity(history_limit);
    int length = 0;
    for (const auto& prompt : prompts) {
        const auto& row = prompt.tokens;
        if (row.empty() || row.size() > top_k) throw std::invalid_argument("invalid chat length");
        if (!tokens.empty()) tokens.push_back(-1);
        if (rewind) {
            // Only the pinned encoder emits user-end ID 4. Both branches
            // share this exact prompt and its projected image rows.
            auto end = std::find(row.begin(), row.end(), 4);
            if (end == row.end() || end + 1 == row.end())
                throw std::invalid_argument("rewind requires a reply and another user turn");
            const int prefix = static_cast<int>(end - row.begin()) + 1;
            branch_prefixes.push_back(prefix);
            kv_capacity.include(prefix, branch_limit);
        }
        kv_capacity.include(row.size(), count);
        tokens.insert(tokens.end(), row.begin(), row.end());
    }
    for (int i = root + 1; prompts.empty() && i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--stdin-ids") {
            tokens = bench::resident_stdin_ids(std::cin, resident_greedy && (selected_index || curve),
                                               argc - root - 1, history_limit, vocab);
            length = static_cast<int>(tokens.size());
            break;
        }
        if (arg == "--stdin-prompt") {
            tokens = bench::resident_stdin_prompt(std::cin, resident_step && selected_index,
                                                  argc - root - 1, history_limit, vocab);
            length = static_cast<int>(tokens.size());
            break;
        }
        if (arg == "--stdin-replay") {
            tokens = bench::resident_stdin_replay(std::cin, resident_step && selected_index,
                                                  argc - root - 1, history_limit, vocab);
            // Two identical prompts separated by one reset share the same KV space.
            length = static_cast<int>(tokens.size() / 2);
            break;
        }
        if (arg == "reset") {
            if (tokens.empty() || tokens.back() < 0 || i == argc - 1)
                throw std::invalid_argument("empty sequence");
            tokens.push_back(-1);
            if (length) kv_capacity.include(length, count);
            length = 0;
        } else {
            tokens.push_back(parse(arg));
            if ((with_attention || with_block) && ++length > history_limit)
                throw std::invalid_argument(selected_index ? "selected history exceeds context" :
                                            "attention requires at most 2048 tokens per sequence");
        }
    }
    if (length) kv_capacity.include(length, count);
    const int capacity = kv_capacity.rows();
    if (native_core)
        kestrel::native::require_request(tokens, count, !fp8_kv || (index_keys && !compare_dsa) || stepped ||
            !prompts.empty() || std::getenv("KESTREL_CONV_TRACE") ||
            std::getenv("KESTREL_MIXER_TRACE") || std::getenv("KESTREL_STEP_TRACE"), kestrel::Tp1{}, curve);
    if (curve) {
        auto enabled = [](const char* name) {
            const auto* flag = std::getenv(name);
            return flag && std::string_view(flag)=="1";
        };
        if (!enabled("KESTREL_NATIVE_BATCH_GDP") || !enabled("KESTREL_SM120_WARP") ||
            std::getenv("KESTREL_NATIVE_STAGES") || tokens.size()!=size_t(capacity))
            throw std::invalid_argument("curve requires GDP and WARP without stage profiling");
        if (capacity > top_k) {
            index_keys = rank_index = selected_index = true;
            dsa_mode = "native";
        }
    }
    const auto* projection_path = std::getenv("KESTREL_FP8_PROJECTION_TRACE");
    if (projection_path) {
        if (capacity > top_k) throw std::invalid_argument("projection capture requires a short prefix");
        bench::check_projection_capacity(tokens, count, stepped);
    }
    std::optional<kestrel::Lora> lora;
    if (through || text_output || options.enabled) verify_metadata(argv[root]);
    if (options.enabled && !options.adapter.empty()) lora = kestrel::read_lora(options.adapter);
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    device::require_sm120(prop.major, prop.minor);
    const auto resident_start = std::chrono::steady_clock::now();
    kestrel::Checkpoint cp(argv[root]);
    const auto& pattern = cp.layer_pattern();
    if (size_t(last) >= pattern.size()) throw std::invalid_argument("stage exceeds layer pattern");
    const auto end = pattern.begin() + last + 1;
    const int slots = std::count(pattern.begin(), end, 'M');
    const int kv_slots = std::max(1, int(std::count(pattern.begin(), end, '*')));
    if (fp8_kv && (kv_slots != int(kestrel::kLayers) || capacity > history_limit))
        throw std::invalid_argument("FP8 KV requires short Nano attention");
    std::optional<std::string> conv_path;
    if (const char* path = std::getenv("KESTREL_CONV_TRACE")) conv_path = path;
    const kestrel::PrefixWorkspace work{
        Session<T>::state_size, head_dim,
        streams * width + 2 * width + std::max(channels, hidden) + 2 * out + heads * (1 + steps),
        conv_path ? Session<T>::probe_size : 0};
    std::optional<startup::Upload> upload;
    if (options.enabled) {
        upload = startup::configure(options, argv[root], cp, prop, lora,
                                    work.required<T>(slots, kv_slots, capacity));
    }
    std::optional<bench::ResidentLayout> layout;
    std::optional<device::Resident> resident_device;
    bool resident_first_reported = false;
    kestrel::DeviceBudget budget{};
    std::optional<kestrel::DeviceBudget> pending_kv;
    int native_rows = 0;
    if (resident) {
        if (prop.integrated) throw std::runtime_error("resident mode requires discrete device");
        [[maybe_unused]] const kestrel::Tp1 tp1{};
        layout.emplace(cp);
        budget = kestrel::resident_budget<T>(
            layout->bytes,
            work.required<T>(slots, kv_slots, fp8_kv ? 1 : capacity),
            std::count(pattern.begin(), end, 'E'),
            sizeof(Routing<T>),
            options.reserve_mib * 1048576ULL);
        if (fp8_kv) {
            pending_kv = device::resident_kv_pending(capacity, selected_index, budget.reserve);
            budget = kestrel::paged_budget(budget, capacity, ShortKv::scratch_bytes + pending_kv->workspace);
        }
        size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (native_core) {
            // Session residual, input, update and dense scratch, plus
            // batched routed and shared projections. Reuse across layers.
            constexpr auto per_row = sizeof(double) * (streams * width + 2 * width + hidden +
                experts + latent * (3 + selected) + selected * expert_hidden + width) +
                sizeof(Routing<double>);
            auto cfg = kestrel::native::configure(prop.major, prop.minor, prop.integrated,
                pattern, tokens.size(), budget, free_bytes, sm120_native::Output::workspace, per_row, curve);
            budget = cfg.budget;
            native_rows = cfg.chunk;
        }
        budget.check_resident_capacity(free_bytes);
        resident_device.emplace(cp, *layout);
    }
    Weights weights{cp, {}, upload ? &*upload : nullptr,
                    resident_device ? &*resident_device : nullptr};
    // Keep the original serial diagnostic outside the validated live depth range.
    const int cap = live && std::string_view(argv[4]) != "off" ? parse(argv[5]) : 0;
    const int max_rows = native_core ? native_rows : (cap >= 2 && cap <= 3 && count > 3 ? cap : 1);
    auto readout = text_output ? std::make_unique<Readout<T>>(weights, native_core ? 1 : max_rows) : nullptr;
    auto table = weights.load("tok_embeddings.weight", {vocab, width});
    std::vector<Layer> layers;
    const int depth = with_attention || with_block ? 6 : 5;
    for (int i = 0; i < depth; ++i) layers.emplace_back(weights, i, attention_fp8, dense_fp8);
    std::vector<Stage<T>> tail;
    for (int i = 7; i <= last; ++i) {
        const bool paired = i < last && pattern[i + 1] == 'E';
        tail.emplace_back(weights, i, paired);
        if (paired) ++i;
    }
    upload.reset();
    weights.upload = nullptr;
    // The pinned params.json uses 1e-5 for text RMSNorm. Preserve legacy probes.
    std::ofstream step_trace;
    std::ostream* trace_out = greedy ? nullptr : &std::cout;
    if (stepped || !prompts.empty()) {
        if (const char* path = std::getenv("KESTREL_STEP_TRACE")) {
            step_trace.exceptions(std::ios::badbit | std::ios::failbit);
            step_trace.open(path, std::ios::binary);
            trace_out = &step_trace;
        }
    }
    Session<T> s(capacity, fp8 || attention_fp8 || dense_fp8, slots, kv_slots,
                 text_output ? 1e-5 : 1e-6, trace_out, conv_path, max_rows,
                 pending_kv);
    if (index_keys) {
        s.short_kv->profile.mode = dsa_mode;
        if (check_index && dsa_mode != "native")
            s.short_kv->readback.emplace(rank_index && dsa_mode != "quick");
        if (selected_index) {
            if (curve) s.short_kv->curve_ranks = std::make_unique<ShortKv::FinalRanks>();
            auto* tmp = s.short_kv->selected.emplace(1).data();
            // A rejected first tile writes only its verdict. Initialize the
            // adjacent payload once so even the failure copy reads defined bytes.
            check(cudaMemset(tmp->rows, 0, sizeof(tmp->rows)));
        }
        if (projection_path) s.short_kv->projections.emplace();
        for (const auto& prefix : bench::resident_key_prefixes(cp.tensors(), pattern)) {
            s.short_kv->index_keys.emplace_back(weights, prefix);
            if (rank_index) s.short_kv->index_queries.emplace_back(weights, prefix);
        }
    }
    const char* indexer_path = std::getenv("KESTREL_INDEXER12_TRACE");
    if (indexer_path) s.indexer_trace.emplace();
    const char* key_path = std::getenv("KESTREL_INDEXER12_KEYS");
    if (key_path) s.indexer_keys.emplace(weights);
    const char* query_path = std::getenv("KESTREL_INDEXER12_QUERIES");
    if (query_path) s.indexer_queries.emplace(weights);
    const char* scale_path = std::getenv("KESTREL_INDEXER12_SCALES");
    if (scale_path) s.scale_row.emplace(s.scale_columns);
    if (lora) s.adapter = std::make_unique<Adapter>(*lora);
    if (options.enabled) {
        size_t available, total;
        check(cudaMemGetInfo(&available, &total));
        std::cerr << "free_after=" << available << '\n';
        if (available < size_t(options.reserve_mib) * 1048576)
            throw std::runtime_error("insufficient VRAM after allocation to preserve reservation");
    }
    auto router = with_route || with_experts || with_block ? std::make_unique<Router<T>>(weights) : nullptr;
    auto moe = with_experts || with_block ? std::make_unique<Experts<T>>(weights) : nullptr;
    auto shared = with_block ? std::make_unique<Shared>(weights, fp8) : nullptr;
    if (with_block) moe->reporting = false;
    std::optional<sm120_native::Table> native_table;
    std::optional<sm120_native::Batch> batch;
    if (mode == "--native-layout" || native_forward) native_table.emplace(cp, *resident_device);
    if (native_forward) batch.emplace(native_rows);
    std::optional<sm120_native::PackedMatrices> matrices;
    if (native_forward) {
        const char* value = std::getenv("KESTREL_SM120_MATRIX");
        if (value && std::string_view(value) != "0") {
            if (std::string_view(value) != "1" || curve)
                throw std::invalid_argument("invalid matrix option or frozen curve");
            auto& pack = matrices.emplace();
            auto collect = [&](const Layer& l, const Shared* f) {
                if (l.kind == Layer::Kind::dense && l.qscale && l.oscale) {
                    pack.add(l.up,l.qscale.data(),width,hidden);
                    pack.add(l.down,l.oscale.data(),hidden,width);
                }
                if (f) {
                    pack.add(f->up,f->up_scale.data(),width,expert_hidden);
                    pack.add(f->down,f->down_scale.data(),expert_hidden,width);
                }
            };
            for (const auto& layer : layers) collect(layer,nullptr);
            for (const auto& stage : tail) collect(stage.layer,stage.shared.get());
            if (shared) {
                pack.add(shared->up,shared->up_scale.data(),width,expert_hidden);
                pack.add(shared->down,shared->down_scale.data(),expert_hidden,width);
            }
            pack.build(budget.reserve);
            std::cerr << "matrix_ready count=" << pack.entries.size() << " bytes=" << pack.bytes << '\n';
        }
    }
    if (native_forward) {
        const char* option = std::getenv("KESTREL_SM120_GROUP");
        if (option && std::string_view(option) != "0") {
            if (!matrices || std::string_view(option) != "1")
                throw std::invalid_argument("SM120 GROUP requires MATRIX");
            batch->reuse_count = std::make_unique<device::Buffer>(sizeof(int));
            check(cudaMemset(batch->reuse_count->ptr,0,sizeof(int)));
        }
    }
    if (resident) {
        check(cudaDeviceSynchronize());
        size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        budget.check_resident_reserve(free_bytes);
        const auto ready = std::chrono::steady_clock::now();
        if (!dsa_mode.empty()) s.short_kv->profile.ready = ready;
        const double load_ms = DsaProfile::Millis(ready - resident_start).count();
        if (s.short_kv)
            std::cerr << "resident_kv format=e4m3 scale=fp32 path="
                      << (capacity > top_k ? "selected" : "short") << " capacity=" << capacity
                      << " pages=" << s.short_kv->pool.table().size()
                      << " bytes=" << s.short_kv->pool.allocation_bytes() << '\n';
        std::cerr << "resident_ready tensors=" << cp.tensors().size()
                  << " bytes=" << layout->bytes
                  << " workspace=" << budget.workspace
                  << " reserve=" << budget.reserve
                  << " free_after=" << free_bytes
                  << " load_ms=" << load_ms << "\n";
    }
    if constexpr (std::is_same_v<T, double>) {
        if (mode == "--native-check" || mode == "--native-layout") {
            if (native_rows < 2) throw std::runtime_error("two rows required for Native check");
            const auto it = std::find_if(layers.begin(), layers.end(),
                [](const Layer& l){ return l.kind == Layer::Kind::dense; });
            if (it == layers.end() || !it->qscale) throw std::runtime_error("missing dense projection");
            for (int r = 0; r < native_rows; ++r)
                embed<<<streams * width / 128,128>>>(table, tokens[r], s.residual.data()+r*streams*width);
            read_mix<double><<<dim3(1,native_rows),128>>>(s.residual.data(), it->read,
                                                         it->norm, s.input.data(), s.eps);
            if (mode == "--native-layout") {
                const auto verified_bytes = native_table->audit(cp, *resident_device);
                std::cerr << "native_layout experts=" << kestrel::native::routed_layers*kestrel::native::expert_count
                          << " diagnostic_d2h_bytes=" << verified_bytes << '\n';
                // Independent host order, only in the diagnostic process.
                const auto n = size_t(native_rows) * width;
                std::vector<double> input(n), actual(n);
                std::vector<uint16_t> gates(streams), gains(width);
                for (int row = 0; row < native_rows; ++row)
                    check(cudaMemcpy(input.data()+row*width, s.residual.data()+row*streams*width,
                                     width*sizeof(double), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(actual.data(), s.input.ptr, n*sizeof(double), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(gates.data(), it->read, streams*2, cudaMemcpyDeviceToHost));
                check(cudaMemcpy(gains.data(), it->norm, width*2, cudaMemcpyDeviceToHost));
                auto as_float = [](uint16_t bits) {
                    const uint32_t high = uint32_t(bits) << 16;
                    float value;
                    std::memcpy(&value, &high, sizeof(value));
                    return value;
                };
                double worst = 0;
                for (int row = 0; row < native_rows; ++row) {
                    long double ss = 0;
                    for (int c = 0; c < width; ++c) {
                        auto& x = input[row*width+c];
                        long double mixed = 0;
                        for (auto g : gates) mixed += x/(1 + std::exp(-double(as_float(g))));
                        ss += mixed*mixed;
                        x = double(mixed);
                    }
                    for (int c = 0; c < width; ++c) {
                        const auto i = row*width+c;
                        const double ref = input[i]*as_float(gains[c])/std::sqrt(ss/width+s.eps);
                        const double err = std::abs(actual[i]-ref);
                        if (!std::isfinite(err) || err > 1e-10 * (1+std::abs(ref)))
                            throw std::runtime_error("Native RMS mismatch at " + std::to_string(i));
                        worst = std::max(worst, err);
                    }
                }
                std::cerr << "native_rms values=" << n << " max_abs=" << worst
                          << " diagnostic_d2h_bytes=" << 2*n*sizeof(double)+2*(streams+width) << '\n';
                return;
            }
            dynamic_round<<<(native_rows*width/32+127)/128,128>>>(
                s.input.data(), nullptr, s.input.data(), native_rows*width/32);
            check(cudaGetLastError());
            scaled_project<double><<<dim3(hidden,native_rows),128>>>(
                it->up, it->qscale.data(), s.input.data(), width, s.scratch.data());
            const size_t n = native_rows * hidden;
            std::vector<double> ref(n), actual(n);
            check(cudaMemcpy(ref.data(), s.scratch.ptr, n*sizeof(double), cudaMemcpyDeviceToHost));
            check(cudaMemset(s.scratch.ptr, 0xff, n*sizeof(double)));
            check(cudaDeviceSynchronize());
            const auto start = DsaProfile::Clock::now();
            sm120_native::linear(it->up, it->qscale.data(), s.input.data(),
                                 width, s.scratch.data(), hidden, native_rows, true);
            check(cudaDeviceSynchronize());
            const auto elapsed = DsaProfile::Millis(DsaProfile::Clock::now()-start).count();
            check(cudaMemcpy(actual.data(), s.scratch.ptr, n*sizeof(double), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < n; ++i)
                if (!std::isfinite(ref[i]) || ref[i] != actual[i])
                    throw std::runtime_error("bad Native projection at " + std::to_string(i));
            std::cerr << "native_check rows=" << native_rows << " values=" << n
                      << " projection_wall_ms=" << elapsed << " diagnostic_d2h_bytes="
                      << 2*n*sizeof(double) << '\n';
            return;
        }
    }
    // Match the wide prefix's projection accumulators at the MoE boundaries.
    auto run_routed = [&](Session<T>& s, Router<T>& r, Experts<T>& e, T* residual) {
        if (attention12) {
            r.template trace<double>(residual, s.input.data(), s.eps, false);
            e.template trace<double>(r, s.input.data(), s.eps);
        } else {
            r.template trace<T>(residual, s.input.data(), s.eps, false);
            e.template trace<T>(r, s.input.data(), s.eps);
        }
    };
    std::unique_ptr<Values<T>> shortcuts;
    if (max_rows > 1 && !native_core) shortcuts = std::make_unique<Values<T>>(max_rows * width);
    s.reset();
    // Each mixer stores both the recurrent matrix and convolution history.
    // KV rows are append-only. A rewound suffix is overwritten before use.
    const size_t state_bytes = size_t(s.delta_slots) * Session<T>::state_size * sizeof(T);
    std::optional<Buffer> saved;
    if (rewind || trial) saved.emplace(state_bytes);
    auto save_branch = [&](int keep) {
        for (const auto& kv : s.attention_cache)
            if (kv->position != keep) throw std::runtime_error("inconsistent KV positions");
        check(cudaMemcpy(saved->ptr, s.cache.ptr, state_bytes, cudaMemcpyDeviceToDevice));
    };
    auto restore_branch = [&](int keep) {
        check(cudaMemcpy(s.cache.ptr, saved->ptr, state_bytes, cudaMemcpyDeviceToDevice));
        for (auto& kv : s.attention_cache) kv->position = keep;
    };
    std::cout.exceptions(std::ios::badbit | std::ios::failbit);
    auto advance_rows = [&](Session<T>& s, std::span<const int> ids, const float* image,
                            std::span<std::ostringstream> traces) {
        if (ids.empty() || ids.size() > size_t(s.max_rows) || (image && ids.size() != 1))
            throw std::logic_error("invalid target rows");
        const int rows = int(ids.size());
        auto residual = [&](int i) { return s.residual.data() + i * streams * width; };
        auto sink = [&](int i) -> std::ostream* {
            return traces.empty() ? s.trace_out : &traces[i];
        };
        for (int i = 0; i < rows; ++i) {
            if (image)
                embed_image<<<streams * width / 128, 128>>>(image, residual(i));
            else
                embed<<<streams * width / 128, 128>>>(table, ids[i], residual(i));
        }
        check(cudaGetLastError());
        auto trace = [&] {
            if (!router || with_block)
                for (int i = 0; i < rows; ++i) s.trace(sink(i), i);
        };
        auto block = [&](const Layer& layer, Router<T>* r, Experts<T>* e, Shared* ffn) {
            // A routed shortcut reads the pre-mixer residual. Save it before
            // the next row reuses the same expert workspace.
            if (r) {
                for (int i = 0; i < rows; ++i) {
                    run_routed(s, *r, *e, residual(i));
                    if (rows > 1)
                        check(cudaMemcpy(shortcuts->data() + i * width, e->result.data(),
                                         width * sizeof(T), cudaMemcpyDeviceToDevice));
                }
            }
            s.step(layer, rows);
            trace();
            if (!ffn) return;
            for (int i = 0; i < rows; ++i) {
                T* routed = rows > 1 ? shortcuts->data() + i * width : e->result.data();
                if (attention12) ffn->step<double>(s, residual(i), routed, sink(i));
                else ffn->step<float>(s, residual(i), routed, sink(i));
            }
            trace();
        };
        trace();
        for (int i = 0; i < depth; ++i) {
            if (with_block && i == 5) block(layers[i], router.get(), moe.get(), shared.get());
            else block(layers[i], nullptr, nullptr, nullptr);
        }
        if (with_block) {
            for (auto& stage : tail)
                block(stage.layer, stage.router.get(), stage.moe.get(), stage.shared.get());
        } else {
            if (router) router->template trace<T>(s.residual.data(), s.input.data(), s.eps);
            if (moe) moe->template trace<T>(*router, s.input.data(), s.eps);
        }
    };
    auto advance = [&](Session<T>& s, int token, const float* image) {
        advance_rows(s, std::span<const int>(&token, 1), image, {});
    };
    if constexpr (std::is_same_v<T,double>) {
        if (native_forward) {
            const char* option = std::getenv("KESTREL_NATIVE_BATCH_GDP");
            const bool tiled = option && std::string_view(option) == "1";
            if (option && !tiled && std::string_view(option) != "0")
                throw std::invalid_argument("KESTREL_NATIVE_BATCH_GDP requires 0 or 1");
            if (tiled && (s.mixer_trace.is_open() || s.conv_probe))
                throw std::invalid_argument("batched GDP cannot produce serial mixer traces");
            size_t gdp_tiles = 0;
            sm120_native::Dispatch dispatch{};
            if (const char* value = std::getenv("KESTREL_SM120_WARP")) {
                if (std::string_view(value) == "1") batch->tuned = &dispatch;
                else if (std::string_view(value) != "0")
                    throw std::invalid_argument("KESTREL_SM120_WARP requires 0 or 1");
            }
            bool warp_qk = false;
            if (const char* value = std::getenv("KESTREL_SM120_QK")) {
                warp_qk = std::string_view(value) == "1";
                if (!warp_qk && std::string_view(value) != "0")
                    throw std::invalid_argument("KESTREL_SM120_QK requires 0 or 1");
                if (warp_qk && (!batch->tuned || !tiled || curve))
                    throw std::invalid_argument("SM120 QK requires GDP + WARP outside the frozen curve");
            }
            if (matrices && !warp_qk) throw std::invalid_argument("matrix requires QK");
            dispatch.packed = matrices ? &*matrices : nullptr;
            auto report_tiles = [&] {
                if (batch->reuse_count) {
                    int pairs = 0;
                    check(cudaMemcpy(&pairs,batch->reuse_count->ptr,sizeof(int),cudaMemcpyDeviceToHost));
                    check(cudaMemset(batch->reuse_count->ptr,0,sizeof(int)));
                    std::cerr << "sm120_group tiles=" << batch->grouped_tiles << " pairs=" << pairs
                              << " single=" << batch->single_tiles << " single_path=control audit_bytes=" << sizeof(int) << '\n';
                    batch->grouped_tiles = batch->single_tiles = 0;
                }
                if (matrices)
                    std::cerr << "sm120_matrix hits=" << dispatch.hits << " full=" << dispatch.full << '\n';
                if (warp_qk) {
                    std::cerr << "sm120_qk calls=" << s.short_kv->warp_qk_calls << '\n';
                    s.short_kv->warp_qk_calls = 0;
                }
                if (batch->tuned) {
                    std::cerr << "sm120_warp single=" << dispatch.single << " multi=" << dispatch.multi
                              << " expert=" << dispatch.expert << '\n';
                    dispatch = {};
                    dispatch.packed = matrices ? &*matrices : nullptr;
                }
                if (!tiled) return;
                std::cerr << "native_batch_gdp tiles=" << gdp_tiles << " chunk=" << native_rows << '\n';
                gdp_tiles = 0;
            };
            std::vector<Routing<double>> ref_picks;
            std::vector<double> ref_routed;
            size_t verified_routes = 0;
            std::unique_ptr<sm120_native::StageProfile> stages;
            if (const auto* value = std::getenv("KESTREL_NATIVE_STAGES")) {
                if (!fixed_samples || std::string_view(value) != "1")
                    throw std::invalid_argument("use KESTREL_NATIVE_STAGES=1 with --native-bench");
                stages = std::make_unique<sm120_native::StageProfile>();
                batch->profile = stages.get();
            }
            auto forward = [&](std::span<const int> ids, bool decoding=false) {
                const int n = int(ids.size());
                if (!n || n > native_rows) throw std::logic_error("bad native chunk");
                // Install only in the Native pass, after serial oracle capture.
                s.tuned = batch->tuned;
                s.short_kv->warp_qk = warp_qk;
                if (stages) stages->begin();
                for (int i=0; i<n; ++i)
                    embed<<<streams*width/128,128>>>(table, ids[i], s.residual.data()+i*streams*width);
                if (stages) stages->cut("embed");
                unsigned slot = 0;
                auto block = [&](Layer& layer, Router<double>* r, Experts<double>* e, Shared* f) {
                    if (r) batch->shortcut(s, *r, *e, native_table->at(slot++), n);
                    if (compare_dsa && r && slot == 1) {
                        std::vector<Routing<double>> picks(n);
                        std::vector<double> actual(n*width);
                        check(cudaMemcpy(picks.data(),batch->picks.ptr,n*sizeof(Routing<double>),cudaMemcpyDeviceToHost));
                        check(cudaMemcpy(actual.data(),batch->routed.ptr,actual.size()*sizeof(double),cudaMemcpyDeviceToHost));
                        for (int i=0; i<n; ++i) {
                            const auto& expected = ref_picks.at(verified_routes+i);
                            for (int j=0; j<selected; ++j)
                                if (picks[i].ids[j] != expected.ids[j] || picks[i].weights[j] != expected.weights[j])
                                    throw std::runtime_error("Native TopK mismatch");
                            for (int c=0; c<width; ++c)
                                if (actual[i*width+c] != ref_routed.at((verified_routes+i)*width+c))
                                    throw std::runtime_error("Native expert output mismatch");
                        }
                        verified_routes += n;
                    }
                    // Mixer/attention rows share one causal history. Dense
                    // and both expert paths consume the whole row tile.
                    s.step(layer,n,tiled ? &*batch : nullptr);
                    if (stages) stages->cut(layer.kind == Layer::Kind::delta ? "delta" :
                                            layer.kind == Layer::Kind::dense ? "dense" : "attention");
                    if (tiled && n > 1 && layer.kind == Layer::Kind::delta) ++gdp_tiles;
                    if (f) batch->finish(s,*f,n);
                    if (stages && f) stages->cut("shared");
                };
                for (int i=0; i<depth; ++i) {
                    if (i==5) block(layers[i],router.get(),moe.get(),shared.get());
                    else block(layers[i],nullptr,nullptr,nullptr);
                }
                for (auto& stage : tail)
                    block(stage.layer,stage.router.get(),stage.moe.get(),stage.shared.get());
                if (slot != kestrel::native::routed_layers) throw std::runtime_error("Native MoE count");
                s.tuned = nullptr;
                s.short_kv->warp_qk = false;
                if (stages) stages->collect(decoding);
            };
            if (mode == "--native-layers" || compare_dsa) {
                if (tokens.size() < 2 || tokens.size() > 32)
                    throw std::invalid_argument("Native diagnostic requires 2..32 IDs");
                auto pages = s.short_kv->pool.pages();
                auto clear = [&] {
                    s.reset();
                    check(cudaMemset(pages.data(),0,pages.size()));
                };
                auto bytes = [](const void* ptr, size_t count) {
                    kestrel::Bytes copy(count);
                    check(cudaMemcpy(copy.data(),ptr,count,cudaMemcpyDeviceToHost));
                    return copy;
                };
                constexpr size_t stride = streams*width;
                std::vector<double> expected(tokens.size()*stride);
                if (compare_dsa) {
                    ref_picks.resize(tokens.size());
                    ref_routed.resize(tokens.size()*width);
                }
                clear();
                for (size_t i=0; i<tokens.size(); ++i) {
                    advance(s,tokens[i],nullptr);
                    if (compare_dsa) {
                        check(cudaMemcpy(&ref_picks[i],router->result.ptr,sizeof(Routing<double>),cudaMemcpyDeviceToHost));
                        check(cudaMemcpy(ref_routed.data()+i*width,moe->result.ptr,width*sizeof(double),cudaMemcpyDeviceToHost));
                    }
                    check(cudaMemcpy(expected.data()+i*stride,s.residual.ptr,
                                     stride*sizeof(double),cudaMemcpyDeviceToHost));
                }
                auto state = bytes(s.cache.ptr,state_bytes);
                auto kv = bytes(pages.data(),pages.size());
                if (compare_dsa) {
                    // When every visible row fits in TopK, the sorted winner
                    // set is the entire causal prefix. Verify that shortcut
                    // against the original ranked selection and its CPU audit.
                    if (s.short_kv->profile.audited != tokens.size()*kestrel::kLayers ||
                        s.short_kv->selected_calls != s.short_kv->profile.audited)
                        throw std::runtime_error("incomplete DSA reference");
                    s.short_kv->check_pages();
                    s.short_kv->readback.reset();
                    s.short_kv->index_queries.clear();
                    s.short_kv->selected.reset();
                }
                clear();
                s.short_kv->deferred = batch->output.status();
                sm120_native::Interval timer;
                double gpu_ms = 0;
                for (size_t i=0; i<tokens.size(); i+=native_rows) {
                    auto window = std::span<const int>(tokens).subspan(i,
                        std::min<size_t>(native_rows,tokens.size()-i));
                    timer.begin();
                    forward(window);
                    gpu_ms += timer.finish();
                    std::vector<double> actual(window.size()*stride);
                    check(cudaMemcpy(actual.data(),s.residual.ptr,actual.size()*sizeof(double),
                                     cudaMemcpyDeviceToHost));
                    for (size_t j=0; j<actual.size(); ++j)
                        if (!std::isfinite(actual[j]) || expected[i*stride+j] != actual[j])
                            throw std::runtime_error("Native residual mismatch at "+std::to_string(i*stride+j));
                }
                sm120_native::Report report{};
                check(cudaMemcpy(&report,batch->output.status(),sizeof(report),cudaMemcpyDeviceToHost));
                if (report.error) throw std::runtime_error("Native verdict "+std::to_string(report.error));
                if (state != bytes(s.cache.ptr,state_bytes)) throw std::runtime_error("Native state mismatch");
                if (kv != bytes(pages.data(),pages.size())) throw std::runtime_error("Native KV mismatch");
                if (compare_dsa && verified_routes != tokens.size()) throw std::runtime_error("missing routes");
                for (const auto& layer : s.attention_cache)
                    if (layer->position != int(tokens.size())) throw std::runtime_error("Native position mismatch");
                report_tiles();
                std::cerr << "native_layers tokens=" << tokens.size() << " chunk=" << native_rows
                          << " dsa_audits=" << s.short_kv->profile.audited
                          << " route_rows=" << verified_routes
                          << " residual_values=" << expected.size() << " state_bytes=" << state_bytes
                          << " kv_bytes=" << pages.size() << " device_ms=" << gpu_ms
                          << " native_audit_d2h_bytes=" << expected.size()*sizeof(double)+state_bytes+
                              pages.size()+sizeof(report)+verified_routes*(sizeof(Routing<double>)+width*sizeof(double)) << '\n';
                return;
            }
            if (!generate_native) throw std::logic_error("invalid Native mode");
            s.short_kv->deferred = batch->output.status();
            sm120_native::Interval prefill;
            std::vector<int> previous;
            // Fixed-length measurements share loaded weights only. New KV
            // positions overwrite every visible row. No cross-prompt reuse.
            for (int sample=0; sample < (fixed_samples ? 2 : 1); ++sample) {
                if (sample) s.reset();
                if (curve) {
                    s.short_kv->indexed_rows.fill(0);
                    s.short_kv->selected_calls = 0;
                    if (auto& ranks = s.short_kv->curve_ranks)
                        for (auto& rank : *ranks) rank.ranked.clear();
                    auto pages = s.short_kv->pool.pages();
                    check(cudaMemset(pages.data(),0,pages.size()));
                }
                std::vector<int> generated;
                generated.reserve(count);
                auto& output = batch->output;
                const auto bytes = output.bytes, copies = output.copies;
                check(cudaDeviceSynchronize());
                sm120_native::Sample metric;
                metric.start = sm120_native::Sample::Clock::now();
                prefill.begin();
                int chunks = 0, last_row = 0;
                for (size_t i=0; i<tokens.size(); i+=native_rows) {
                    const auto n = std::min<size_t>(native_rows,tokens.size()-i);
                    forward(std::span<const int>(tokens).subspan(i,n));
                    last_row = int(n)-1;
                    ++chunks;
                }
                prefill.mark();
                for (int step=0; step<count; ++step) {
                    if (step) {
                        forward(std::span<const int>(&generated.back(),1),true);
                        last_row = 0;
                    }
                    // Project only the final row, then publish one device
                    // verdict with the greedy token instead of all logits.
                    if (stages) stages->begin();
                    read_mix<double><<<1,128>>>(s.residual.data()+last_row*streams*width,
                        readout->read,readout->norm,s.input.data(),s.eps);
                    if (batch->tuned)
                        sm120_native::linear(readout->output,nullptr,s.input.data(),width,
                                             readout->scores.data(),vocab,1,false,0,batch->tuned);
                    else project<double><<<vocab,128>>>(readout->output,s.input.data(),width,readout->scores.data());
                    if (stages) stages->cut("head");
                    check(cudaGetLastError());
                    const int id = output.greedy(readout->scores.data());
                    if (stages) stages->collect(step != 0);
                    metric.token(sm120_native::Sample::Clock::now());
                    generated.push_back(id);
                    const bool done = step+1 == count || (!fixed_samples && id == bench::image_eos);
                    std::cout << id << (done ? '\n' : ' ') << std::flush;
                    if (!std::cout) throw std::runtime_error("Native output failed");
                    if (done) break;
                }
                const double ms = prefill.elapsed();
                if (!(ms > 0)) throw std::runtime_error("missing Native prefill interval");
                if (sample && generated != previous)
                    throw std::runtime_error("Native reset drift");
                previous = generated;
                if (stages) stages->write(std::cerr,sample);
                report_tiles();
                std::cerr << "native_prefill sample=" << sample << " trunk_ms=" << ms
                          << " trunk_tps=" << tokens.size()*1000.0/ms << '\n';
                metric.write(std::cerr,sample,int(tokens.size()),chunks,native_rows,
                             output.bytes-bytes,output.copies-copies);
                if (curve) {
                    auto& kv = *s.short_kv;
                    for (const auto& layer : s.attention_cache)
                        if (layer->position != capacity) throw std::runtime_error("incomplete curve history");
                    const size_t sparse = size_t(std::max(0,capacity-top_k))*kestrel::kLayers;
                    if (kv.selected_calls != sparse) throw std::runtime_error("curve selection count");
                    size_t audit_bytes = 0;
                    if (sparse) {
                        if (!kv.curve_ranks) throw std::runtime_error("missing curve rank");
                        auto pages = kv.pool.pages();
                        std::vector<std::uint8_t> host(pages.size());
                        check(cudaMemcpy(host.data(),pages.data(),pages.size(),cudaMemcpyDeviceToHost));
                        audit_bytes = pages.size();
                        for (size_t l=0;l<kestrel::kLayers;++l) {
                            if (kv.indexed_rows[l]!=tokens.size()) throw std::runtime_error("curve index count");
                            kv.curve_ranks->at(l).verify(host,l,tokens.size());
                        }
                    }
                    std::cerr << "native_curve sample=" << sample << " positions=" << capacity
                              << " selections=" << sparse << " final_rank_layers=" << (sparse?kestrel::kLayers:0)
                              << " rank_d2h_bytes=" << sparse*(516*sizeof(double)+device::SelectedRank::bytes(top_k))
                              << " audit_d2h_bytes=" << audit_bytes << '\n';
                }
            }
            return;
        }
    }
#ifdef KESTREL_IMAGE_CHAT
    if (!cuts.empty()) {
        std::unique_ptr<Session<T>> peer;
        if (mode == "--image-pair")
            peer = std::make_unique<Session<T>>(capacity, s.wide, slots, kv_slots,
                                                s.eps, trace_out, conv_path);
        image_chunks(cp, prompts, cuts, s, peer.get(), *readout, count, advance);
        return;
    }
#endif
    // Only the stepped caller can acknowledge a failed request before the next
    // prompt. Other modes and the last request keep their fatal error contract.
    auto advance_request = [&](int token, size_t& i, const float* image = nullptr) {
        const auto start = step_trace.is_open() ? step_trace.tellp() : std::streampos(0);
        try {
            // The driver may itself need a descriptor before the first expert
            // read. Detect exhaustion without launching work or opening a shard.
            if (stepped) {
                const int fd = ::dup(STDOUT_FILENO);
                if (fd < 0) {
                    const int code = errno;
                    throw std::system_error(code, std::generic_category(), "descriptor limit: step");
                }
                if (::close(fd) < 0)
                    throw std::runtime_error("cannot release step descriptor");
            }
            advance(s, token, image);
            return true;
        } catch (const std::system_error& error) {
            if (!stepped || error.code() != std::errc::too_many_files_open) throw;
            const auto end = std::find(tokens.begin() + i, tokens.end(), -1);
            if (end == tokens.end()) throw;
            std::cout << "error EMFILE\n" << std::flush;
            std::string action;
            if (!std::getline(std::cin, action) || std::cin.eof() || action != "resume")
                throw std::invalid_argument("expected resume after EMFILE");
            // Do not issue recovery CUDA calls under descriptor pressure.
            s.finish_request(true);
            // An interrupted position has no logits. The first complete
            // position of the next prompt overwrites its partial trace.
            if (step_trace.is_open()) step_trace.seekp(start);
            i = static_cast<size_t>(end - tokens.begin());
            return false;
        }
    };
#ifdef KESTREL_IMAGE_CHAT
    std::optional<bench::ImageRows> images;
    std::unique_ptr<LiveDraft> draft;
    if (live && std::string_view(argv[4]) != "off" && count > 2)
        draft = std::make_unique<LiveDraft>(weights, table, readout->output, capacity);
    size_t request = 0, begin = 0;
#endif
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == -1) {
            if (!stepped) { // --step resets before acknowledging each request.
                if (check_index) s.short_kv->check_pages();
                s.reset();
            }
#ifdef KESTREL_IMAGE_CHAT
            images.reset();
            if (draft) draft->rewind(0);
            ++request;
            begin = i + 1;
#endif
            continue;
        }
        const float* image = nullptr;
#ifdef KESTREL_IMAGE_CHAT
        if (i == begin && !prompts.empty() && !prompts.at(request).images.empty()) {
            vision::Weights::Lookup lookup;
            if (resident_device)
                lookup = [&](const std::string& name) { return resident_device->at(name); };
            images.emplace(cp, prompts[request], budget.reserve, std::move(lookup));
        }
        if (images) image = images->at(i - begin);
#endif
        if (!advance_request(tokens[i], i, image)) continue;
        if (!readout) continue;
        int prefix = 0;
#ifdef KESTREL_IMAGE_CHAT
        if (rewind && i - begin + 1 == size_t(branch_prefixes.at(request)))
            prefix = branch_prefixes[request];
#endif
        if (!greedy) {
            readout->next(s);
        } else if (prefix || i + 1 == tokens.size() || tokens[i+1] == -1) {
#ifdef KESTREL_IMAGE_CHAT
            if (policy) {
                int consumed = int(prompts.at(request).tokens.size());
                auto predict = [&](int id) {
                    const int next = readout->next(s);
                    if (draft) draft->record(id, s.input.data());
                    return next;
                };
                bench::ReplayTarget target{predict(tokens[i]), vocab,
                    [&](int id) { advance(s, id, nullptr); return predict(id); },
                    [&] { save_branch(consumed); },
                    [&] {
                        restore_branch(consumed);
                        if (draft) draft->rewind(consumed);
                    }};
                target.request = request;
                if (live && !anchor && std::getenv("KESTREL_ROUND_TIMING")) {
                    // Finish recording the prompt seed before timing the first row.
                    target.synchronize = [] { check(cudaDeviceSynchronize()); };
                    target.synchronize();
                }
                if (draft && max_rows > 1) {
                    target.batch = [&](std::span<const int> ids, const bench::ReplayTarget::Emit& emit) {
                        // Compute layer-major, but keep the diagnostic format token-major.
                        std::vector<std::ostringstream> traces(s.trace_out ? ids.size() : 0);
                        for (auto& stream : traces)
                            stream.exceptions(std::ios::badbit | std::ios::failbit);
                        advance_rows(s, ids, nullptr, traces);
                        readout->project_rows(s, int(ids.size()));
                        for (size_t j = 0; j < ids.size(); ++j) {
                            if (s.trace_out) *s.trace_out << traces[j].view();
                            const int next = readout->prediction(s, int(j));
                            draft->record(ids[j], s.input.data() + j * width);
                            emit(next);
                        }
                    };
                }
                bench::DraftRequests requests;
                kestrel::DraftSource source;
                if (draft) source = [&](size_t n) {
                    if (draft->tokens.size() != size_t(consumed))
                        throw std::logic_error("inconsistent target history");
                    return draft->propose(n, retry_anchor ? &requests : nullptr);
                };
                kestrel::CpuController controller;
                std::function<void()> finish_group;
                if (live && !anchor && std::getenv("KESTREL_COMMIT_STREAM")) {
                    // record() may still have a store_seed kernel in flight.
                    finish_group = [] { check(cudaDeviceSynchronize()); };
                }
                const auto current = retry_anchor && request ? retry_anchor : anchor;
                const std::string label = retry_anchor ? "at=" + std::to_string(*current) : argv[4];
                bench::replay_policy(target, controller, proposals, label, parse(argv[5]), count,
                                     bench::image_eos, consumed, current, source, finish_group,
                                     retry_anchor && !request);
                if (retry_anchor) requests.print(request);
                continue;
            }
#endif
            const int limit = prefix ? branch_limit : count;
            if (prefix) save_branch(prefix);
            bool cancelled = false;
            for (int n = 0; n < limit; ++n) {
                int id = readout->next(s);
                const bool last_id = n + 1 == limit || (stop_at_eos && id == bench::image_eos);
                std::cout << id << (stepped || last_id ? '\n' : ' ') << std::flush;
                if (resident && !resident_first_reported) {
                    const auto first = std::chrono::steady_clock::now();
                    auto elapsed_ms = DsaProfile::Millis(first - resident_start).count();
                    if (!dsa_mode.empty()) {
                        auto& p = s.short_kv->profile;
                        p.first = first;
                        // Match the reported sum even at a six-digit rounding boundary.
                        elapsed_ms = DsaProfile::Millis(p.ready - resident_start).count()
                                   + DsaProfile::Millis(first - p.ready).count();
                    }
                    std::cerr << "resident_first token=" << id
                              << " elapsed_ms=" << elapsed_ms << '\n';
                    resident_first_reported = true;
                } else if (!dsa_mode.empty()) {
                    s.short_kv->profile.second = std::chrono::steady_clock::now();
                }
                if (last_id) break;
                if (stepped) {
                    std::string action;
                    if (!std::getline(std::cin, action) || std::cin.eof() ||
                        (action != "next" && action != "cancel"))
                        throw std::invalid_argument("expected next or cancel followed by newline");
                    if (action == "cancel") {
                        cancelled = true;
                        break;
                    }
#ifdef KESTREL_TEST_VISION
                    test_vision_between_tokens(cp, n);
#endif
                }
#ifdef KESTREL_IMAGE_CHAT
                if (n > 0 && n <= static_cast<int>(proposals.size())) {
                    const int proposal = proposals[n-1];
                    const int keep = static_cast<int>(prompts.at(request).tokens.size()) + n;
                    save_branch(keep);
                    advance(s, proposal, nullptr);
                    if (proposal == id) continue;  // Already consumed once.
                    readout->next(s);  // Retain the rejected row only in the diagnostic trace.
                    restore_branch(keep);
                }
#endif
                if (!advance_request(id, i)) break;
            }
            if (prefix) {
                restore_branch(prefix);
                // The next advance embeds the supplied reply, replacing the
                // residual. The prefix's last readout was already traced.
            }
            if (stepped && tokens[i] != -1) {
                s.finish_request(cancelled);
#ifdef KESTREL_IMAGE_CHAT
                images.reset();
#endif
                std::cout << (cancelled ? "cancelled\n" : "done\n") << std::flush;
            }
        } else if (s.trace_out) {
            readout->next(s); // Match --logits on every prefill position too.
#ifdef KESTREL_IMAGE_CHAT
            if (draft) draft->record(tokens[i], s.input.data());
        } else if (draft) {
            readout->mix(s);
            draft->record(tokens[i], s.input.data());
#endif
        }
    }
    std::cout.flush();
    if (index_keys) {
        if (check_index) {
            s.short_kv->check_pages();
            const auto& audit = s.short_kv->readback;
            const auto n = audit ? audit->verified_rows : size_t(capacity);
            for (auto count : s.short_kv->indexed_rows)
                if (count != n) throw std::runtime_error("resident index readback count mismatch");
            if (selected_index && s.short_kv->selected_calls != n * kestrel::kLayers)
                throw std::runtime_error("resident selected attention count mismatch");
            if (projection_path)
                s.short_kv->projections->publish(projection_path, n * kestrel::kLayers);
            if (selected_index)
                std::cerr << "resident_selected rows " << n
                          << " calls " << s.short_kv->selected_calls << '\n';
            if (rank_index && audit && dsa_mode != "quick")
                std::cerr << "resident_index_ranked rows " << n
                          << " scores " << audit->verified_scores << '\n';
            if (audit) std::cerr << "resident_index_verified rows " << n << '\n';
        }
        std::cerr << "resident_index_keys rows";
        for (auto count : s.short_kv->indexed_rows) std::cerr << ' ' << count;
        std::cerr << '\n';
        if (!dsa_mode.empty()) {
            const auto& kv = *s.short_kv;
            const auto& p = kv.profile;
            const auto scores = kv.readback ? kv.readback->verified_scores : 0;
            size_t expected = 0, expected_scores = 0;
            for (int token = 0; token < capacity; ++token) {
                if (!p.audit(token, capacity)) continue;
                expected += kestrel::kLayers;
                expected_scores += (token + 1) * kestrel::kLayers;
            }
            if (p.audited != expected || scores != expected_scores ||
                kv.selected_calls != size_t(capacity) * kestrel::kLayers ||
                p.first <= p.ready || p.second <= p.first)
                throw std::runtime_error("incomplete resident profile");
            std::cerr << std::setprecision(17) << "resident_profile mode=" << dsa_mode
                      << " rows=" << capacity << " calls=" << kv.selected_calls
                      << " audited=" << p.audited << " scores=" << scores
                      << " load_ms=" << DsaProfile::Millis(p.ready - resident_start).count()
                      << " prefill_ms=" << DsaProfile::Millis(p.first - p.ready).count()
                      << " decode_ms=" << DsaProfile::Millis(p.second - p.first).count()
                      << " reference_ms=" << p.reference.count()
                      << " verify_ms=" << p.verify.count() << '\n';
        }
    }
    if (s.indexer_trace) s.indexer_trace->publish(indexer_path, tokens.size());
    if (s.indexer_keys) s.indexer_keys->trace.publish(key_path, tokens.size());
    if (s.indexer_queries) s.indexer_queries->trace.publish(query_path, tokens.size());
    if (s.scale_row) s.indexer_scales.publish(scale_path, tokens.size());
}

int main(int argc, char** argv) try {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    if (const char* scales = std::getenv("KESTREL_INDEXER12_SCALES")) {
        for (const auto* name : {"KESTREL_INDEXER12_TRACE", "KESTREL_INDEXER12_KEYS",
                                 "KESTREL_INDEXER12_QUERIES"}) {
            const auto* path = std::getenv(name);
            if (!path || std::string_view(scales) == path)
                throw std::invalid_argument("indexer scales require separate reader, key and query traces");
        }
        if (!*scales || ::access(scales, F_OK) == 0)
            throw std::invalid_argument("indexer scales require a new path");
    }
    if (const char* queries = std::getenv("KESTREL_INDEXER12_QUERIES")) {
        const char* reader = std::getenv("KESTREL_INDEXER12_TRACE");
        const char* keys = std::getenv("KESTREL_INDEXER12_KEYS");
        if (!reader || !*queries || std::string_view(queries) == reader ||
            (keys && std::string_view(queries) == keys) || ::access(queries, F_OK) == 0)
            throw std::invalid_argument("indexer queries require a reader trace and a distinct new path");
    }
    if (const char* keys = std::getenv("KESTREL_INDEXER12_KEYS")) {
        const char* reader = std::getenv("KESTREL_INDEXER12_TRACE");
        if (!reader || !*keys || std::string_view(keys) == reader || ::access(keys, F_OK) == 0)
            throw std::invalid_argument("indexer keys require a reader trace and a distinct new path");
    }
    if (const char* path = std::getenv("KESTREL_INDEXER12_TRACE")) {
        if (!*path || mode != "--logits" || argc < 4)
            throw std::invalid_argument("KESTREL_INDEXER12_TRACE requires --logits and a new path");
        if (::access(path, F_OK) == 0)
            throw std::invalid_argument("indexer trace already exists");
        for (int i = 3; i < argc; ++i)
            if (std::string_view(argv[i]) == "reset")
                throw std::invalid_argument("indexer trace requires one sequence");
    }
    bool fp8_kv = false;
    if (const char* flag = std::getenv("KESTREL_FP8_KV")) {
        const std::string_view value(flag);
        if (value != "0" && value != "1")
            throw std::invalid_argument("KESTREL_FP8_KV must be 0 or 1");
        fp8_kv = value == "1";
        if (fp8_kv && mode != "--resident-greedy" && mode != "--resident-step")
            throw std::invalid_argument("KESTREL_FP8_KV requires --resident-greedy or --resident-step");
    }
    bool index_keys = false;
    if (const auto* flag = std::getenv("KESTREL_FP8_INDEX_KEYS")) {
        const std::string_view value(flag);
        if (value != "0" && value != "1")
            throw std::invalid_argument("KESTREL_FP8_INDEX_KEYS must be 0 or 1");
        index_keys = value == "1";
        if (index_keys && !fp8_kv)
            throw std::invalid_argument("KESTREL_FP8_INDEX_KEYS requires KESTREL_FP8_KV=1");
    }
    bool check_index = false;
    if (const auto* flag = std::getenv("KESTREL_FP8_INDEX_CHECK")) {
        const std::string_view value(flag);
        if (value != "0" && value != "1")
            throw std::invalid_argument("KESTREL_FP8_INDEX_CHECK must be 0 or 1");
        check_index = value == "1";
        if (check_index && !index_keys)
            throw std::invalid_argument("KESTREL_FP8_INDEX_CHECK requires KESTREL_FP8_INDEX_KEYS=1");
    }
    bool rank_index = false;
    if (const auto* flag = std::getenv("KESTREL_FP8_INDEX_RANK")) {
        const std::string_view value(flag);
        if (value != "0" && value != "1")
            throw std::invalid_argument("KESTREL_FP8_INDEX_RANK must be 0 or 1");
        rank_index = value == "1";
        if (rank_index && !check_index)
            throw std::invalid_argument("KESTREL_FP8_INDEX_RANK requires KESTREL_FP8_INDEX_CHECK=1");
    }
    bool selected_index = false;
    if (const auto* flag = std::getenv("KESTREL_FP8_SELECTED")) {
        const std::string_view value(flag);
        if (value != "0" && value != "1")
            throw std::invalid_argument("KESTREL_FP8_SELECTED must be 0 or 1");
        selected_index = value == "1";
        if (selected_index && !rank_index)
            throw std::invalid_argument("KESTREL_FP8_SELECTED requires KESTREL_FP8_INDEX_RANK=1");
    }
    std::string_view dsa_mode;
    if (const auto* flag = std::getenv("KESTREL_DSA_MODE")) {
        dsa_mode = flag;
        if (dsa_mode != "full" && dsa_mode != "quick" && dsa_mode != "native")
            throw std::invalid_argument("KESTREL_DSA_MODE must be full, quick or native");
        if (!selected_index || mode != "--resident-greedy" || argc != 5 ||
            std::string_view(argv[2]) != "2" || std::string_view(argv[4]) != "--stdin-ids")
            throw std::invalid_argument("KESTREL_DSA_MODE requires selected --resident-greedy 2 CHECKPOINT --stdin-ids");
        for (const auto* trace : {"KESTREL_FP8_PROJECTION_TRACE", "KESTREL_STEP_TRACE",
                                  "KESTREL_DRAFT_TRACE", "KESTREL_MIXER_TRACE",
                                  "KESTREL_CONV_TRACE", "KESTREL_CPU_TRACE"})
            if (std::getenv(trace))
                throw std::invalid_argument("KESTREL_DSA_MODE does not support traces");
    }
    if (const auto* path = std::getenv("KESTREL_FP8_PROJECTION_TRACE")) {
        const auto* step = std::getenv("KESTREL_STEP_TRACE");
        if (!rank_index || !*path || (step && std::string_view(step) == path) ||
            ::access(path, F_OK) == 0)
            throw std::invalid_argument("projection trace requires ranking and a separate new path");
    }
    if (mode == "--mtp-attention" || mode == "--mtp-moe" || mode == "--mtp-logits" ||
        mode == "--mtp-recursive" || mode == "--mtp-pair") {
        if (argc != 3) throw std::invalid_argument("usage: kestrel-prefix --mtp-attention|--mtp-moe|--mtp-logits|--mtp-recursive|--mtp-pair CHECKPOINT");
        draft_attention(argv[2], mode);
        std::cout.flush();
        if (!std::cout) throw std::runtime_error("draft trace write failed");
        return 0;
    }
#ifdef KESTREL_IMAGE_CHAT
    if (mode == "--image-chunks" || mode == "--image-pair") {
        if (argc < 6)
            throw std::invalid_argument("usage: kestrel-prefix --image-chunks|--image-pair N CHECKPOINT CUTS png:PATH [text:TEXT|png:PATH|reset ...]");
        auto prompts = bench::image_requests(argv[3], std::span(argv, argc).subspan(5), top_k);
        if (mode == "--image-pair" && prompts.size() % 2)
            throw std::invalid_argument("image pair requires an even number of prompts");
        if (mode == "--image-pair" && (std::getenv("KESTREL_MIXER_TRACE") || std::getenv("KESTREL_CONV_TRACE")))
            throw std::invalid_argument("single-session mixer diagnostics cannot trace an image pair");
        auto cuts = image_cuts(argv[4], prompts);
        run<double>(argc, argv, prompts, cuts);
        return 0;
    }
    if (mode == "--image-policy") {
        if (argc < 8 || (std::string_view(argv[4]) != "off" && std::string_view(argv[4]) != "fixed" &&
                         std::string_view(argv[4]) != "cpu" && !std::string_view(argv[4]).starts_with("at=")) ||
            !parse(argv[5]))
            throw std::invalid_argument("usage: kestrel-prefix --image-policy N CHECKPOINT off|fixed|cpu|at=OFFSET DEPTH IDS|live png:PATH ...");
        run<double>(argc, argv, bench::image_requests(argv[3], std::span(argv, argc).subspan(7),
                                                      top_k, true));
        return 0;
    }
    if (mode == "--image-trial") {
        if (argc < 6)
            throw std::invalid_argument("usage: kestrel-prefix --image-trial N CHECKPOINT ID[,ID...] png:PATH [text:TEXT|png:PATH|reset ...]");
        run<double>(argc, argv, bench::image_requests(argv[3], std::span(argv, argc).subspan(5),
                                                      top_k, true));
        return 0;
    }
    if (mode == "--image-rewind") {
        if (argc < 6)
            throw std::invalid_argument("usage: kestrel-prefix --image-rewind N CHECKPOINT BRANCH_LIMIT png:PATH reply:TEXT text:TEXT ...");
        run<double>(argc, argv, bench::image_requests(argv[3], std::span(argv, argc).subspan(5),
                                                      top_k, true));
        return 0;
    }
    if (mode == "--image-chat" || mode == "--image-history" || mode == "--image-answer") {
        if (argc < 5)
            throw std::invalid_argument("usage: kestrel-prefix --image-chat|--image-history|--image-answer N CHECKPOINT png:PATH [text:TEXT|png:PATH|reset ...] (reply:TEXT in history or answer)");
        run<double>(argc, argv, bench::image_requests(argv[3], std::span(argv, argc).subspan(4),
                                                      top_k, mode != "--image-chat"));
        return 0;
    }
#else
    if (mode == "--image-rewind" || mode == "--image-answer" || mode == "--image-trial" ||
        mode == "--image-policy")
        throw std::invalid_argument("image generation requires KESTREL_TEKKEN and KESTREL_PNG");
#endif
#ifdef KESTREL_TEKKEN
    if (mode == "--chat" || mode == "--encode" || mode == "--encode-chat") {
        const int root = mode == "--chat" ? 3 : 2;
        if (argc <= root + 1)
            throw std::invalid_argument("usage: kestrel-prefix [--chat N|--encode|--encode-chat] CHECKPOINT TEXT [TEXT ...]");
        auto prompts = bench::encode_prompts(argv[root], std::span(argv, argc).subspan(root + 1),
                                             mode != "--encode");
        if (mode == "--chat") {
            std::vector<bench::ImagePrompt> requests;
            for (auto& row : prompts) requests.push_back({std::move(row), {}});
            run<double>(argc, argv, requests);
            return 0;
        }
        for (const auto& row : prompts) {
            for (size_t i = 0; i < row.size(); ++i) std::cout << (i ? " " : "") << row[i];
            std::cout << '\n';
        }
        return 0;
    }
#endif
    if (mode == "--native-dsa")
        run<double>(argc, argv, {}, {}, true, true, true, true, true, "full");
    else if (mode == "--native-check" || mode == "--native-layout" || mode == "--native-layers" ||
             mode == "--native" || mode == "--native-bench" || mode == "--native-curve")
        run<double>(argc, argv, {}, {}, true);
    else if (mode == "--through-stage" || mode == "--logits" || mode == "--greedy" || mode == "--step") run<double>(argc, argv);
    else if (mode == "--resident-greedy" || mode == "--resident-step") {
        std::vector<bench::ImagePrompt> prompts;
#ifdef KESTREL_IMAGE_CHAT
        prompts = bench::resident_image_prompts(std::cin, argc, argv);
#endif
        run<double>(argc, argv, prompts, {}, fp8_kv, index_keys, check_index, rank_index, selected_index, dsa_mode);
    } else run<float>(argc, argv);
} catch (const bench::IndexRankMismatch& e) {
    std::cerr << e.diagnostic() << '\n';
    return 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
