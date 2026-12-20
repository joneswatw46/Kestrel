#include "checkpoint.hpp"
#include "device.hpp"
#include "text.cuh"
#include "moe.cuh"
#include "plan.hpp"
#include "startup.hpp"
#include "round.cuh"

#include <charconv>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string_view>

namespace {
using namespace text;
using device::check;
using device::Buffer;

struct Floats : Buffer {
    explicit Floats(size_t n) : Buffer(n * sizeof(float)) {}
    float* data() { return reinterpret_cast<float*>(ptr); }
};

template<class T = float>
__global__ void scaled_project(Weight w, const float* scale, const float* x, int cols, float* y);

struct Weights {
    const kestrel::Checkpoint& source;
    std::vector<std::unique_ptr<Buffer>> storage;
    startup::Upload* upload;

    std::unique_ptr<Floats> scales(const std::string& name, size_t count) {
        const auto& tensor = source.at(name);
        auto raw = source.read(tensor.scale);
        if (raw.size() != count * sizeof(float))
            throw std::runtime_error("invalid attention FP8 scale count");
        for (size_t i = 0; i < raw.size(); i += sizeof(float)) {
            float s;
            std::memcpy(&s, raw.data() + i, sizeof(s));
            int e;
            if (!std::isfinite(s) || std::frexp(s, &e) != .5f)
                throw std::runtime_error("invalid attention FP8 scale value");
        }
        auto result = std::make_unique<Floats>(count);
        check(cudaMemcpy(result->ptr, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        return result;
    }

    Weight load(const std::string& name, std::vector<uint64_t> shape) {
        const auto& t = source.at(name);
        if (t.dtype != "BF16" || t.shape != shape)
            throw std::runtime_error("unexpected BF16 layout: " + name);
        auto& w = storage.emplace_back(std::make_unique<Buffer>(t.size));
        if (upload) upload->copy(t, w->ptr);
        else {
            auto host = source.read(name);
            check(cudaMemcpy(w->ptr, host.data(), host.size(), cudaMemcpyHostToDevice));
        }
        return reinterpret_cast<Weight>(w->ptr);
    }
};

struct Router {
    Weight reader, norm, gate;
    Floats bias{experts}, logits{experts};
    Buffer result{sizeof(Routing)};

    explicit Router(Weights& w, int layer = 5) {
        const auto p = "layers." + std::to_string(layer) + ".";
        reader = w.load(p + "shortcut_moe_reader.read_logit", {streams});
        norm = w.load(p + "shortcut_moe_pre_norm.weight", {width});
        gate = w.load(p + "gate.weight", {experts, width});
        const std::string name = p + "router_biases";
        const auto& t = w.source.at(name);
        if (t.dtype != "F32" || t.shape != std::vector<uint64_t>{experts})
            throw std::runtime_error("unexpected router bias layout");
        auto host = w.source.read(name);
        float values[experts];
        std::memcpy(values, host.data(), sizeof(values));
        for (float v : values)
            if (!std::isfinite(v)) throw std::runtime_error("invalid router bias");
        check(cudaMemcpy(bias.ptr, host.data(), host.size(), cudaMemcpyHostToDevice));
    }

    template<class Acc = float>
    void trace(const float* residual, float* x, bool report = true) {
        read_mix<Acc><<<1, 128>>>(residual, reader, norm, x);
        project<Acc><<<experts, 128>>>(gate, x, width, logits.data());
        check(cudaGetLastError());
        float row[experts];
        check(cudaMemcpy(row, logits.ptr, sizeof(row), cudaMemcpyDeviceToHost));
        for (float v : row)
            if (!std::isfinite(v)) throw std::runtime_error("invalid router logit");
        route<<<1, experts>>>(logits.data(), bias.data(), reinterpret_cast<Routing*>(result.ptr));
        check(cudaGetLastError());
        Routing pick{};
        check(cudaMemcpy(&pick, result.ptr, sizeof(pick), cudaMemcpyDeviceToHost));
        for (float v : pick.weights)
            if (!std::isfinite(v)) throw std::runtime_error("invalid routing weight");
        if (report) {
            std::cout.write(reinterpret_cast<const char*>(row), sizeof(row));
            std::cout.write(reinterpret_cast<const char*>(pick.ids), sizeof(pick.ids));
            std::cout.write(reinterpret_cast<const char*>(pick.weights), sizeof(pick.weights));
        }
    }
};

struct Experts {
    bool reporting = true;
    const kestrel::Checkpoint& source;
    const std::string prefix;
    Weight down, norm, up;
    Floats input{latent}, hidden_rows{expert_hidden}, outputs{selected * latent};
    Floats merged{latent}, normalized{latent}, result{width};

    explicit Experts(Weights& w, int layer = 5)
        : source(w.source), prefix("layers." + std::to_string(layer) + ".") {
        down = w.load(prefix + "routed_expert_down_proj.weight", {latent, width});
        norm = w.load(prefix + "routed_expert_norm.weight", {latent});
        up = w.load(prefix + "routed_expert_up_proj.weight", {width, latent});
    }

    void trace(const float* data, int count) {
        std::vector<float> row(count);
        check(cudaMemcpy(row.data(), data, count * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : row)
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite expert trace");
        if (reporting) std::cout.write(reinterpret_cast<const char*>(row.data()), count * sizeof(float));
    }

    template<class Acc>
    void matrix(const std::string& name, int rows, int cols, const float* x, float* y) {
        auto load = [&](const std::string& n, int c) {
            const auto& t = source.at(n);
            if (t.dtype != "U8" || t.shape != std::vector<uint64_t>{uint64_t(rows), uint64_t(c)})
                throw std::runtime_error("unexpected MXFP4 layout: " + n);
            auto host = source.read(n);
            auto b = std::make_unique<Buffer>(host.size());
            check(cudaMemcpy(b->ptr, host.data(), host.size(), cudaMemcpyHostToDevice));
            return b;
        };
        auto packed = load(name, cols / 2);
        auto scale = load(name + "_scale", cols / 32);
        expert_project<Acc><<<rows, 128>>>(reinterpret_cast<const uint8_t*>(packed->ptr),
                                     reinterpret_cast<const uint8_t*>(scale->ptr), x, cols, y);
        check(cudaGetLastError());
        // The matrix is local to this call; finish its consumer before release.
        check(cudaDeviceSynchronize());
    }

    template<class Acc = float>
    void trace(Router& router, const float* x) {
        project<Acc><<<latent, 128>>>(down, x, width, input.data());
        trace(input.data(), latent);
        Routing pick{};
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
        expert_combine<Acc><<<1, 128>>>(outputs.data(), reinterpret_cast<Routing*>(router.result.ptr),
                                        norm, merged.data(), normalized.data());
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
    int attention_slot;
    Weight read, norm, write, retain;
    Weight wq{}, wk{}, wv{}, gate{}, decay{}, beta{}, qconv{}, kconv{}, vconv{};
    Weight log_a{}, bias{}, out_norm{}, wo{}, up{}, down{};
    std::unique_ptr<Floats> qscale, kscale, vscale, oscale;

    Layer(Weights& weights, int layer, bool fp8 = false, bool dense_fp8 = false) {
        const auto p = "layers." + std::to_string(layer) + ".";
        bool dense = layer == 1 || layer == 3;
        kind = dense ? Kind::dense : (layer == 5 || layer == 12) ? Kind::attention : Kind::delta;
        attention_slot = layer == 12 ? 1 : 0;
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

struct Session {
    struct KV {
        Floats keys, values;
        int position = 0;
        int capacity;
        explicit KV(int size) : keys(size * head_dim), values(size * head_dim), capacity(size) {}
    };
    std::unique_ptr<Adapter> adapter;
    static constexpr int state_size = out * key + channels * 3;
    Floats cache, residual{streams * width}, input{width}, update{width};
    Floats scratch{channels}, gates{out}, ab{heads * (1 + steps)}, mixed{out};
    std::vector<std::unique_ptr<KV>> attention_cache;

    bool wide;
    std::ofstream mixer_trace;
    std::ofstream conv_trace;
    std::unique_ptr<Floats> conv_probe;
    int delta_slots;
    explicit Session(int capacity, bool wide, int slots = 3, int attentions = 1)
        : cache(slots * state_size), wide(wide), delta_slots(slots) {
        for (int i = 0; i < attentions; ++i) attention_cache.push_back(std::make_unique<KV>(capacity));
        if (const char* path = std::getenv("KESTREL_MIXER_TRACE")) {
            mixer_trace.open(path, std::ios::binary | std::ios::out);
            if (!mixer_trace) throw std::runtime_error("cannot open mixer trace");
        }
        if (const char* path = std::getenv("KESTREL_CONV_TRACE")) {
            conv_trace.open(path, std::ios::binary | std::ios::out);
            if (!conv_trace) throw std::runtime_error("cannot open convolve trace");
            conv_probe = std::make_unique<Floats>(4 * channels);
        }
    }

    // Opt-in first-mixer diagnostics. Synchronous copies preserve the normal
    // stdout protocol and observe storage boundaries without changing kernels.
    void observe(const float* data, size_t count, int slot) {
        if (slot != 0 || !mixer_trace.is_open()) return;
        std::vector<float> host(count);
        check(cudaMemcpy(host.data(), data, count * sizeof(float), cudaMemcpyDeviceToHost));
        mixer_trace.write(reinterpret_cast<const char*>(host.data()), count * sizeof(float));
        if (!mixer_trace) throw std::runtime_error("cannot write mixer trace");
    }

    // Avoid magnifying upstream reduction error at an E4M3 midpoint in the shared oracle.
    void linear(int rows, Weight w, const float* x, int cols, float* y) {
        if (wide) project<double><<<rows, 128>>>(w, x, cols, y);
        else project<float><<<rows, 128>>>(w, x, cols, y);
    }

    void reset() {
        // Previous KV entries become unreachable. Each position is overwritten
        // before the inclusive attention read. DeltaProduct has no such cursor.
        for (auto& kv : attention_cache) kv->position = 0;
        check(cudaMemset(cache.ptr, 0, delta_slots * state_size * sizeof(float)));
    }

    void mixer(const Layer& w, int slot) {
        if (slot < 0 || slot >= delta_slots) throw std::runtime_error("invalid DeltaProduct slot");
        float* state = cache.data() + slot * state_size;
        float* history = state + out * key;
        float* qkv = scratch.data();
        observe(input.data(), width, slot);
        linear(qdim, w.wq, input.data(), width, qkv);
        if (slot == 0 && adapter) adapter->apply(input.data(), qkv);
        linear(kdim, w.wk, input.data(), width, qkv + qdim);
        linear(vdim, w.wv, input.data(), width, qkv + qdim + kdim);
        linear(out, w.gate, input.data(), width, gates.data());
        linear(heads, w.decay, input.data(), width, ab.data());
        linear(heads * steps, w.beta, input.data(), width, ab.data() + heads);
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
        convolve<<<qdim / 128, 128>>>(qkv, w.qconv, history, qdim, true);
        convolve<<<kdim / 128, 128>>>(qkv + qdim, w.kconv, history + 3 * qdim, kdim, true);
        convolve<<<vdim / 128, 128>>>(qkv + qdim + kdim, w.vconv,
                                      history + 3 * (qdim + kdim), vdim, false);
        observe(qkv, channels, slot);
        observe(state, out * key, slot);
        delta<<<out, 128>>>(qkv, ab.data(), w.log_a, w.bias, state, mixed.data());
        observe(state, out * key, slot);
        observe(mixed.data(), out, slot);
        gate_norm<<<heads, 128>>>(mixed.data(), gates.data(), w.out_norm);
        observe(mixed.data(), out, slot);
        linear(width, w.wo, mixed.data(), out, update.data());
        observe(update.data(), width, slot);
    }

    void attention(const Layer& w) {
        if (w.attention_slot < 0 || size_t(w.attention_slot) >= attention_cache.size())
            throw std::runtime_error("invalid attention slot");
        auto& kv = *attention_cache[w.attention_slot];
        auto& keys = kv.keys;
        auto& values = kv.values;
        auto& position = kv.position;
        if (position >= kv.capacity) throw std::runtime_error("attention capacity exceeded");
        float* q = scratch.data();
        float* context = q + query_width;
        if (w.qscale) {
            dynamic_round<<<1, 128>>>(input.data(), nullptr, input.data(), width / 32);
            scaled_project<double><<<query_width, 128>>>(w.wq, w.qscale->data(), input.data(), width, q);
            scaled_project<double><<<head_dim, 128>>>(w.wk, w.kscale->data(), input.data(), width, keys.data() + position * head_dim);
            scaled_project<double><<<head_dim, 128>>>(w.wv, w.vscale->data(), input.data(), width, values.data() + position * head_dim);
        } else {
            linear(query_width, w.wq, input.data(), width, q);
            linear(head_dim, w.wk, input.data(), width, keys.data() + position * head_dim);
            linear(head_dim, w.wv, input.data(), width, values.data() + position * head_dim);
        }
        ++position;
        if (w.qscale) {
            attend<double><<<query_heads, 128>>>(q, keys.data(), values.data(), position, context);
            dynamic_round<<<1, 128>>>(context, nullptr, context, query_width / 32);
            scaled_project<double><<<width, 128>>>(w.wo, w.oscale->data(), context, query_width, update.data());
        } else {
            attend<><<<query_heads, 128>>>(q, keys.data(), values.data(), position, context);
            linear(width, w.wo, context, query_width, update.data());
        }
    }

    void step(const Layer& w, int index) {
        if (wide) read_mix<double><<<1, 128>>>(residual.data(), w.read, w.norm, input.data());
        else read_mix<<<1, 128>>>(residual.data(), w.read, w.norm, input.data());
        if (w.kind == Layer::Kind::attention) {
            attention(w);
        } else if (w.kind == Layer::Kind::dense) {
            if (w.qscale) {
                dynamic_round<<<(width / 32 + 127) / 128, 128>>>(input.data(), nullptr, input.data(), width / 32);
                scaled_project<double><<<hidden, 128>>>(w.up, w.qscale->data(), input.data(), width, scratch.data());
            } else linear(hidden, w.up, input.data(), width, scratch.data());
            activation<<<hidden / 128, 128>>>(scratch.data());
            if (w.oscale) {
                dynamic_round<<<(hidden / 32 + 127) / 128, 128>>>(scratch.data(), nullptr, scratch.data(), hidden / 32);
                scaled_project<double><<<width, 128>>>(w.down, w.oscale->data(), scratch.data(), hidden, update.data());
            } else linear(width, w.down, scratch.data(), hidden, update.data());
        } else {
            mixer(w, index / 2);
        }
        if (wide) write_mix<double><<<streams * width / 128, 128>>>(residual.data(), w.retain, w.write, update.data());
        else write_mix<<<streams * width / 128, 128>>>(residual.data(), w.retain, w.write, update.data());
        check(cudaGetLastError());
    }

    void trace() {
        float row[streams * width];
        check(cudaMemcpy(row, residual.ptr, sizeof(row), cudaMemcpyDeviceToHost));
        for (float x : row)
            if (!std::isfinite(x)) throw std::runtime_error("nonfinite residual");
        std::cout.write(reinterpret_cast<const char*>(row), sizeof(row));
    }
};

// Reference GEMV. Round each BF16 weight using its source scale, accumulate in FP32.
template<class T>
__global__ void scaled_project(Weight w, const float* scale, const float* x, int cols, float* y) {
    int row = blockIdx.x;
    T dot = 0;
    for (int i = threadIdx.x; i < cols; i += 128) {
        int at = row * cols + i;
        float s = scale[at / 32];
        dot += T(e4m3(bf(w, at) / s) * s) * T(x[i]);
    }
    T result = sum(dot);
    if (threadIdx.x == 0) y[row] = result;
}

struct Shared {
    Weight read, norm, up, down, write, retain;
    std::unique_ptr<Floats> up_scale, down_scale;
    static std::unique_ptr<Floats> scales(Weights& w, const std::string& name) {
        const auto& t = w.source.at(name);
        auto raw = w.source.read(t.scale);
        if (raw.size() != width * expert_hidden / 32 * sizeof(float))
            throw std::runtime_error("invalid FP8 scale count");
        for (size_t i = 0; i < raw.size(); i += sizeof(float)) {
            float s;
            std::memcpy(&s, raw.data() + i, sizeof(s));
            int e;
            if (!std::isfinite(s) || std::frexp(s, &e) != .5f)
                throw std::runtime_error("invalid FP8 scale value");
        }
        auto result = std::make_unique<Floats>(raw.size() / sizeof(float));
        check(cudaMemcpy(result->ptr, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        return result;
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
    template<class Acc>
    static void apply(Weight w, Floats* scale, float* input, int cols, int rows, float* output) {
        if (!scale) {
            project<<<rows, 128>>>(w, input, cols, output);
            return;
        }
        // Each thread owns its entire group, so the scratch input can be reused in place.
        dynamic_round<<<(cols / 32 + 127) / 128, 128>>>(input, nullptr, input, cols / 32);
        scaled_project<Acc><<<rows, 128>>>(w, scale->data(), input, cols, output);
    }
    template<class Acc>
    void step(Session& s, Experts& routed) {
        if (up_scale) read_mix<double><<<1, 128>>>(s.residual.data(), read, norm, s.input.data());
        else read_mix<<<1, 128>>>(s.residual.data(), read, norm, s.input.data());
        apply<Acc>(up, up_scale.get(), s.input.data(), width, expert_hidden, s.scratch.data());
        expert_activation<<<expert_hidden / 128, 128>>>(s.scratch.data());
        apply<Acc>(down, down_scale.get(), s.scratch.data(), expert_hidden, width, s.update.data());
        if (down_scale) {
            float row[width];
            check(cudaMemcpy(row, s.update.ptr, sizeof(row), cudaMemcpyDeviceToHost));
            for (float x : row)
                if (!std::isfinite(x)) throw std::runtime_error("nonfinite shared output");
            std::cout.write(reinterpret_cast<const char*>(row), sizeof(row));
        }
        add_routed<<<width / 128, 128>>>(s.update.data(), routed.result.data());
        write_mix<Acc><<<streams * width / 128, 128>>>(s.residual.data(), retain, write, s.update.data());
        check(cudaGetLastError());
    }
};

int parse(std::string_view s) {
    int id = 0;
    auto end = s.data() + s.size();
    auto [p, ec] = std::from_chars(s.data(), end, id);
    if (ec != std::errc{} || p != end || id < 0 || id >= vocab)
        throw std::invalid_argument("invalid token");
    return id;
}
} // namespace

int main(int argc, char** argv) try {
    const bool block12 = argc > 1 && std::string_view(argv[1]) == "--block12";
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
    const int root = dense_fp8 || with_attention || with_route || with_experts || with_block ? 2 : options.parse(argc, argv);
    if (argc <= root + 1)
        throw std::invalid_argument("usage: kestrel-prefix [--block12|--attention12|--delta11|--block9|--delta9|--block7|--delta7|--prefix-fp8|--dense-fp8|--attention|--attention-fp8|--route|--experts|--block|--shared-fp8|--block-fp8 | [--lora DIR] [--auto DIR] [--chunk-mib N] [--reserve-mib N]] CHECKPOINT ID [ID|reset ...]");
    std::vector<int> tokens;
    int length = 0, capacity = 1;
    for (int i = root + 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "reset") {
            if (tokens.empty() || tokens.back() < 0 || i == argc - 1)
                throw std::invalid_argument("empty sequence");
            tokens.push_back(-1);
            length = 0;
        } else {
            tokens.push_back(parse(arg));
            if ((with_attention || with_block) && ++length > top_k)
                throw std::invalid_argument("attention requires at most 2048 tokens per sequence");
            if (length > capacity) capacity = length;
        }
    }
    std::optional<kestrel::Lora> lora;
    if (options.enabled) {
        verify_metadata(argv[root]);
        if (!options.adapter.empty()) lora = kestrel::read_lora(options.adapter);
    }
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 0) throw std::runtime_error("requires SM120");
    kestrel::Checkpoint cp(argv[root]);
    std::optional<startup::Upload> upload;
    if (options.enabled) {
        const size_t work = sizeof(float) * (3 * Session::state_size + streams * width +
            2 * width + channels + 2 * out + heads * (1 + steps) + 2 * capacity * head_dim);
        upload = startup::configure(options, argv[root], cp, prop, lora, work);
    }
    Weights weights{cp, {}, upload ? &*upload : nullptr};
    auto table = weights.load("tok_embeddings.weight", {vocab, width});
    std::vector<Layer> layers;
    const int depth = with_attention || with_block ? 6 : 5;
    for (int i = 0; i < depth; ++i) layers.emplace_back(weights, i, attention_fp8, dense_fp8);
    // Pattern positions 5/6 form the attention+MoE block under layers.5.
    // The next mixer starts at checkpoint layers.7; no layers.6 exists.
    auto next_delta = delta7 ? std::make_unique<Layer>(weights, 7) : nullptr;
    auto third_delta = delta9 ? std::make_unique<Layer>(weights, 9) : nullptr;
    auto fourth_delta = delta11 ? std::make_unique<Layer>(weights, 11) : nullptr;
    auto next_attention = attention12 ? std::make_unique<Layer>(weights, 12, true) : nullptr;
    upload.reset();
    weights.upload = nullptr;
    Session s(capacity, fp8 || attention_fp8 || dense_fp8, delta11 ? 6 : delta9 ? 5 : delta7 ? 4 : 3, attention12 ? 2 : 1);
    if (lora) s.adapter = std::make_unique<Adapter>(*lora);
    if (options.enabled) {
        size_t available, total;
        check(cudaMemGetInfo(&available, &total));
        std::cerr << "free_after=" << available << '\n';
        if (available < size_t(options.reserve_mib) * 1048576)
            throw std::runtime_error("insufficient VRAM after allocation to preserve reservation");
    }
    auto router = with_route || with_experts || with_block ? std::make_unique<Router>(weights) : nullptr;
    auto moe = with_experts || with_block ? std::make_unique<Experts>(weights) : nullptr;
    auto shared = with_block ? std::make_unique<Shared>(weights, fp8) : nullptr;
    auto next_router = block7 ? std::make_unique<Router>(weights, 7) : nullptr;
    auto next_moe = block7 ? std::make_unique<Experts>(weights, 7) : nullptr;
    auto next_shared = block7 ? std::make_unique<Shared>(weights, true, 7) : nullptr;
    auto third_router = block9 ? std::make_unique<Router>(weights, 9) : nullptr;
    auto third_moe = block9 ? std::make_unique<Experts>(weights, 9) : nullptr;
    auto third_shared = block9 ? std::make_unique<Shared>(weights, true, 9) : nullptr;
    auto router12 = block12 ? std::make_unique<Router>(weights, 12) : nullptr;
    auto moe12 = block12 ? std::make_unique<Experts>(weights, 12) : nullptr;
    auto shared12 = block12 ? std::make_unique<Shared>(weights, true, 12) : nullptr;
    if (moe12) moe12->reporting = false;
    if (third_moe) third_moe->reporting = false;
    if (next_moe) next_moe->reporting = false;
    if (with_block) moe->reporting = false;
    // Match the wide prefix's projection accumulators at the MoE boundaries.
    auto run_routed = [&](Router& r, Experts& e) {
        if (attention12) {
            r.trace<double>(s.residual.data(), s.input.data(), false);
            e.trace<double>(r, s.input.data());
        } else {
            r.trace(s.residual.data(), s.input.data(), false);
            e.trace(r, s.input.data());
        }
    };
    auto run_shared = [&](Shared& ffn, Experts& e) {
        if (attention12) ffn.step<double>(s, e);
        else ffn.step<float>(s, e);
    };
    s.reset();
    std::cout.exceptions(std::ios::badbit | std::ios::failbit);
    for (int token : tokens) {
        if (token == -1) {
            s.reset();
            continue;
        }
        embed<<<streams * width / 128, 128>>>(table, token, s.residual.data());
        check(cudaGetLastError());
        if (!router || with_block) s.trace();
        for (int i = 0; i < depth; ++i) {
            if (with_block && i == 5) {
                run_routed(*router, *moe);
            }
            s.step(layers[i], i);
            if (!router || with_block) s.trace();
        }
        if (with_block) {
            run_shared(*shared, *moe);
            s.trace();
            if (next_delta) {
                if (next_router) {
                    run_routed(*next_router, *next_moe);
                }
                s.step(*next_delta, 7); // fourth independent DeltaProduct state
                s.trace();
                if (next_shared) {
                    run_shared(*next_shared, *next_moe);
                    s.trace();
                    if (third_delta) {
                        if (third_router) {
                            run_routed(*third_router, *third_moe);
                        }
                        s.step(*third_delta, 9); // source 9 maps to DeltaProduct slot 4
                        s.trace();
                        if (third_shared) {
                            run_shared(*third_shared, *third_moe);
                            s.trace();
                            if (fourth_delta) {
                                s.step(*fourth_delta, 11); // slot 5; no FFN follows this mixer
                                s.trace();
                                if (next_attention) {
                                    // Stage 13 routes on the shortcut before attention 12.
                                    if (router12) run_routed(*router12, *moe12);
                                    s.step(*next_attention, 12);
                                    s.trace();
                                    if (shared12) {
                                        run_shared(*shared12, *moe12);
                                        s.trace();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            if (router) router->trace(s.residual.data(), s.input.data());
            if (moe) moe->trace(*router, s.input.data());
        }
    }
    std::cout.flush();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
