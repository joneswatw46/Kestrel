#include "checkpoint.hpp"
#include "device.hpp"
#include "text.cuh"
#include "moe.cuh"

#include <charconv>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string_view>

namespace {
using namespace text;
using device::check;
using device::Buffer;

struct Floats : Buffer {
    explicit Floats(size_t n) : Buffer(n * sizeof(float)) {}
    float* data() { return reinterpret_cast<float*>(ptr); }
};

struct Weights {
    const kestrel::Checkpoint& source;
    std::vector<std::unique_ptr<Buffer>> storage;

    Weight load(const std::string& name, std::vector<uint64_t> shape) {
        const auto& t = source.at(name);
        if (t.dtype != "BF16" || t.shape != shape)
            throw std::runtime_error("unexpected BF16 layout: " + name);
        auto host = source.read(name);
        auto& w = storage.emplace_back(std::make_unique<Buffer>(host.size()));
        check(cudaMemcpy(w->ptr, host.data(), host.size(), cudaMemcpyHostToDevice));
        return reinterpret_cast<Weight>(w->ptr);
    }
};

struct Router {
    Weight reader, norm, gate;
    Floats bias{experts}, logits{experts};
    Buffer result{sizeof(Routing)};

    explicit Router(Weights& w) {
        reader = w.load("layers.5.shortcut_moe_reader.read_logit", {streams});
        norm = w.load("layers.5.shortcut_moe_pre_norm.weight", {width});
        gate = w.load("layers.5.gate.weight", {experts, width});
        const std::string name = "layers.5.router_biases";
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

    void trace(const float* residual, float* x, bool report = true) {
        read_mix<<<1, 128>>>(residual, reader, norm, x);
        project<<<experts, 128>>>(gate, x, width, logits.data());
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
    Weight down, norm, up;
    Floats input{latent}, hidden_rows{expert_hidden}, outputs{selected * latent};
    Floats merged{latent}, normalized{latent}, result{width};

    explicit Experts(Weights& w) : source(w.source) {
        down = w.load("layers.5.routed_expert_down_proj.weight", {latent, width});
        norm = w.load("layers.5.routed_expert_norm.weight", {latent});
        up = w.load("layers.5.routed_expert_up_proj.weight", {width, latent});
    }

    void trace(const float* data, int count) {
        std::vector<float> row(count);
        check(cudaMemcpy(row.data(), data, count * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : row)
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite expert trace");
        if (reporting) std::cout.write(reinterpret_cast<const char*>(row.data()), count * sizeof(float));
    }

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
        expert_project<<<rows, 128>>>(reinterpret_cast<const uint8_t*>(packed->ptr),
                                     reinterpret_cast<const uint8_t*>(scale->ptr), x, cols, y);
        check(cudaGetLastError());
        // The matrix is local to this call; finish its consumer before release.
        check(cudaDeviceSynchronize());
    }

    void trace(Router& router, const float* x) {
        project<<<latent, 128>>>(down, x, width, input.data());
        trace(input.data(), latent);
        Routing pick{};
        check(cudaMemcpy(&pick, router.result.ptr, sizeof(pick), cudaMemcpyDeviceToHost));
        for (int j = 0; j < selected; ++j) {
            if (pick.ids[j] < 0 || pick.ids[j] >= experts)
                throw std::runtime_error("invalid expert ID");
            const auto p = "layers.5.experts." + std::to_string(pick.ids[j]) + ".";
            matrix(p + "w1.weight", expert_hidden, latent, input.data(), hidden_rows.data());
            trace(hidden_rows.data(), expert_hidden);
            expert_activation<<<expert_hidden / 128, 128>>>(hidden_rows.data());
            trace(hidden_rows.data(), expert_hidden);
            matrix(p + "w2.weight", latent, expert_hidden, hidden_rows.data(), outputs.data() + j * latent);
            trace(outputs.data() + j * latent, latent);
        }
        expert_combine<<<1, 128>>>(outputs.data(), reinterpret_cast<Routing*>(router.result.ptr),
                                   norm, merged.data(), normalized.data());
        trace(merged.data(), latent);
        trace(normalized.data(), latent);
        project<<<width, 128>>>(up, normalized.data(), latent, result.data());
        check(cudaGetLastError());
        trace(result.data(), width);
    }
};

struct Layer {
    Weight read, norm, write, retain;
    Weight wq{}, wk{}, wv{}, gate{}, decay{}, beta{}, qconv{}, kconv{}, vconv{};
    Weight log_a{}, bias{}, out_norm{}, wo{}, up{}, down{};

    Layer(Weights& weights, int layer) {
        const auto p = "layers." + std::to_string(layer) + ".";
        bool dense = layer == 1 || layer == 3;
        const auto type = p + (dense ? "ffn" : "attention");
        const auto port = type + "_connection.";
        read = weights.load(port + "reader.read_logit", {streams});
        norm = weights.load(type + "_norm.weight", {width});
        write = weights.load(port + "writer.write_logit", {streams});
        retain = weights.load(port + "writer.discount.retention_logit", {streams});
        if (dense) {
            up = weights.load(p + "ffn.ffn.w1.weight", {hidden, width});
            down = weights.load(p + "ffn.ffn.w2.weight", {width, hidden});
            return;
        }
        const auto a = p + "attention.";
        if (layer == 5) {
            wq = weights.load(a + "wq.weight", {query_width, width});
            wk = weights.load(a + "wk.weight", {head_dim, width});
            wv = weights.load(a + "wv.weight", {head_dim, width});
            wo = weights.load(a + "wo.weight", {width, query_width});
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

struct Session {
    static constexpr int state_size = out * key + channels * 3;
    Floats cache{3 * state_size}, residual{streams * width}, input{width}, update{width};
    Floats scratch{channels}, gates{out}, ab{heads * (1 + steps)}, mixed{out};
    Floats keys, values;
    int position = 0;

    explicit Session(int capacity)
        : keys(capacity * head_dim), values(capacity * head_dim) {}

    void reset() {
        // Previous KV entries become unreachable. Each position is overwritten
        // before the inclusive attention read. DeltaProduct has no such cursor.
        position = 0;
        check(cudaMemset(cache.ptr, 0, 3 * state_size * sizeof(float)));
    }

    void mixer(const Layer& w, int slot) {
        float* state = cache.data() + slot * state_size;
        float* history = state + out * key;
        float* qkv = scratch.data();
        project<<<qdim, 128>>>(w.wq, input.data(), width, qkv);
        project<<<kdim, 128>>>(w.wk, input.data(), width, qkv + qdim);
        project<<<vdim, 128>>>(w.wv, input.data(), width, qkv + qdim + kdim);
        project<<<out, 128>>>(w.gate, input.data(), width, gates.data());
        project<<<heads, 128>>>(w.decay, input.data(), width, ab.data());
        project<<<heads * steps, 128>>>(w.beta, input.data(), width, ab.data() + heads);
        convolve<<<qdim / 128, 128>>>(qkv, w.qconv, history, qdim, true);
        convolve<<<kdim / 128, 128>>>(qkv + qdim, w.kconv, history + 3 * qdim, kdim, true);
        convolve<<<vdim / 128, 128>>>(qkv + qdim + kdim, w.vconv,
                                      history + 3 * (qdim + kdim), vdim, false);
        delta<<<out, 128>>>(qkv, ab.data(), w.log_a, w.bias, state, mixed.data());
        gate_norm<<<heads, 128>>>(mixed.data(), gates.data(), w.out_norm);
        project<<<width, 128>>>(w.wo, mixed.data(), out, update.data());
    }

    void attention(const Layer& w) {
        float* q = scratch.data();
        float* context = q + query_width;
        project<<<query_width, 128>>>(w.wq, input.data(), width, q);
        project<<<head_dim, 128>>>(w.wk, input.data(), width, keys.data() + position * head_dim);
        project<<<head_dim, 128>>>(w.wv, input.data(), width, values.data() + position * head_dim);
        ++position;
        attend<<<query_heads, 128>>>(q, keys.data(), values.data(), position, context);
        project<<<width, 128>>>(w.wo, context, query_width, update.data());
    }

    void step(const Layer& w, int index) {
        read_mix<<<1, 128>>>(residual.data(), w.read, w.norm, input.data());
        if (index == 5) {
            attention(w);
        } else if (w.up) {
            project<<<hidden, 128>>>(w.up, input.data(), width, scratch.data());
            activation<<<hidden / 128, 128>>>(scratch.data());
            project<<<width, 128>>>(w.down, scratch.data(), hidden, update.data());
        } else {
            mixer(w, index / 2);
        }
        write_mix<<<streams * width / 128, 128>>>(residual.data(), w.retain, w.write, update.data());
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

struct Shared {
    Weight read, norm, up, down, write, retain;
    explicit Shared(Weights& w) {
        read = w.load("layers.5.ffn_connection.reader.read_logit", {streams});
        norm = w.load("layers.5.ffn_norm.weight", {width});
        up = w.load("layers.5.shared_experts.w1.weight", {expert_hidden, width});
        down = w.load("layers.5.shared_experts.w2.weight", {width, expert_hidden});
        write = w.load("layers.5.ffn_connection.writer.write_logit", {streams});
        retain = w.load("layers.5.ffn_connection.writer.discount.retention_logit", {streams});
    }
    void step(Session& s, Experts& routed) {
        read_mix<<<1, 128>>>(s.residual.data(), read, norm, s.input.data());
        project<<<expert_hidden, 128>>>(up, s.input.data(), width, s.scratch.data());
        expert_activation<<<expert_hidden / 128, 128>>>(s.scratch.data());
        project<<<width, 128>>>(down, s.scratch.data(), expert_hidden, s.update.data());
        add_routed<<<width / 128, 128>>>(s.update.data(), routed.result.data());
        write_mix<<<streams * width / 128, 128>>>(s.residual.data(), retain, write, s.update.data());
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
    const bool with_attention = argc > 1 && std::string_view(argv[1]) == "--attention";
    const bool with_route = argc > 1 && std::string_view(argv[1]) == "--route";
    const bool with_experts = argc > 1 && std::string_view(argv[1]) == "--experts";
    const bool with_block = argc > 1 && std::string_view(argv[1]) == "--block";
    const int root = with_attention || with_route || with_experts || with_block ? 2 : 1;
    if (argc <= root + 1)
        throw std::invalid_argument("usage: kestrel-prefix [--attention|--route|--experts|--block] CHECKPOINT ID [ID|reset ...]");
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
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 0) throw std::runtime_error("requires SM120");
    kestrel::Checkpoint cp(argv[root]);
    Weights weights{cp, {}};
    auto table = weights.load("tok_embeddings.weight", {vocab, width});
    std::vector<Layer> layers;
    const int depth = with_attention || with_block ? 6 : 5;
    for (int i = 0; i < depth; ++i) layers.emplace_back(weights, i);
    Session s(capacity);
    auto router = with_route || with_experts || with_block ? std::make_unique<Router>(weights) : nullptr;
    auto moe = with_experts || with_block ? std::make_unique<Experts>(weights) : nullptr;
    auto shared = with_block ? std::make_unique<Shared>(weights) : nullptr;
    if (with_block) moe->reporting = false;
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
                router->trace(s.residual.data(), s.input.data(), false);
                moe->trace(*router, s.input.data());
            }
            s.step(layers[i], i);
            if (!router || with_block) s.trace();
        }
        if (with_block) {
            shared->step(s, *moe);
            s.trace();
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
