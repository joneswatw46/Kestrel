// Build an in-memory GDP + MoE block. Only model loading and initial session
// state are synthetic. The prompt allocator and Session::body run as in a pass.
#include "exl3_session.hpp"
#include "exl3_prompt_case.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include <stdexcept>

namespace basalt::models::mistral5 {

struct Exl3SessionFixture {
    Mistral5Model m;

    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }

    template <class T>
    T* allocate(size_t n) {
        auto* p = static_cast<T*>(m.device_buf(n * sizeof(T)));
        if (!p) throw std::runtime_error("session test allocation failed");
        return p;
    }

    template <class T>
    T* upload(const std::vector<T>& src) {
        T* p = allocate<T>(src.size());
        check(cudaMemcpy(p, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }

    // Sparse BF16 projections keep the mixer and shared FFN nonzero. Using
    // BF16 for the shared FFN forces its real FP32 hidden write to Work::ffh.
    Bf16 projection(int rows, int k) {
        std::vector<uint16_t> w((size_t) rows * k);
        for (int r = 0; r < rows; ++r) w[(size_t) r * k + r % k] = 0x3f80;  // 1
        return {upload(w), rows, k};
    }

    Mx8 dense(int rows, int k) {
        Mx8 mat;
        mat.rows = rows;
        mat.K = k;
        mat.bf16 = projection(rows, k).w;
        return mat;
    }

    void block(const Geometry& g) {
        const int e = g.n_embd, d = g.n_latent, f = g.n_ff_exp;
        const auto& s = g.gdp;
        auto& b = m.blocks_[0].emplace_back();
        b.b = g.blocks.front();
        b.state = b.moe.layer = 0;
        const float* zero = upload(std::vector<float>(e, 0.f));
        const float* one = upload(std::vector<float>(e, 1.f));
        b.attn = b.ffn = Ports{zero, zero, zero};
        b.attn_norm = b.ffn_norm = b.gdp.norm = b.moe.norm = b.moe.lat_norm = one;
        b.gdp.in = dense(s.conv_cols() + s.out_cols(), e);
        b.gdp.ab = projection(s.heads * (1 + s.n), e);
        b.gdp.a_log = b.gdp.dt_bias = zero;
        b.gdp.conv = upload(std::vector<float>((size_t) s.conv_cols() * s.conv, 0.25f));
        b.gdp.out = dense(e, s.out_cols());
        b.moe.read = zero;
        b.moe.lat_down = projection(d, e);
        b.moe.lat_up = projection(e, d);
        b.moe.sh_up = dense(f, e);
        b.moe.sh_down = dense(e, f);

        // Every token hits experts 0..9 in order. Every uniform run needs
        // multiple dequant batches, and both v8 rate groups gather every token.
        b.moe.router = {upload(std::vector<uint16_t>((size_t) g.n_expert * e)), g.n_expert, e};
        std::vector<float> bias(g.n_expert);
        for (int i = 0; i < g.n_used; ++i) bias[i] = float(g.n_used - i);
        b.moe.bias = upload(bias);
    }

    void experts(PromptPath& path, Geometry& g) {
        const int d = g.n_latent, f = g.n_ff_exp;
        auto bytes = [&](int type) { return kernels::cpu::exl3_gateless_blob_bytes(type, type, d, f); };
        auto blob = [&](int type) {
            // Two trellises followed by four FP16 scale vectors.
            std::vector<uint16_t> data(bytes(type) / 2, kernels::f16_from_f32(0.25f));
            uint32_t seed = type;
            const size_t codes = data.size() - kernels::cpu::exl3_gateless_vec_bytes(d, f) / 2;
            for (size_t i = 0; i < codes; ++i) {
                seed = 1664525u * seed + 1013904223u;
                data[i] = uint16_t(seed >> 16);
            }
            return upload(data);
        };
        auto& l = m.pack_.experts.emplace_back();
        l.gu_type = l.d_type = g.ex_gu_type;
        l.blob_bytes = g.ex_blob_bytes = bytes(l.gu_type);
        const auto* main = blob(l.gu_type);
        const auto* alternate = g.exl3_v8 ? blob(164) : nullptr;
        uint64_t offset = 0;
        for (int i = 0; i < g.n_expert; ++i) {
            const bool odd = g.exl3_v8 && i % 2;
            const int type = odd ? 164 : l.gu_type;
            path.up_h_.push_back(odd ? alternate : main);
            if (!g.exl3_v8) continue;
            l.expert_gu_type.push_back(type);
            l.expert_up_type.push_back(type);
            l.expert_d_type.push_back(type);
            l.expert_off.push_back(offset);
            l.expert_bytes.push_back(bytes(type));
            offset += bytes(type);
        }
        path.staged_blobs_ = path.up_h_;
    }

    void run(int n, int capacity, bool mixed, bool independent, const exl3_case::Observe& observe) {
        Geometry& g = m.pack_.geo;
        g = exl3_case::geometry(mixed);
        g.n_moe = 1;
        g.blocks.push_back({0, 0, Kind::Gdp, 0});
        m.tier_ = std::make_unique<core::ExpertTier>(core::ExpertTierSpec{});
        check(cudaStreamCreate(&m.stream_[0]));
        m.prompt_ = std::make_unique<PromptPath>(m);
        auto& path = m.prompt();
        block(g);
        experts(path, g);
        m.local_geo_ = g;
        std::string err;
        if (!path.init(err)) throw std::runtime_error(err);
        path.rows_ = capacity;
        check(path.alloc_all());
        check(cudaMemcpy(path.up_ptrs_, path.up_h_.data(), g.n_expert * sizeof(void*), cudaMemcpyHostToDevice));
        Work& w = path.work();
        if (w.R != capacity || !w.prompt_rows(n) || n > capacity || w.lat != w.ffh)
            throw std::runtime_error("expected prompt allocator to borrow ffh");
        const WorkScratchPlan plan(g, capacity, true, true, ExpertBufs::hidden_bytes(g, capacity));
        if (independent) {
            w.lat = allocate<float>(plan.latent);
            w.ex_rows = allocate<float>(plan.pairs);
            w.ffh = allocate<float>((size_t) capacity * plan.wide);
        }

        Session session(m);
        session.prompt_ = &path;
        const auto st = session.stream_ = m.stream();
        session.gs_ = upload(std::vector<float>((size_t) g.gdp.heads * kGdpK * kGdpV));
        session.gconv_ = upload(std::vector<float>((size_t) (g.gdp.conv - 1) * g.gdp.conv_cols()));
        std::vector<float> x((size_t) n * g.n_embd);
        for (size_t i = 0; i < x.size(); ++i) x[i] = (int(i % 127) - 63) / 64.f;
        replicate_streams(upload(x), n, g.n_embd, w.streams, st);
        check(cudaMemsetAsync(w.ffh, 0, (size_t) capacity * plan.wide * sizeof(float), st));
        check(cudaMemsetAsync(w.ex_rows, 0xff, plan.pairs * sizeof(float), st));
        PrefillStageClock<PrefillCudaEvents> clock(path.timing, {st}, [&](PrefillStage stage) {
            observe(stage, {st, w.lat, w.ffh, w.routed, w.streams});
        });
        // only_block=0 includes the final residual commit for this chunk.
        session.body(w, n, 0, n, false, 0);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(st));
    }
};

}  // namespace basalt::models::mistral5

void exl3_case::run_layer(int rows, int capacity, bool mixed, bool independent, const Observe& observe) {
    nano::Exl3SessionFixture{}.run(rows, capacity, mixed, independent, observe);
}
