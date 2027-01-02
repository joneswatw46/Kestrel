// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/exl3_dense.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/bf16_vhead.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/sampler_compact.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/native_dump.hpp"
#include "models/mistral5/native_expert_act.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

bool PrefillCudaEvents::enabled() const {
    const char* env = std::getenv("KESTREL_PREFILL_TIMING");
    return force || (env && env[0] && env[0] != '0');
}

cudaEvent_t PrefillCudaEvents::record() const {
    cudaEvent_t e = nullptr;
    if (cudaEventCreate(&e) != cudaSuccess) throw std::runtime_error("mistral5: create prefill event");
    if (cudaEventRecord(e, stream) != cudaSuccess) {
        cudaEventDestroy(e);
        throw std::runtime_error("mistral5: record prefill event");
    }
    return e;
}

void PrefillCudaEvents::wait(Event e) const {
    if (cudaEventSynchronize(e) != cudaSuccess) throw std::runtime_error("mistral5: wait for prefill timing");
}

float PrefillCudaEvents::elapsed(Event a, Event b) const {
    float ms = 0;
    if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) throw std::runtime_error("mistral5: read prefill timing");
    return ms;
}

// Called only after finish() has waited for the pass. Every active CTA
// contributed one sample per output band, including ragged final strips.
PromptPath::ActivationTiming PromptPath::read_activation_timing() const {
    ActivationTiming up{};
    if (!timing || (!timing->tile_rows && !timing->fused_rows)) return up;
    auto read = [&](bk::exl3_tile::UpTiming& result, const bk::exl3_tile::UpTiming* src, int rows) {
        if (rows && (cudaMemcpy(&result, src, sizeof(result), cudaMemcpyDeviceToHost) != cudaSuccess ||
                     !result.covers(rows, m_.geo().n_ff_exp)))
            throw std::runtime_error("mistral5: incomplete EXL3 activation timing");
    };
    if (!exl3_meta_) throw std::runtime_error("mistral5: missing EXL3 activation timing");
    read(up.tile, &exl3_meta_->activation.tile, timing->tile_rows);
    read(up.fused, &exl3_meta_->activation.fused, timing->fused_rows);
    return up;
}

void PromptPath::report_timing(int rows, int chunks) {
    if (!timing) return;
    using S = PrefillStage;
    const auto t = timing->finish();
    const auto up = read_activation_timing();
    const double tile_act = up.tile.epilogue_ms(t[S::TileUp]);
    const double fused_act = up.fused.epilogue_ms(t[S::FusedUp]);
    basalt::log::info("basalt mistral5",
                      "prefill timing rows=%d chunks=%d route+experts=%.3f ms attention/GDP=%.3f ms "
                      "moe-finish+ffn=%.3f ms other=%.3f ms total=%.3f ms",
                      rows, chunks, t.experts(), t[S::Attention], t[S::Finish], t[S::Other], t.total);
    if (bk::cpu::exl3_supported(m_.geo().ex_gu_type))
        basalt::log::info("basalt mistral5",
                          "EXL3 expert timing (ms) rows=%d route=%.3f staging=%.3f sort=%.3f bounds+sync=%.3f "
                          "plan=%.3f dequant=%.3f gather+cast=%.3f up-gemm=%.3f activation=%.3f down-gemm=%.3f "
                          "scatter=%.3f small-run=%.3f fused=%.3f combine=%.3f other=%.3f strided-gemms=%d "
                          "grouped-gemms=%d grouped-attempts=%d tile-up=%.3f tile-down=%.3f "
                          "tile-experts=%d tile-rows=%d pipeline-layers=%d "
                          "activation-gemm=%.3f activation-small=%.3f activation-tile-est=%.3f "
                          "tile-active-cta-ms=%.3f tile-activation-cta-ms=%.3f "
                          "activation-gemm-rows=%d activation-pad-rows=%d activation-small-rows=%d "
                          "activation-fused-est=%.3f activation-fused2-output=%.3f fused-up=%.3f "
                          "activation-fused-rows=%d activation-fused2-rows=%d vector-activations=%d",
                          rows, t[S::Route], t[S::Staging], t[S::Sort], t[S::Bounds], t[S::Plan], t[S::Dequant],
                          t[S::Gather], t[S::Up], t.activation(tile_act, fused_act), t[S::Down], t[S::Scatter], t.small(),
                          t.fused(), t[S::Combine], t[S::Experts], timing->strided_gemms,
                          timing->grouped_gemms, timing->grouped_attempts, t[S::TileUp], t[S::TileDown],
                          timing->tile_experts, timing->tile_rows, timing->pipeline_layers,
                          t[S::Activation], t[S::SmallActivation], tile_act, up.tile.active_ns * 1e-6,
                          up.tile.epilogue_ns * 1e-6, timing->gemm_rows, timing->padding_rows, timing->small_rows,
                          fused_act, t[S::Fused2Output], t[S::FusedUp], timing->fused_rows, timing->fused2_rows,
                          timing->vector_activations);
    if (bk::cpu::exl3_supported(m_.geo().ex_gu_type)) {
        using P = ExpertPath;
        for (int i = 0; i < kExpertBins; ++i) {
            const auto& b = t.bins[i];
            basalt::log::info("basalt mistral5",
                              "EXL3 expert histogram (ms) rows=%d run=%s pairs=%lld pipeline=%.3f tile=%.3f "
                              "gemm=%.3f small=%.3f fused=%.3f apportioned=%d "
                              "pipeline-pairs=%lld gemm-pairs=%lld",
                              rows, kExpertRanges[i], (long long) b.pairs, b[P::Pipeline], b[P::Tile],
                              b[P::Gemm], b[P::Small], b[P::Fused], int(b.apportioned),
                              (long long) b.path_pairs[(size_t) P::Pipeline], (long long) b.path_pairs[(size_t) P::Gemm]);
        }
    }
}

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 3 * w.R;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    adapted_ = adapter_ >= 0;
    if (adapted_) std::fill_n(io + 2 * w.R, rows, adapter_);
    cudaMemcpyAsync(w.io, io, (size_t) (adapted_ ? 3 : 2) * w.R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool Session::enable_dense() const {
    const bool native = !m_.tp2() && m_.pack().native_exl3_kernel();
    const bool uniform = m_.decode_uniform();
    if (!decode_mode_.two_words || !native || !uniform) return false;
    int major, minor, sms;
    const int dev = m_.device();
    return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
           bk::exl3_core::dense_enabled(decode_mode_, major * 10 + minor, sms, native, uniform, g_);
}

// A window of `rows` rows at pos0 (rows <= w_.R): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err, int vhead, bool generating) {
    batch_logits_ = nullptr;
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err) || !ex->launch_peers(rows, err)) return false;
    decode_pairs_ = 0;
    dense_ = {};
    decode_run_ = "direct";
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        // Only the text generation body owns this scope. Drafts, prompt
        // tails, image embeddings and out-of-window head calls stay dynamic.
        struct Reset {
            bool& active;
            ~Reset() { active = false; }
        } reset{dense_window_};
        dense_window_ = bk::exl3_core::dense_window(dense_enabled_, generating, embeds, head, rows);
        if (embeds) {
            replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true, -1, vhead);
        } else {
            const uint64_t key = single_window_graph_key(keys, ex->all_on_card(), head, rows, vhead, adapted_, dense_window_);
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                ok = it->second.launch(stream_, err);
                decode_pairs_ = it->second.decode_pairs;
                if (ok) dense_ = it->second.dense;
                decode_run_ = "replay";
            } else if (direct_.insert(key).second || nocapture_.count(key) != 0 ||
                       std::getenv("KESTREL_NATIVE_DUMP")) {   // a shape's first window runs direct, as does one whose graph found no device memory
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true, -1, vhead);
            } else {
                // Keep only the active keys bucket's captured graphs so dead past buckets never pin VRAM.
                bool stale_bucket = false;
                for (const auto& kv : graphs_)
                    if (single_window_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
                if (stale_bucket && cudaStreamSynchronize(stream_) == cudaSuccess) evict_graphs(keys);
                core::CapturedGraph gr;
                ok = gr.begin(stream_, err);
                if (ok) {
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true, -1, vhead);
                    using Priority = core::CapturedGraph::Priority;
                    ok = gr.end(stream_, err, Priority::Captured) && gr.launch(stream_, err);
                }
                if (ok) {
                    graphs_.try_emplace(key, std::move(gr), decode_pairs_, dense_);
                    decode_run_ = "capture_launch";
                } else if (gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran: run the window direct
                    (void) cudaGetLastError();
                    err.clear();
                    (void) cudaStreamSynchronize(stream_);
                    evict_graphs();
                    nocapture_.insert(key);
                    decode_pairs_ = 0;
                    dense_ = {};
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true, -1, vhead);
                    ok = true;
                }
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    // A failed launch can leave a group's event pointing at the preceding window.
    // Do not release promotions or publish a choice log against that stale event.
    if (!ok || !check(err) || ex->failed(err)) {
        ex->abort_window(err, stream_);
        (void) cudaStreamSynchronize(side_);
        (void) cudaStreamSynchronize(stream_);
        return false;
    }
    ex->issue_copies();
    ex->end_window(rows, stream_);
    head_exact_ = head == 0 || !vhead;
    win_pos_ = pos0;
    win_rows_ = rows;
    win_inplace_ = rows == 1;
    win_conv_inplace_ = false;
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return check(err) && !ex->failed(err);
}

bool Session::touched(const Work& w, At at) const {
    if (layer_ < 0) return false;
    const int place = place_of(layer_, at);
    return w.prompt ? adapter_ >= 0 && m_.adapters()->host(place, adapter_) != nullptr : adapted_ && m_.adapters()->touches(place);
}

void Session::adapt(const Work& w, std::initializer_list<std::pair<At, float*>> to, int64_t ld, const float* x, int rows, float* z,
                    adapter::Num x_num) {
    if (layer_ < 0) return;
    std::vector<adapter::Step> steps;
    for (const auto& [at, y] : to) steps.push_back({place_of(layer_, at), y, ld});
    const bool streams = to.begin()->first == At::Stream;   // each row's, one after another
    if (streams) rows *= kStreams;
    if (w.prompt) adapter::chunk(*m_.adapters(), m_.device(), adapter_, steps, x, x_num, adapter::Num::F32, rows, z, stream_);
    else if (adapted_)
        adapter::window(*m_.adapters(), m_.device(), steps, x, x_num, adapter::Num::F32, rows, w.io + 2 * w.R, z, stream_, streams ? kStreams : 1);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y) {
    if (m.bf16) {
        if (!x) throw std::runtime_error("mistral5 native BF16 product needs float activations");
        bf16(w, m.bf16, m.rows, m.K, x, rows, y, m.rows);
        return;
    }
    if (m_.pack().native_bf16_kernel())
        throw std::runtime_error("mistral5 native official product keeps restored BF16 projections");
    if (w.prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (m.is_exl3()) {
        if (!x) throw std::runtime_error("mistral5 exl3_dense: null activation");
        const auto launch = bk::exl3_core::dense_gemv((int) m.K, m.exl3_n, m.exl3, x, y, (int) m.rows, rows,
                                                      w.exl3_dense_scr, stream_, dense_window_);
        if (launch.fixed_k2 == 14) dense_.k14 += launch.chunks;
        if (launch.fixed_k2 == 10) dense_.k10 += launch.chunks;
        if (launch.fixed_k2 == 8) dense_.k8 += launch.chunks;
        return;
    }
    if (x) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    if (rows == 32 && bk::native_mxfp8_full32(m.w, w.xq, y, (int) m.K, (int) m.rows, m.paired, w.scores,
                                              (size_t) w.score_cap * sizeof(float), stream_))
        return;
    if (m.paired) {
        if (rows > 32) throw std::runtime_error("mistral5 decode: paired MXFP8 weight exceeds 32 rows");
        bk::native_mxfp8_paired_mmvq(m.w, w.xq, y, (int) m.K, rows, stream_);
        return;
    }
    if (rows > kRows && w.xp) {   // a batch window of more than one tile of columns: one pass over the activations, then the product reads them packed
        bk::native_mxfp8_pack_act(w.xq, w.xp, (int) m.K, rows, stream_);
        bk::native_mxfp8_mmvq_packed(m.w, w.xp, y, (int) m.K, (int) m.rows, rows, stream_);
        return;
    }
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::bf16(const Work& work, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (work.prompt_rows(rows)) {
        prompt_->bf16(w, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, w, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go. A batch window's products run over every row, the recurrence over each
// segment's rows on its session's state and records.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    const bool batch = !segs_.empty();
    const int stride = rows > kRows ? kSoloRows : kRows;
    float* ab = window && !batch ? rec_ab_ + (size_t) b.state * stride * abw : w.ab;
    const int64_t lab = window ? abw : abw + (int64_t) s.heads * s.rec_n();   // a prompt slice's rows keep their inner products after the decays
    const bool packed_prompt = w.prompt_rows(rows) && !b.gdp.in.bf16;
    if (packed_prompt) {
        if (m_.pack().native_bf16_kernel())
            throw std::runtime_error("mistral5 native official prompt GDP stays on restored BF16 projections");
        prompt_->gdp_input(b.gdp, reinterpret_cast<const uint16_t*>(w.xa), rows, w.proj, ab, lab, stream_);
    } else {
        mx8(w, b.gdp.in, (xq && !b.gdp.in.bf16 && !b.gdp.in.is_exl3()) ? nullptr : w.xa, rows, w.proj);
    }
    adapt(w, {{At::Q, w.proj}, {At::K, w.proj + s.q_cols()}, {At::V, w.proj + s.q_cols() + s.k_cols()}, {At::Gate, w.proj + cc}}, P, w.xa, rows,
          w.ad_z, packed_prompt ? adapter::Num::BF16 : adapter::Num::F32);
    // Native adapters need all of xa in FP32 before the decay records reuse its tail.
    if (!packed_prompt) bf16(w, b.gdp.ab.w, abw, E, w.xa, rows, ab, lab);
    float* st = gs_ + (size_t) b.state * sf;
    float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    if (window) {
        if (batch) {   // every segment in one launch each, on its own session's history, records and states
            const GdpOff off{(int64_t) b.state * (s.conv - 1) * cc, (int64_t) b.state * kRows * cc, (int64_t) b.state * kRows * abw,
                             (int64_t) b.state * (int64_t) sf};
            const int nseg = (int) segs_.size();
            gdp_conv_prep_segs(w.proj, P, b.gdp.conv, rows, s, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, m_.batch().gseg, nseg, off,
                               stream_, m_.batch().seg_of);
            gdp_scan_segs(abw, s, w.go, m_.batch().gseg, nseg, off, stream_);
        } else {
            float* in = rec_in_ + (size_t) b.state * stride * cc;
            float* conv = rec_conv_ + (size_t) b.state * stride * cc;
            // the records keep the inputs and the prepared rows
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, stream_);
            gdp_scan(conv, ab, abw, st, rows == 1 ? st : gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);   // one row: in place
        }
    } else {
        gdp_conv_prompt(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        if (scan_fork_ >= 0) experts_beside(w, rows);   // the recurrence is narrow: the routed experts fill the rest of the card
        void* tc_scr = prompt_ ? prompt_->gdp_tc_scratch() : nullptr;
        const size_t tc_bytes = tc_scr ? prompt_->gdp_tc_bytes() : 0;
        const bool tc_used = tc_scr && gdp_scan_tc_prompt(w.proj, P, ab, lab, st, st, rows, s, w.go, stream_, tc_scr, tc_bytes);
        if (prompt_) prompt_->note_gdp_tc(tc_used);
        if (!tc_used) {
            gdp_gram(w.proj, P, ab, lab, rows, s, stream_);
            gdp_scan_prompt(w.proj, P, ab, lab, st, st, rows, s, w.go, stream_);
        }
    }
    const bool chunk = w.prompt_rows(rows);
    const bool out_exl3 = b.gdp.out.is_exl3();
    float* normalized = b.gdp.out.bf16 ? w.gn : (out_exl3 || touched(w, At::Out) ? w.go : nullptr);
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, normalized,
                  (out_exl3 || b.gdp.out.bf16) ? nullptr : (chunk ? prompt_->input_planes() : w.xq),
                  chunk && !b.gdp.out.bf16 && !out_exl3 ? GdpCodes::MXFP8 : GdpCodes::Q8_1, stream_);
    if (join_pending_) {
        cudaStreamWaitEvent(stream_, join_ev_, 0);
        join_pending_ = false;
    }
    mx8(w, b.gdp.out, b.gdp.out.bf16 ? w.gn : (out_exl3 ? w.go : nullptr), rows, w.upd);
    adapt(w, {{At::Out, w.upd}}, E, normalized ? normalized : w.go, rows, w.ad_z);
    adapt(w, {{At::OutAfter, w.upd}}, E, w.upd, rows, w.ad_z);
}

const SdsaCache& Session::seg_cache(const Seg& sg, int state) const {
    return state == kMtpState ? sg.s->mtp_cache_ : sg.s->caches_[(size_t) state];
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`. In a batch window (`state` the layer's cache index) each segment's rows go
// to its session's cache; the products run over every row.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only, bool xq, int state) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, kv_rows = 2LL * g_.head_dim, kwr = s.idx_kw.rows;
    const int H = keys_only ? 0 : g_.idx_heads;
    const bool mx_slice = keys_only && !s.qkv.bf16 && !w.prompt && rows <= kRows && !s.qkv.paired && !s.qkv.is_exl3() &&
                          s.qkv.K % 128 == 0 && qd % 16 == 0 && s.qkv.rows == qd + kv_rows && kv_rows % 16 == 0;
    const int64_t ld = mx_slice ? kv_rows : s.qkv.rows;
    const int64_t k_off = mx_slice ? 0 : qd;
    if (mx_slice) {
        Mx8 kv = s.qkv;
        kv.w += static_cast<size_t>(qd) * static_cast<size_t>(kv.K / 128) * 132u;
        kv.rows = kv_rows;
        mx8(w, kv, xq ? nullptr : x, rows, w.proj);
        adapt(w, {{At::K, w.proj}, {At::V, w.proj + g_.head_dim}}, ld, x, rows, w.ad_z);
    } else {
        mx8(w, s.qkv, xq && !s.qkv.bf16 && !s.qkv.is_exl3() ? nullptr : x, rows, w.proj);
        adapt(w, {{At::Q, w.proj}, {At::K, w.proj + qd}, {At::V, w.proj + qd + g_.head_dim}}, ld, x, rows, w.ad_z);
    }
    bf16(w, s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    const auto keys_of_rows = [&](const SdsaCache& sc, int r0, int n) {
        const float* key = w.proj + (size_t) r0 * ld + k_off;
        kv_store(key, key + g_.head_dim, ld, pos + r0, n, sc, stream_,
                 mx_slice ? nullptr : (w.proj + (size_t) r0 * ld), ld, g_.n_head);
        idx_prepare(w.iq + (size_t) r0 * g_.idx_heads * g_.idx_dim, w.kw + (size_t) r0 * kwr, kwr, s.k_norm, s.k_norm_b,
                    g_.idx_eps, pos + r0, n, H, head_scale, sc, w.qf + (size_t) r0 * g_.idx_heads * g_.idx_dim,
                    w.qw + (size_t) r0 * g_.idx_heads, stream_);
    };
    if (segs_.empty() || state == -1) keys_of_rows(c, 0, rows);
    else
        for (const Seg& sg : segs_) keys_of_rows(seg_cache(sg, state), sg.row0, sg.rows);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`. In a batch window each
// segment's rows read its session's cache (layer `state`) up to its own keys' bound.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out, bool xq, int state, int64_t prompt_end) {
    sdsa_keys(w, s, c, x, rows, pos, false, xq, state);
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const bool use_q8 = !w.prompt_rows(rows);
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    const bool rows_f32 = !use_q8 || s.out.bf16 || s.out.is_exl3() || touched(w, At::Out);
    const auto window_attend = [&](int r0, int n, const SdsaCache& sc, int64_t kb, const uint8_t* const* row_kv) {
        const float* q = w.proj + (size_t) r0 * ld;
        if (rows_f32)
            sdsa_attend(q, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb, w.attn_scr, w.att + (size_t) r0 * qd, stream_, row_kv);
        else
            sdsa_attend_q8_1(q, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb, w.attn_scr,
                             static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, stream_, row_kv);
    };
    float* att = w.att;
    const auto attend = [&](const SdsaCache& sc, int row0, int nrows, int64_t kb) {
        uint32_t* k_panels = nullptr;
        uint32_t* k_panels_hi = nullptr;
        int64_t k_split = 0;
        float* q_panels = nullptr;
        const int64_t pos_end = std::min(kb, backed_);
        float* scores = w.scores;
        bool screen = false;
        const bool panel_ctx = !use_q8 && prompt_ && row0 == 0 && segs_.empty() && &w == &prompt_->work();
        if (panel_ctx) {
            // Only QKV remains live in the projection after idx_prepare. Lay out attention just past
            // QKV, followed by a whole score panel for retries, then the packed keys and queries.
            const int64_t width = g_.gdp.conv_cols() + g_.gdp.out_cols();
            const int64_t spare = (int64_t) w.R * (width - ld - qd) - 32 * kb;
            screen = (kb == (1 << 20) || (kb == (1 << 19) && w.pass >= 128)) &&
                     prompt_end <= pos_end && prompt_end - nrows >= kb / 2 &&
                     nrows >= 2048 && nrows % 32 == 0 && w.pass >= 32 && H == 4 && g_.idx_dim == kIdxDim &&
                     g_.top_k == 2048 && m_.slots() == 1 && !m_.experts()->peer() && spare > 0 &&
                     (size_t) spare * sizeof(float) >= idx_panel_key_bytes((int) prompt_end) + idx_panel_query_bytes(nrows);
            if (screen) {
                att = w.proj + w.R * ld;
                scores = att + w.R * qd;
                k_panels = reinterpret_cast<uint32_t*>(scores + 32 * kb);
                q_panels = reinterpret_cast<float*>(k_panels + idx_panel_key_bytes((int) prompt_end) / sizeof(*k_panels));
                idx_panels(sc, (int) prompt_end, w.qf, nrows, k_panels, q_panels, stream_);
            } else {
                prompt_->prepare_idx_panels(sc, pos_end, w.qf, nrows, H, k_panels, q_panels, stream_);
            }
        }
        const int nr_panel = (nrows / 32) * 32;
        SdsaCache att_sc = sc;
        if (!use_q8 && m_.kv_host_vmm() && kb > 0) {
            const int64_t stage_kb = prompt_->kv_chunk_end() > 0 ? std::min(kb, prompt_->kv_chunk_end()) : kb;
            const int64_t pass_kb = prompt_->kv_pass_end() > 0 ? std::max(stage_kb, prompt_->kv_pass_end()) : stage_kb;
            if (uint8_t* stg = prompt_->stage_kv_begin(state, sc.kv, stage_kb, pass_kb, kv_row_bytes(sc.fmt), stream_)) {
                att_sc.kv = stg;
                att_sc.cs = (int64_t) kv_row_bytes(sc.fmt);
            }
        }
        const int limit = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(kb, 1)));
        const int pass = screen ? 32 : !use_q8 && nrows > limit ? sdsa_pass_rows(limit, stream_) : limit;
        // A prompt chunk's passes pick into w.sel side by side (it holds w.pass rows) and one attention takes the group: a
        // launch of one pass's rows (few of them deep into a long prompt) leaves most of the card idle.
        const bool kc_eligible = !screen && panel_ctx && prompt_->began() && nr_panel >= 32 && pos_end > g_.top_k &&
                                 pos_end <= INT32_MAX && H == 4 && g_.idx_dim == kIdxDim && w.scores == w.upd;
        const int kc_g = kc_eligible ? idx_kchunk_rows(w.pass, stream_) : 0;
        const int64_t k_chunk = kc_g >= 32 ? (((w.score_cap / kc_g) / 1024) * 1024) : 0;
        const int kc_n = k_chunk >= g_.top_k && (k_chunk % 128 == 0) ? (int) ((pos_end + k_chunk - 1) / k_chunk) : 0;
        const int kc_grps = kc_n > kIdxTopkMergeFan ? (kc_n + kIdxTopkMergeFan - 1) / kIdxTopkMergeFan : 0;
        const size_t kc_item = (size_t) g_.top_k * sizeof(uint64_t) + sizeof(int);
        const size_t kc_list = (((size_t) kc_g * kc_n * kc_item) + 255) & ~(size_t) 255;
        const size_t kc_gbytes = kc_grps ? ((((size_t) kc_g * kc_grps * kc_item) + 255) & ~(size_t) 255) : 0;
        const size_t kc_score_b = (size_t) w.score_cap * sizeof(float);
        const size_t kc_upd_b = (size_t) w.R * (size_t) g_.n_embd * sizeof(float);
        const bool kc_fit = kc_eligible && kc_g >= 32 && pass < kc_g && kc_n >= 2 &&
                            kc_upd_b >= kc_score_b + kc_list + kc_gbytes;
        if (!k_panels && kc_fit) {
            // Above ~699K keys, all k_panels plus q_panels exceed w.go (96 MiB). Keep q_panels and the first
            // <= 5 k_chunks in w.go, and spill the upper k_panels slice into the dead tail of w.upd past scores +
            // kc_scr so K-chunking stays active through 1M with zero extra VRAM.
            const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
            const size_t q_aligned = align256_b(idx_panel_query_bytes(nr_panel));
            const size_t go_bytes =
                (size_t) w.R * (size_t) std::max<int64_t>(g_.gdp.out_cols(), (int64_t) H * g_.idx_dim) * 4u;
            const int64_t split = std::min<int64_t>(kc_n - 1, 5) * k_chunk;
            const size_t lo_bytes = idx_panel_key_bytes((int) split);
            const size_t hi_off = align256_b(kc_score_b + kc_list + kc_gbytes);
            const size_t hi_bytes = idx_panel_key_bytes((int) (pos_end - split));
            const uintptr_t go0 = reinterpret_cast<uintptr_t>(w.go), go1 = go0 + go_bytes;
            const uintptr_t qf0 = reinterpret_cast<uintptr_t>(w.qf);
            const uintptr_t qf1 = qf0 + (size_t) nrows * (size_t) H * (size_t) g_.idx_dim * 4u;
            const bool disjoint = !(qf0 < go1 && qf1 > go0);
            auto* q_p = reinterpret_cast<float*>(w.go);
            auto* lo_p = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(w.go) + q_aligned);
            auto* hi_p = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(w.upd) + hi_off);
            if (disjoint && q_aligned + lo_bytes <= go_bytes && hi_off + hi_bytes <= kc_upd_b &&
                (((uintptr_t) q_p | (uintptr_t) lo_p | (uintptr_t) hi_p | (uintptr_t) w.qf) & 15u) == 0u) {
                idx_panels_split(sc, (int) split, (int) pos_end, w.qf, nr_panel, q_p, lo_p, hi_p, stream_);
                q_panels = q_p;
                k_panels = lo_p;
                k_panels_hi = hi_p;
                k_split = split;
            }
        }
        const bool use_kchunk = k_panels && q_panels && kc_fit;
        int start_row = row0;
        if (use_kchunk) {
            // Flip the loop over key chunks so one L2-resident 64 MiB score buffer serves kc_g aligned rows at a time,
            // removing unaligned fallback launches, cutting k_panels re-reads, and halving merge waves.
            const int kgroup = std::max(kc_g, (w.pass / kc_g) * kc_g);
            void* const kc_scr = reinterpret_cast<uint8_t*>(w.scores) + kc_score_b;
            for (int g0 = 0; g0 < nr_panel; g0 += kgroup) {
                const int gn = std::min(kgroup, nr_panel - g0);
                for (int r0 = g0; r0 < g0 + gn; r0 += kc_g) {
                    const int n = std::min(kc_g, g0 + gn - r0);
                    for (int kc = 0; kc < kc_n; ++kc) {
                        const int k0 = (int) ((int64_t) kc * k_chunk);
                        const int kcnt = (int) std::min<int64_t>(k_chunk, pos_end - k0);
                        const bool use_hi = k_panels_hi && k0 >= k_split;
                        idx_panel_scores_kchunk(q_panels + (size_t) r0 * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0,
                                                n, g_.top_k, use_hi ? k_panels_hi : k_panels, k0, kcnt, w.scores,
                                                k_chunk, stream_, use_hi ? (int) k_split : 0);
                        idx_topk_kchunk(w.scores, k_chunk, pos + r0, n, g_.top_k, (int) k_chunk, kc, kc_n, kc_scr,
                                        stream_);
                    }
                    idx_topk_kchunk_merge(pos + r0, n, g_.top_k, (int) k_chunk, kc_n,
                                          w.sel + (size_t) (r0 - g0) * g_.top_k, kc_scr, stream_);
                }
                prompt_->stage_kv_wait(stream_);
                sdsa_attend_rows(w.proj + (size_t) g0 * ld, ld, pos + g0, w.sel, gn, g_.n_head, g_.top_k, scale, att_sc,
                                 att + (size_t) g0 * qd, stream_);
            }
            if (k_panels_hi) { k_panels = nullptr; q_panels = nullptr; }   // tail rows fall back safely to idx_scores
            start_row = nr_panel;
        }
        const int group = use_q8 ? pass : std::max(pass, w.pass / pass * pass);
        for (int g0 = start_row; g0 < row0 + nrows; g0 += group) {
            const int gn = std::min(group, row0 + nrows - g0);
            for (int r0 = g0, n = 0; r0 < g0 + gn; r0 += n) {
                n = std::min(pass, g0 + gn - r0);
                int32_t* selected = w.sel + (size_t) (r0 - g0) * g_.top_k;
                if (screen) {
                    // Group complete panels inside one attention launch. A declined group
                    // falls back to one ordinary pass, which always fits the score buffer.
                    const int take = g0 + gn - r0 >= 128 ? 128 : n;
                    if (idx_panel_select(q_panels + (size_t) r0 * kIdxDim, w.qw + (size_t) r0 * H,
                                         pos + r0, k_panels, take, (int) (prompt_end - nrows + r0 + take),
                                         scores, (int) kb, selected, w.top_scr, stream_)) {
                        n = take;
                        continue;
                    }
                }
                const int lead = (k_panels && q_panels) ? std::min(n, (32 - (r0 & 31)) & 31) : n;
                const int p_off = r0 + lead;
                const int n_panel = (k_panels && q_panels && p_off < nr_panel)
                                        ? (std::min(n - lead, nr_panel - p_off) / 32) * 32
                                        : 0;
                if (n_panel > 0) {
                    if (lead > 0)
                        idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, lead, H, g_.top_k,
                                   sc, kb, scores, kb, stream_);
                    idx_panel_scores(q_panels + (size_t) p_off * g_.idx_dim, w.qw + (size_t) p_off * H, pos + p_off,
                                     n_panel, g_.top_k, k_panels, (int) pos_end, scores + (size_t) lead * kb, kb, stream_);
                    const int done = lead + n_panel;
                    if (done < n)
                        idx_scores(w.qf + (size_t) (r0 + done) * H * g_.idx_dim, w.qw + (size_t) (r0 + done) * H,
                                   pos + r0 + done, n - done, H, g_.top_k, sc, kb, scores + (size_t) done * kb, kb,
                                   stream_);
                } else {
                    idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, sc,
                               kb, scores, kb, stream_);
                }
                idx_topk(scores, kb, pos + r0, n, g_.top_k, kb, selected, w.top_scr, stream_);
                if (use_q8) window_attend(r0, n, sc, kb, nullptr);
            }
            if (!use_q8) {   // a prompt chunk: a block per row, no chunk scratch
                prompt_->stage_kv_wait(stream_);
                sdsa_attend_rows(w.proj + (size_t) g0 * ld, ld, pos + g0, w.sel, gn, g_.n_head, g_.top_k, scale, att_sc,
                                 att + (size_t) g0 * qd, stream_);
            }
        }
    };
    if (segs_.empty() || state == -1) {
        attend(c, 0, rows, keys);
    } else {
        // The graph key already includes the ordered sessions, widths and key buckets. Positions remain staged
        // device data, including each step of a batched MTP chain. Only the indexer tiles; attention stays whole.
        IdxSeg index[kBatchCap];
        int count = 0;
        int64_t most = 1;
        for (const Seg& sg : segs_) {
            index[count++] = {&seg_cache(sg, state), sg.row0, sg.rows, sg.keys};
            most = std::max(most, sg.keys);
        }
        idx_select_segs(w.qf, w.qw, pos, index, count, H, g_.top_k, w.scores, w.score_cap, w.sel, w.top_scr, stream_);
        const SdsaCache& c0 = seg_cache(segs_[0], state);
        window_attend(0, rows, c0, most, m_.batch().row_kv + (size_t) (state == kMtpState ? g_.sdsa_layers() : state) * kBatchCap);
    }
    mx8(w, s.out, rows_f32 ? att : nullptr, rows, out);
    adapt(w, {{At::Out, out}}, g_.n_embd, att, rows, w.ad_z);
    adapt(w, {{At::OutAfter, out}}, g_.n_embd, out, rows, w.ad_z);
}

// Copy SDSA mixer internals after the kernels finish. Residual dump filenames stay unchanged.
void Session::dump_sdsa_internals(Work& w, const BlockWeights& b, const SdsaCache& c, int rows) {
    const char* dir = native_dump_dir();
    if (!dir || rows != 1 || !segs_.empty()) return;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return;
    int32_t pos0 = 0;
    if (!w.io || cudaMemcpy(&pos0, w.io + w.R, sizeof pos0, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    if (pos0 < 0) return;

    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim;
    const int64_t qkv_n = b.sdsa.qkv.rows;
    const int64_t kwr = b.sdsa.idx_kw.rows;
    const int iq_n = g_.idx_heads * g_.idx_dim;
    const int layer = b.b.layer;

    auto write_named = [&](const char* tag, const char* ext, const void* data, std::size_t nbytes, std::size_t expected) {
        char name[128];
        std::snprintf(name, sizeof name, "t%d_sdsa%d_%s.%s", (int) pos0, layer, tag, ext);
        native_dump_write(dir, name, data, nbytes, expected);
    };
    auto dump_f32 = [&](const char* tag, const float* src, std::size_t n) {
        if (!src || n == 0) return;
        std::vector<float> host(n);
        if (cudaMemcpy(host.data(), src, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
        write_named(tag, "f32", host.data(), n * sizeof(float), n * sizeof(float));
    };

    dump_f32("xa", w.xa, (std::size_t) E);
    if (w.proj && qkv_n > 0) {
        std::vector<float> qkv((std::size_t) qkv_n);
        if (cudaMemcpy(qkv.data(), w.proj, qkv.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
            write_named("qkv", "f32", qkv.data(), qkv.size() * sizeof(float), qkv.size() * sizeof(float));
            if (qkv_n == qd + 2 * (int64_t) g_.head_dim) {
                write_named("q", "f32", qkv.data(), (std::size_t) qd * sizeof(float), (std::size_t) qd * sizeof(float));
                write_named("k", "f32", qkv.data() + qd, (std::size_t) g_.head_dim * sizeof(float),
                            (std::size_t) g_.head_dim * sizeof(float));
                write_named("v", "f32", qkv.data() + qd + g_.head_dim, (std::size_t) g_.head_dim * sizeof(float),
                            (std::size_t) g_.head_dim * sizeof(float));
            }
        }
    }
    dump_f32("xln", w.xln, (std::size_t) E);
    dump_f32("iq", w.iq, (std::size_t) iq_n);
    dump_f32("kw", w.kw, kwr > 0 ? (std::size_t) kwr : 0);
    dump_f32("qf", w.qf, (std::size_t) iq_n);
    dump_f32("qw", w.qw, g_.idx_heads > 0 ? (std::size_t) g_.idx_heads : 0);
    dump_f32("att", w.att, (std::size_t) qd);
    dump_f32("upd", w.upd, (std::size_t) E);

    if (c.kv && pos0 < backed_) {
        const char* kv_ext = native_dump_kv_suffix((int) c.fmt);
        const std::size_t kv_bytes = kv_row_bytes(c.fmt);
        std::vector<std::uint8_t> kv(kv_bytes);
        const std::uint8_t* src = c.kv + (int64_t) pos0 * kv_stride(c);
        if (kv_ext && cudaMemcpy(kv.data(), src, kv_bytes, cudaMemcpyDeviceToHost) == cudaSuccess)
            write_named("kv", kv_ext, kv.data(), kv_bytes, kv_bytes);
    }
    if (c.idx && pos0 < backed_) {
        std::vector<std::uint8_t> idx(kIdxRowBytes);
        const std::uint8_t* src = c.idx + (int64_t) pos0 * idx_stride(c);
        if (cudaMemcpy(idx.data(), src, idx.size(), cudaMemcpyDeviceToHost) == cudaSuccess)
            write_named("idx", "fp8", idx.data(), idx.size(), idx.size());
    }
    if (g_.top_k > 0) {
        std::vector<int32_t> sel((std::size_t) g_.top_k);
        bool have_sel = false;
        if ((int64_t) pos0 + 1 <= g_.top_k) {
            // idx_topk returns without writing w.sel; attention reads keys 0..pos.
            have_sel = native_dump_dense_sel(sel.data(), g_.top_k, (int) pos0);
        } else if (w.sel &&
                   cudaMemcpy(sel.data(), w.sel, sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
            have_sel = true;
        }
        if (have_sel)
            write_named("sel", "i32", sel.data(), sel.size() * sizeof(int32_t), sel.size() * sizeof(int32_t));
    }
}

bool Session::ensure_dump_moe_bufs(int pairs, int n_ff, int n_latent) {
    if (pairs <= 0 || n_ff <= 0 || n_latent <= 0) return false;
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, n_latent, n_ff);
    bk::native_expert_gateless(L, g_.clamp);
    const size_t scr = bk::native_expert_scratch_bytes(L, pairs);
    const size_t out = (size_t) pairs * (size_t) n_latent * sizeof(float);
    if (dump_moe_scr_ && dump_moe_out_ && dump_moe_scr_bytes_ == scr && dump_moe_out_bytes_ == out) return true;
    if (dump_moe_scr_) cudaFree(dump_moe_scr_);
    if (dump_moe_out_) cudaFree(dump_moe_out_);
    dump_moe_scr_ = nullptr;
    dump_moe_out_ = nullptr;
    dump_moe_scr_bytes_ = 0;
    dump_moe_out_bytes_ = 0;
    void* out_ptr = nullptr;
    if (cudaMalloc(&dump_moe_scr_, scr) != cudaSuccess) {
        dump_moe_scr_ = nullptr;
        return false;
    }
    if (cudaMalloc(&out_ptr, out) != cudaSuccess) {
        cudaFree(dump_moe_scr_);
        dump_moe_scr_ = nullptr;
        dump_moe_out_ = nullptr;
        return false;
    }
    dump_moe_out_ = static_cast<float*>(out_ptr);
    dump_moe_scr_bytes_ = scr;
    dump_moe_out_bytes_ = out;
    return true;
}

// Copy MoE internals after the shared FFN and the routed join, before residual write-back.
// Residual t{pos}_moe{layer}.f32 and t{pos}_ids{layer}.i32 stay on the existing contract.
void Session::dump_moe_internals(Work& w, const BlockWeights& b, int rows) {
    const char* dir = native_dump_dir();
    if (!dir || rows != 1 || !segs_.empty() || b.moe.layer < 0) return;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return;
    if (side_ && cudaStreamSynchronize(side_) != cudaSuccess) return;
    int32_t pos0 = 0;
    if (!w.io || cudaMemcpy(&pos0, w.io + w.R, sizeof pos0, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    if (pos0 < 0) return;

    const int E = g_.n_embd;
    const int layer = b.b.layer;
    const int n_expert = g_.n_expert;
    const int n_used = g_.n_used;
    const int n_latent = g_.n_latent;
    const int n_ff = g_.n_ff_exp;
    const int64_t ffh_n = b.moe.sh_up.rows > 0 ? b.moe.sh_up.rows : (int64_t) g_.n_ff_exp;

    auto write_named = [&](const char* tag, const void* data, std::size_t nbytes, std::size_t expected) {
        char name[128];
        std::snprintf(name, sizeof name, "t%d_moe%d_%s.f32", (int) pos0, layer, tag);
        native_dump_write(dir, name, data, nbytes, expected);
    };
    auto dump_f32 = [&](const char* tag, const float* src, std::size_t n) {
        if (!src || n == 0) return;
        std::vector<float> host(n);
        if (cudaMemcpy(host.data(), src, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
        write_named(tag, host.data(), n * sizeof(float), n * sizeof(float));
    };

    dump_f32("xr", w.xr, (std::size_t) E);
    dump_f32("rlog", w.rlog, n_expert > 0 ? (std::size_t) n_expert : 0);
    dump_f32("rw", w.rw, n_used > 0 ? (std::size_t) n_used : 0);
    dump_f32("lat", w.lat, n_latent > 0 ? (std::size_t) n_latent : 0);
    dump_f32("ex", w.ex_rows, (n_used > 0 && n_latent > 0) ? (std::size_t) n_used * (std::size_t) n_latent : 0);
    dump_f32("latn", w.latn, n_latent > 0 ? (std::size_t) n_latent : 0);
    dump_f32("routed", w.routed, (std::size_t) E);
    dump_f32("xf", w.xf, (std::size_t) E);
    dump_f32("ffh", w.ffh, ffh_n > 0 ? (std::size_t) ffh_n : 0);
    dump_f32("sh", w.upd, (std::size_t) E);

    // Expert internals. Skip rather than write zeros when the serial plan is missing or cannot cover every slot.
    // Do not consult off_card(): that flag is the doorbell/handoff, and stays true even when every expert is in VRAM.
    if (n_used <= 0 || n_latent <= 0 || n_ff <= 0 || n_latent % 32 != 0 || n_ff % 32 != 0) return;
    const bool fp32_act = native_expert_act_fmt(m_.pack().native_mode) == kExpertActFp32;
    if (!w.ex_scr || !w.ex_dst || !w.ex_rows || !w.ex_ptr || !w.ex_start || !w.ex_ng || !w.ex_tok) return;
    if (!fp32_act && !w.exq) return;
    if (fp32_act && !w.lat) return;

    const int pairs = rows * n_used;
    int32_t n_groups = 0;
    if (cudaMemcpy(&n_groups, w.ex_ng, sizeof n_groups, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    if (n_groups < 0 || n_groups > pairs) return;
    int32_t n_entries = 0;
    if (cudaMemcpy(&n_entries, w.ex_start + n_groups, sizeof n_entries, cudaMemcpyDeviceToHost) != cudaSuccess) return;
    if (n_entries <= 0 || n_entries > pairs) return;

    std::vector<int32_t> dst((std::size_t) n_entries);
    if (cudaMemcpy(dst.data(), w.ex_dst, dst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    if (!native_dump_plan_covers_slots(dst.data(), n_entries, n_used)) return;

    const size_t f = (size_t) pairs * (size_t) n_ff * sizeof(float);
    const size_t fa = (f + 255) & ~(size_t) 255;

    if (fp32_act) {
        // Native official decode keeps the GEMM inputs in FP32. Dump those values under the existing names.
        dump_f32("latq", w.lat, (std::size_t) n_latent);
        std::vector<float> w1_ent((std::size_t) n_entries * (std::size_t) n_ff);
        std::vector<float> act_ent((std::size_t) n_entries * (std::size_t) n_ff);
        std::vector<float> w1((std::size_t) n_used * (std::size_t) n_ff);
        std::vector<float> act((std::size_t) n_used * (std::size_t) n_ff);
        const float* w1_dev = reinterpret_cast<const float*>(static_cast<const uint8_t*>(w.ex_scr) + 2 * fa);
        const float* act_dev = static_cast<const float*>(w.ex_scr);
        if (cudaMemcpy(w1_ent.data(), w1_dev, w1_ent.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
        if (cudaMemcpy(act_ent.data(), act_dev, act_ent.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return;
        if (!native_dump_scatter_slots(w1_ent.data(), dst.data(), n_entries, n_used, n_ff, w1.data())) return;
        if (!native_dump_scatter_slots(act_ent.data(), dst.data(), n_entries, n_used, n_ff, act.data())) return;
        write_named("w1", w1.data(), w1.size() * sizeof(float), w1.size() * sizeof(float));
        write_named("act", act.data(), act.size() * sizeof(float), act.size() * sizeof(float));
        write_named("actq", act.data(), act.size() * sizeof(float), act.size() * sizeof(float));
        dump_f32("w2", w.ex_rows, (std::size_t) n_used * (std::size_t) n_latent);
        return;
    }

    const size_t lat_q8 = (size_t) (n_latent / 32) * kNativeDumpQ8BlockBytes;
    const size_t hq_bytes = (size_t) n_entries * (size_t) (n_ff / 32) * kNativeDumpQ8BlockBytes;
    const uint8_t* hq_dev = static_cast<const uint8_t*>(w.ex_scr) + 3 * fa;

    std::vector<std::uint8_t> latq_raw(lat_q8);
    if (cudaMemcpy(latq_raw.data(), w.exq, lat_q8, cudaMemcpyDeviceToHost) == cudaSuccess) {
        std::vector<float> latq((std::size_t) n_latent);
        if (native_dump_decode_q8_1(latq_raw.data(), lat_q8, latq.data(), latq.size()))
            write_named("latq", latq.data(), latq.size() * sizeof(float), latq.size() * sizeof(float));
    }

    std::vector<std::uint8_t> hq_raw(hq_bytes);
    if (cudaMemcpy(hq_raw.data(), hq_dev, hq_bytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
        std::vector<float> actq_ent((std::size_t) n_entries * (std::size_t) n_ff);
        std::vector<float> actq((std::size_t) n_used * (std::size_t) n_ff);
        if (native_dump_decode_q8_1(hq_raw.data(), hq_bytes, actq_ent.data(), actq_ent.size()) &&
            native_dump_scatter_slots(actq_ent.data(), dst.data(), n_entries, n_used, n_ff, actq.data()))
            write_named("actq", actq.data(), actq.size() * sizeof(float), actq.size() * sizeof(float));
    }

    dump_f32("w2", w.ex_rows, (std::size_t) n_used * (std::size_t) n_latent);

    if (!ensure_dump_moe_bufs(pairs, n_ff, n_latent)) return;
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, n_latent, n_ff);
    bk::native_expert_gateless(L, g_.clamp);
    L.colmajor_down = m_.tier() && m_.tier()->fmt(b.moe.layer).sparse_down;
    L.down_sectors = m_.tier() && m_.tier()->fmt(b.moe.layer).down_sectors;
    const bool fused_prev = bk::native_grouped_set_relu2_fused(false);
    try {
        bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, n_expert), pairs,
                                  w.exq, dump_moe_scr_, dump_moe_out_, stream_);
    } catch (...) {
        bk::native_grouped_set_relu2_fused(fused_prev);
        throw;
    }
    bk::native_grouped_set_relu2_fused(fused_prev);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return;

    const int half = n_ff / 2;
    std::vector<float> gate((std::size_t) pairs * (std::size_t) half);
    std::vector<float> up((std::size_t) pairs * (std::size_t) half);
    const float* gate_dev = static_cast<const float*>(dump_moe_scr_);
    const float* up_dev = reinterpret_cast<const float*>(static_cast<const uint8_t*>(dump_moe_scr_) + fa);
    if (cudaMemcpy(gate.data(), gate_dev, gate.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    if (cudaMemcpy(up.data(), up_dev, up.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;

    std::vector<float> w1_ent((std::size_t) n_entries * (std::size_t) n_ff);
    std::vector<float> w1((std::size_t) n_used * (std::size_t) n_ff);
    std::vector<float> act((std::size_t) n_used * (std::size_t) n_ff);
    if (!native_dump_gateless_w1(gate.data(), up.data(), n_entries, n_ff, w1_ent.data())) return;
    if (!native_dump_scatter_slots(w1_ent.data(), dst.data(), n_entries, n_used, n_ff, w1.data())) return;
    native_dump_relu2(w1.data(), act.data(), act.size(), g_.clamp > 0.f ? g_.clamp : 16.f);
    write_named("w1", w1.data(), w1.size() * sizeof(float), w1.size() * sizeof(float));
    write_named("act", act.data(), act.size() * sizeof(float), act.size() * sizeof(float));
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the tier's table (and those off it through the doorbell, `ring`), their weighted sum's norm and the projection
// back. moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out) {
    moe_start(w, mw, x, rows, ring);
    moe_finish(w, mw, rows, ring, out);
}

// A prompt chunk's routed experts of layer scan_fork_: forked to side_ from the start of gdp_scan_prompt and joined
// before gdp.out (keeping w.upd aliased).
void Session::experts_beside(Work& w, int rows) {
    cudaEventRecord(fork_ev_, stream_);
    cudaStreamWaitEvent(side_, fork_ev_, 0);
    join_pending_ = true;
    prompt_->experts(scan_fork_, nullptr, w.ids, rows, w.ex_rows, side_, true);
    cudaEventRecord(join_ev_, side_);
    scan_fork_ = -1;
}

void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, bool beside) {
    const int E = g_.n_embd, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    if (w.prompt_rows(rows)) {   // a prompt chunk: the products on the tensor cores, every expert on the card or staged
        const auto* x_hi = reinterpret_cast<const uint16_t*>(x);
        prompt_->route(x_hi, x_hi + (size_t) rows * E, rows, mw.router.w, mw.bias, ra, mw.lat_down.w, w.rlog, w.ids, w.rw,
                       w.lat, stream_);
        adapt(w, {{At::LatDown, w.lat}}, g_.n_latent, x, rows, w.ad_zr, adapter::Num::BF16);
        if (prompt_->timing && bk::cpu::exl3_supported(g_.ex_gu_type)) prompt_->mark(PrefillStage::Route);
        if (beside) {   // quantize after adapt(At::LatDown) before gdp_input reuses w.proj (which holds w.lat)
            prompt_->quantize_latent(w.lat, rows, stream_);
            scan_fork_ = mw.layer;
        } else {
            prompt_->experts(mw.layer, w.lat, w.ids, rows, w.ex_rows, stream_);
        }
    } else {
        const int32_t* ids = moe_route(w, mw, x, rows, ring);
        decode_own(w, mw, rows, ids);
    }
}

// `warm`: the next block's first matrix, pulled into L2 while the merge waits on the host.
void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    if (w.prompt_rows(rows)) prompt_->cpu_merge(w.ex_rows, stream_);   // the pool's rows of a routed read
    if (!w.prompt_rows(rows) && ring && m_.experts()->off_card()) {
        const void* warm_p = warm ? (warm->is_exl3() ? warm->exl3[0].trellis : warm->w) : nullptr;
        const size_t warm_bytes = !warm_p ? 0
            : (warm->is_exl3()
                   ? (size_t) warm->K * (size_t) std::min<int64_t>(warm->rows, warm->exl3[0].n_out) *
                         (size_t) (warm->exl3[0].type - 160) / 16
                   : (size_t) warm->rows * (size_t) (warm->K / 128) * 132);
        m_.experts()->merge(mw.layer, rows, w.ex_rows, stream_, warm_p, warm_bytes);
        // When moe_merge is elided on all-resident single-card main layers, keep latent_combine plain across the join.
        if (mw.layer < g_.n_moe && m_.experts()->all_on_card() && !m_.experts()->peer() && bk::pdl_state().on)
            bk::pdl_state().plain = 1;
    } else if (!w.prompt_rows(rows) && m_.experts()->off_card() && m_.experts()->peer())
        m_.experts()->merge_peer(mw.layer, rows, w.ids, w.ex_rows, stream_);
    const bool timed = w.prompt_rows(rows) && prompt_->timing && bk::cpu::exl3_supported(g_.ex_gu_type);
    if (timed) prompt_->mark(PrefillStage::Experts);
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    if (timed) prompt_->mark(PrefillStage::Combine);
    bf16(w, mw.lat_up.w, E, LT, w.latn, rows, out, E);
    adapt(w, {{At::LatUp, out}}, E, w.latn, rows, w.ad_zr);
    adapt(w, {{At::LatUpAfter, out}}, E, out, rows, w.ad_zr);
}

// A window's routed experts: the router, the latent projection and what leaves the card (the doorbell), then the card's own
// experts from the tier's table. Those off the card are rung through the doorbell (merged by moe_finish); without `ring` (the
// drafter's: a draft only has to be likely, and the window verifies it) those in RAM add nothing and a second card's still come
// (its doorbell visit costs no CPU pool).
const int32_t* Session::moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    int32_t* ids = off ? ex.choices(mw.layer, rows) : w.ids;
    if (!w.prompt_rows(rows) && bk::router_select_latent_rows(rows) && k == 10 && LT == 768 && E == 3072 &&
        g_.n_expert == 512 && !(reinterpret_cast<uintptr_t>(x) & 7u) && !(reinterpret_cast<uintptr_t>(mw.lat_down.w) & 3u)) {
        if (ring && rows <= 4 && m_.slots() == 1 && m_.batch_rows() == 0 && !(reinterpret_cast<uintptr_t>(x) & 15u) &&
            !(reinterpret_cast<uintptr_t>(mw.router.w) & 7u))
            bk::router_logits_3072(x, mw.router.w, rows, w.rlog, stream_);
        else
            bk::router_logits_bf16(x, mw.router.w, rows, ra, w.rlog, stream_);
        bk::router_select_latent(w.rlog, mw.bias, rows, ra.weight_scale, ids, w.rw, x, mw.lat_down.w, w.lat, stream_);
    } else {
        bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, ids, w.rw, stream_);
        bf16(w, mw.lat_down.w, LT, E, x, rows, w.lat, LT);
    }
    adapt(w, {{At::LatDown, w.lat}}, LT, x, rows, w.ad_zr);
    if (ring) ex.peer_send(mw.layer, rows, w.lat, ids, stream_);   // the second card starts before the card's own experts
    if (off) ex.ring(mw.layer, rows, w.lat, stream_);
    else if (ex.off_card()) {   // the cards' alone: a second card's pairs through the doorbell, the RAM tier's left out
        cudaMemsetAsync(w.ex_rows, 0, (size_t) rows * k * LT * 4, stream_);
        if (ex.peer()) ex.ring_peer(mw.layer, rows, w.lat, ids, stream_);
    }
    return ids;
}

void Session::report_decode(const char* kind, int64_t pos, int rows) {
    if (!decode_pairs_ || (!decode_trace_ && decode_reported_)) return;
    basalt::log::info("basalt", "EXL3 core decode kernel=v8_k6_2word mode=%s kind=%s run=%s pos=%lld rows=%d projection_pairs=%d",
                      decode_mode_.swizzle ? "both" : "short", kind, decode_run_, (long long) pos, rows, decode_pairs_);
    decode_reported_ = true;
}

void Session::decode_own(Work& w, const MoeWeights& mw, int rows, const int32_t* ids) {
    const int LT = g_.n_latent, k = g_.n_used;
    TierExperts& ex = *m_.experts();
    if (const auto* descs = m_.exl3_descs(mw.layer)) {
        const int pairs = rows * k;
        bk::moe_plan(ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
        if (bk::exl3_expert_grouped_gateless_v8_dev(
            LT, g_.n_ff_exp, descs, ids, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok,
            std::min(pairs, g_.n_expert), pairs, w.lat, w.ex_scr, w.ex_rows, stream_, 0, g_.clamp,
            decode_mode_, m_.decode_uniform())) ++decode_pairs_;
        return;
    }
    bk::NativeExpertLayout L = expert_layout_for(g_);
    const bool f32 = bk::cpu::exl3_supported(L.gu_type);
    const void* acts = w.lat;
    if (!f32) {
        if (rows <= kSoloRows && k == 10 && g_.n_expert == 512 && LT == 768) {
            moe_plan_q8(ids, rows, ex.tab(mw.layer), w.lat, w.exq, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
        } else {
            bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);   // the card's own: after the doorbell, which the CPU waits on
            bk::moe_plan(ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
        }
        acts = w.exq;
        L.colmajor_down = m_.tier() && m_.tier()->fmt(mw.layer).sparse_down;
        L.down_sectors = m_.tier() && m_.tier()->fmt(mw.layer).down_sectors;
    } else {
        bk::moe_plan(ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
    }
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs, acts,
                              w.ex_scr, w.ex_rows, stream_);
}

// A window's squared ReLU in place, its q8_1 codes in w.xq for the product after it.
void Session::glu(Work& w, float* h, int64_t n) {
    relu2_q8_1(h, h, w.xq, n, g_.clamp, stream_);
}

void Session::window_mlp(Work& w, const Mx8& up, const Mx8& down, int rows, bool xq) {
    if (up.bf16 || down.bf16) {
        mx8(w, up, w.xf, rows, w.ffh);
        adapt(w, {{At::Up, w.ffh}}, up.rows, w.xf, rows, w.ad_z);
        relu2(w.ffh, w.ffh, (int64_t) rows * up.rows, g_.clamp, stream_);
        mx8(w, down, w.ffh, rows, w.upd);
        adapt(w, {{At::Down, w.upd}}, down.rows, w.ffh, rows, w.ad_z);
        return;
    }
    const bool apart = touched(w, At::Up) || touched(w, At::Down);   // the fused call shows no hidden row
    if (!apart && !up.paired && !up.is_exl3() && !down.is_exl3() && !up.bf16 && !down.bf16 &&
        rows <= 16 && up.K % 128 == 0 && up.rows % 16 == 0) {
        if (!xq) bk::native_quantize_q8_1(w.xf, w.xq, (int) up.K, rows, stream_);
        bk::native_mxfp8_mmvq_relu2_q8_1(up.w, w.xq, w.ffh, (int) up.K, (int) up.rows, rows, g_.clamp, stream_);
        if (down.paired) bk::native_mxfp8_paired_mmvq(down.w, w.ffh, w.upd, (int) down.K, rows, stream_);
        else bk::native_mxfp8_mmvq(down.w, w.ffh, w.upd, (int) down.K, (int) down.rows, rows, stream_);
        return;
    }
    mx8(w, up, xq && !up.bf16 && !up.is_exl3() ? nullptr : w.xf, rows, w.ffh);
    adapt(w, {{At::Up, w.ffh}}, up.rows, w.xf, rows, w.ad_z);
    if (down.is_exl3()) relu2(w.ffh, w.ffh, (int64_t) rows * up.rows, g_.clamp, stream_);
    else glu(w, w.ffh, (int64_t) rows * up.rows);
    mx8(w, down, down.is_exl3() ? w.ffh : nullptr, rows, w.upd);
    adapt(w, {{At::Down, w.upd}}, down.rows, w.ffh, rows, w.ad_z);
}

void Session::adapted_mlp(Work& w, const Mx8& up, const Mx8& down, int rows) {
    void* planes = prompt_->hidden_planes();
    for (int t0 = 0; t0 < rows; t0 += kAdaptedRows) {
        const int n = std::min(kAdaptedRows, rows - t0);
        const float* x = w.xf + (size_t) t0 * up.K;
        float* y = w.upd + (size_t) t0 * down.rows;
        prompt_->mx8(up, x, n, w.ffh, stream_, planes);
        adapt(w, {{At::Up, w.ffh}}, up.rows, x, n, w.ad_z);
        relu2(w.ffh, w.ffh, (int64_t) n * up.rows, g_.clamp, stream_);
        prompt_->mx8(down, w.ffh, n, y, stream_, planes);
        adapt(w, {{At::Down, y}}, down.rows, w.ffh, n, w.ad_z);
    }
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into the session's tap for a window or w.hn for a prompt, the head over the last `head` rows into the logits. A
// sublayer's write into the streams waits for the next reads, and goes with them in one stream_step; a window's reads
// for a product also leave their q8_1 codes in w.xq.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, int only_block, int vhead,
                   int64_t prompt_end, const std::function<void(size_t)>& progress) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    scan_fork_ = -1;
    join_pending_ = false;
    void* xq = w.prompt_rows(rows) ? nullptr : w.xq;   // a window's, a batch window's too (w.xq holds its rows)
    const bool fork = !w.prompt_rows(rows);
    struct Write {
        const float *u = nullptr, *u2 = nullptr, *write = nullptr, *retain = nullptr;
    } pend;
    const auto step = [&](StreamRead a, StreamRead b, int n) {
        const StreamRead rd[2] = {a, b};
        stream_step(w.streams, pend.u, pend.u2, pend.write, pend.retain, g_.max_forget, rd, n, eps, rows, E, stream_);
        pend = {};
    };
    // Both dense and shared MLPs consume the read in its product's activation format.
    const auto ffn = [&](const BlockWeights& b, const Mx8& up, const Mx8& down, auto&& mid) {
        if (up.bf16 || down.bf16) {
            step({b.ffn.read, b.ffn_norm, w.xf, nullptr}, {}, 1);
            mid();
            window_mlp(w, up, down, rows, false);
        } else if (xq) {
            step({b.ffn.read, b.ffn_norm, w.xf, up.is_exl3() ? nullptr : xq}, {}, 1);
            window_mlp(w, up, down, rows, true);
        } else if (touched(w, At::Up) || touched(w, At::Down)) {
            step({b.ffn.read, b.ffn_norm, w.xf}, {}, 1);
            mid();
            adapted_mlp(w, up, down, rows);
        } else if (up.is_exl3() || down.is_exl3()) {
            step({b.ffn.read, b.ffn_norm, w.xf, nullptr}, {}, 1);
            mid();
            prompt_->mlp(up, down, rows, w.upd, stream_);
        } else {
            if (m_.pack().native_mode)
                throw std::runtime_error("mistral5 native official prompt MLP stays on restored BF16 projections");
            step({b.ffn.read, b.ffn_norm, nullptr, nullptr, prompt_->input_planes()}, {}, 1);
            mid();
            prompt_->mlp(up, down, rows, w.upd, stream_);
        }
        adapt(w, {{At::DownAfter, w.upd}}, E, w.upd, rows, w.ad_z);
    };
    const auto& blocks = m_.blocks();
    // The residual after a layer whose adapters steer it: the pending write goes in first.
    const auto steer = [&](size_t bi) {
        if (!touched(w, At::Stream) || (bi + 1 < blocks.size() && blocks[bi + 1].b.kind == Kind::Mlp)) return;
        step({}, {}, 0);
        adapt(w, {{At::Stream, w.streams}}, E, w.streams, rows, w.ad_z);
    };
    struct Layer {
        int& at;
        ~Layer() { at = -1; }   // the drafter's block runs the same functions and takes no steps
    } in_layer{layer_};
    const size_t first = only_block < 0 ? 0 : (size_t) only_block;
    const size_t end = only_block < 0 ? blocks.size() : first + 1;
    const bool timed = !window && w.prompt_rows(rows) && prompt_->timing;
    const char* dump_dir = std::getenv("KESTREL_NATIVE_DUMP");
    const auto dump_streams = [&](const char* tag, int layer) {
        if (!dump_dir || !window || rows != 1 || !segs_.empty()) return;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return;
        std::vector<float> host((size_t) rows * kStreams * E);
        if (cudaMemcpy(host.data(), w.streams, host.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return;
        int32_t pos0 = 0;
        cudaMemcpy(&pos0, w.io + w.R, 4, cudaMemcpyDeviceToHost);
        char path[768];
        std::snprintf(path, sizeof path, "%s/t%d_%s%d.f32", dump_dir, (int) pos0, tag, layer);
        if (std::FILE* f = std::fopen(path, "wb")) {
            std::fwrite(host.data(), 4, host.size(), f);
            std::fclose(f);
        }
    };
    if (dump_dir && window && rows == 1) dump_streams("emb", 0);
    for (size_t bi = first; bi < end; ++bi) {
        if (progress) progress(bi);
        const BlockWeights& b = blocks[bi];
        if (m_.adapters()) layer_ = b.b.mixer;
        if (b.b.kind == Kind::Mlp) {
            ffn(b, b.up, b.down, [] {});
            pend = {w.upd, nullptr, b.ffn.write, b.ffn.retain};
            if (dump_dir) {
                step({}, {}, 0);
                dump_streams("mlp", b.b.layer);
            }
            steer(bi);
            if (timed) prompt_->mark(PrefillStage::Finish);
            continue;
        }
        // After sparse attention the card's experts can finish before the shared MLP. Collect
        // and project the routed rows on their own stream while the mixer writes its update.
        const bool overlap = fork && b.moe.layer >= 0 && b.b.kind == Kind::Sdsa;
        const auto finish = [&] {
            Mx8 warm;
            if (bi + 1 < blocks.size()) {
                const BlockWeights& next = blocks[bi + 1];
                warm = next.b.kind == Kind::Gdp ? next.gdp.in : next.b.kind == Kind::Mlp ? next.up : next.sdsa.qkv;
                if (overlap) warm.rows /= 4;   // leave bandwidth for the shared MLP
            }
            moe_finish(w, b.moe, rows, true, w.routed, &warm);
        };
        const bool attn_exl3 = b.b.kind == Kind::Gdp ? b.gdp.in.is_exl3() : b.sdsa.qkv.is_exl3();
        StreamRead attn{b.attn.read, b.attn_norm, w.xa, attn_exl3 ? nullptr : xq};
        if (!fork && b.b.kind == Kind::Gdp && !b.gdp.in.bf16) {
            if (b.gdp.in.is_exl3()) {
                attn.out_q = nullptr;
            } else {
                // Both projections read after the routed branch has used the prompt's own input planes.
                // The BF16 rows and the MXFP8 planes (33 bytes per 32 values) fit in the FP32 rows.
                attn.out = nullptr;
                attn.out_bf16 = reinterpret_cast<uint16_t*>(w.xa);
                attn.out_mx = attn.out_bf16 + (size_t) rows * E;
            }
        }
        // Keep synchronous when At::Up/At::Down adapters run or on EXL3 experts (which read FP32 lat synchronously).
        const bool scan_beside = !fork && !b.moe.sh_up.bf16 && b.b.kind == Kind::Gdp && prompt_->own_scan_bufs() &&
                                 !bk::cpu::exl3_supported(g_.ex_gu_type) &&
                                 !touched(w, At::Up) && !touched(w, At::Down);
        if (b.moe.layer >= 0) {
            StreamRead routed_rd{b.moe.read, b.moe.norm, w.xr, nullptr};
            if (!fork) {
                // Pack BF16 hi + lo directly into w.xr (two BF16 planes fit the FP32 row), skipping f32_to_bf16 + bf16_lo.
                routed_rd.out = nullptr;
                routed_rd.out_bf16 = reinterpret_cast<uint16_t*>(w.xr);
                routed_rd.out_bf16_lo = routed_rd.out_bf16 + (size_t) rows * E;
            }
            step(routed_rd, attn, 2);
            if (fork) {
                const bool route_first = !m_.experts()->all_on_card();
                // When any expert is off the card, the router, the latent projection and what leaves the card go first,
                // on this stream: the mixer's first product fills every SM for a while, and a kernel forked behind it waits
                // for that. The route ends with the doorbell when experts are off the card, otherwise with the latent
                // projection, a kernel that calls pdl_wait before it reads or writes anything; the product's own pdl_wait
                // therefore still covers everything before it. When every expert is on the card there is no hand-off to
                // start early, so the whole routed branch runs beside the mixer instead of delaying it.
                const int32_t* ids = route_first ? moe_route(w, b.moe, w.xr, rows, true) : nullptr;
                cudaEventRecord(fork_ev_, stream_);
                cudaStreamWaitEvent(side_, fork_ev_, 0);
                std::swap(stream_, side_);
                {
                    const bk::PdlScope pdl(true, true);
                    if (route_first) decode_own(w, b.moe, rows, ids);
                    else moe_start(w, b.moe, w.xr, rows, true);
                    if (overlap) finish();
                }
                std::swap(stream_, side_);
                cudaEventRecord(join_ev_, side_);
            } else if (scan_beside) {
                moe_start(w, b.moe, w.xr, rows, true, true);
            } else {
                moe(w, b.moe, w.xr, rows, true, w.routed);   // release the expert rows for the mixer
            }
            if (timed) prompt_->mark(PrefillStage::Experts);
        } else {
            step(attn, {}, 1);
        }
        if (b.b.kind == Kind::Gdp) gdp(w, b, rows, window, xq != nullptr);
        else {
            sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd, xq != nullptr, b.state, prompt_end);
            if (dump_dir && window && rows == 1 && segs_.empty())
                dump_sdsa_internals(w, b, caches_[(size_t) b.state], rows);
        }
        pend = {w.upd, nullptr, b.attn.write, b.attn.retain};
        if (timed) prompt_->mark(PrefillStage::Attention);
        if (dump_dir) {
            step({}, {}, 0);
            dump_streams(b.b.kind == Kind::Gdp ? "gdp" : "sdsa", b.b.layer);
        }
        if (b.moe.layer < 0) {
            steer(bi);
            if (timed) prompt_->mark(PrefillStage::Finish);
            continue;
        }
        // In the prompt path, moe_finish uses act_ (w.upd), which is dead after the ffn step consumes the mixer update.
        ffn(b, b.moe.sh_up, b.moe.sh_down, [&] {
            if (scan_beside) finish();
        });
        if (fork) {
            cudaStreamWaitEvent(stream_, join_ev_, 0);
            if (overlap) bk::pdl_state().plain = 1;   // the next residual reads both streams
            else finish();
        }
        pend = {w.upd, w.routed, b.ffn.write, b.ffn.retain};
        if (dump_dir) {
            if (window && rows == 1 && segs_.empty()) dump_moe_internals(w, b, rows);
            step({}, {}, 0);
            dump_streams("moe", b.b.layer);
            if (window && rows == 1 && segs_.empty() && cudaStreamSynchronize(stream_) == cudaSuccess &&
                cudaStreamSynchronize(side_) == cudaSuccess) {
                int32_t ids[16];
                const int k = std::min(g_.n_used, 16);
                const int32_t* src = w.ids;
                if (m_.experts()->off_card()) {
                    if (const int32_t* ch = m_.experts()->choices(b.moe.layer, rows)) src = ch;
                }
                if (cudaMemcpy(ids, src, (size_t) k * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
                    int32_t pos0 = 0;
                    cudaMemcpy(&pos0, w.io + w.R, 4, cudaMemcpyDeviceToHost);
                    char path[768];
                    std::snprintf(path, sizeof path, "%s/t%d_ids%d.i32", dump_dir, (int) pos0, b.b.layer);
                    if (std::FILE* f = std::fopen(path, "wb")) {
                        std::fwrite(ids, 4, (size_t) k, f);
                        std::fclose(f);
                    }
                }
            }
        }
        steer(bi);
        if (timed) prompt_->mark(PrefillStage::Finish);
    }
    if (join_pending_) {
        cudaStreamWaitEvent(stream_, join_ev_, 0);
        join_pending_ = false;
    }
    if (only_block >= 0) {
        if (pend.write) step({}, {}, 0);   // commit the pending residual before another chunk reuses the scratch
        if (timed) prompt_->mark(PrefillStage::Other);
        return;
    }
    float* hn = window && segs_.empty() ? tap_ : w.hn;
    step({m_.readout(), m_.output_norm(), hn, nullptr}, {}, 1);
    if (!segs_.empty()) {   // a batch window: each segment's taps to its session, every row's logits to the shared rows
        copy_rows_to_ptrs(w.hn, m_.batch().tap_row, rows, E, stream_);
        if (head > 0) mx8(w, m_.head(), w.hn, rows, m_.batch().logits);
        return;
    }
    if (head == 0) return;
    const float* x = hn + (size_t) (rows - head) * E;
    if (!vhead || !m_.vproxy()) {
        mx8(w, m_.head(), x, head, logits_);
        return;
    }
    bk::native_quantize_q8_1(x, w.xq, E, head, stream_);
    if (m_.pack().native_bf16_kernel()) {
        if (!m_.head().bf16) throw std::runtime_error("mistral5 native official verify head needs restored BF16 output-head weights");
        bk::bf16_vhead(m_.vproxy(), m_.head().bf16, x, w.xq, logits_, E, (int) m_.head().rows, head, m_.vhead_scratch(),
                       stream_, vhead > 1 ? kVheadDepth : 0.0f);
        return;
    }
    bk::mx_vhead(m_.vproxy(), m_.head().w, w.xq, logits_, E, (int) m_.head().rows, head, m_.vhead_scratch(), stream_,
                 nullptr, 0, vhead > 1 ? kVheadDepth : 0.0f);
}

bool Session::ensure_exact_logits(std::string& err) {
    if (m_.tp2()) return ensure_full_logits_tp2(err);
    if (head_exact_ || head_rows_ <= 0) return true;
    if (win_rows_ < head_rows_) {
        err = "the window's states are gone";
        return false;
    }
    mx8(w_, m_.head(), tap_ + (size_t) (win_rows_ - head_rows_) * g_.n_embd, head_rows_, logits_);
    head_exact_ = check(err) && cudaStreamSynchronize(stream_) == cudaSuccess;
    if (!head_exact_ && err.empty()) err = "the head failed";
    return head_exact_;
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err,
                             bool* compact) {
    if (batch_logits_stale()) {
        err = "batch logits were overwritten by a later batch round";
        return nullptr;
    }
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) w_.R * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice,
                        st);
    }
    sampling_ = sp;
    if (compact) {
        *compact = m_.slots() == 1 && m_.batch_rows() == 0 && !history_len_ &&
                   bk::try_sample_compact(logits_, rows, g_.n_vocab, sp, pick_, w_.xa,
                                          (size_t) w_.R * g_.n_embd * sizeof(float), st);
    }
    if (!compact || !*compact)
        bk::sample_tokens(active_logits(), rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::mistral5
