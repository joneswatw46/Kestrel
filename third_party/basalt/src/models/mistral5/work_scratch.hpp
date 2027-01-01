// Geometry and alias decisions shared by the work allocator and CPU/GPU layout tests.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "models/mistral5/pack.hpp"

namespace basalt::models::mistral5 {

struct WorkScratchPlan {
    WorkScratchPlan(const Geometry& g, int R, bool chunk, bool share, size_t planes);

    size_t proj;  // bytes, all other sizes and offsets in FP32 elements
    int64_t hidden, att, idx, out, conv, pairs, prefix, front, tail, offset, history, records;
    bool split, pack, overlay;
    int64_t logits, latent, wide;
    bool fit, latent_in_ffh;

    // When the router fits in upd, only its logits are always dead before the first scatter.
    // Address is a device float pointer or a float offset in a host layout test.
    template <class Address>
    Address packed_latent(Address upd, Address ffh) const {
        if (latent_in_ffh) return ffh;
        return upd ? upd + logits : Address{};
    }
};

inline WorkScratchPlan::WorkScratchPlan(const Geometry& g, int R, bool chunk, bool share, size_t planes) {
    const int64_t E = g.n_embd, P = (int64_t) R * g.n_used;
    // Reserve space for the MTP block's concatenated input too.
    const int64_t width = std::max<int64_t>({(int64_t) g.gdp.conv_cols() + g.gdp.out_cols(),
                                             (int64_t) g.n_head * g.head_dim + 2 * g.head_dim, 2 * E});
    hidden = R * E;
    proj = (size_t) R * width * sizeof(float);
    // A block uses either DeltaProduct or sparse attention.
    att = (int64_t) R * g.n_head * g.head_dim;
    idx = (int64_t) R * g.idx_heads * g.idx_dim;
    out = std::max((int64_t) R * g.gdp.out_cols(), chunk ? idx : 0);
    // The expert outputs, sparse attention outputs and final rows are live at different times.
    // Only the convolution needs the whole projection at once.
    conv = (int64_t) R * g.gdp.conv_cols();
    pairs = P * g.n_latent;
    prefix = std::max(att + (int64_t) 2 * R * g.head_dim, 2 * hidden);
    front = std::max((int64_t) ((planes + 255) / 256 * 64), prefix);
    tail = std::max({att, pairs, hidden});
    split = share && front % 64 == 0 && front + tail <= (int64_t) (proj / sizeof(float));
    // The router and MLP finish reading their inputs before their products write the hidden planes.
    // Keep xr beyond QKV and the MTP concat, before the final rows. The two indexer buffers then share xa.
    pack = split && prefix % 64 == 0 && prefix + hidden <= front && out % 64 == 0 && 2 * out <= hidden;
    // Once the experts have been combined their rows can hold the update. Keep it past both
    // the sparse attention output and the final rows, which can be live with the update.
    offset = std::max(att, hidden);
    history = g.gdp.history_floats(R);
    records = (int64_t) R * g.gdp.heads * (1 + g.gdp.n + g.gdp.rec_n());
    overlay = split && offset % 64 == 0 && offset + hidden <= tail && (hidden - records) % 64 == 0 &&
              std::max({history, out, hidden / 2}) + records <= hidden;
    logits = (int64_t) R * g.n_expert;
    latent = (int64_t) R * g.n_latent;
    wide = std::max<int64_t>({g.n_ff, g.n_ff_exp, (int64_t) g.n_head * g.head_dim, 2 * E});
    fit = share && logits + latent <= hidden && logits % 64 == 0;
    // Uniform and mixed-rate EXL3 gather FP32 tokens again after earlier experts scatter.
    // In the overlay, upd is inside ex_rows. Borrow ffh until the last gather (including
    // small runs). The prompt FFN follows on the same stream, and fit implies latent <= R*wide.
    latent_in_ffh = overlay && fit && kernels::cpu::exl3_supported(g.ex_gu_type);
}

}  // namespace basalt::models::mistral5
