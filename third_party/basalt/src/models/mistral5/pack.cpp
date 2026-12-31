// src/models/mistral5/pack.cpp - reads the Mistral 5 pack's meta section.
#include "models/mistral5/pack.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/model/pack_json.hpp"

#include <algorithm>
#include <sstream>

namespace basalt::models::mistral5 {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

uint64_t expert_blob_bytes_min(int gu, int dt, int n_in, int n_out) {
    if (gu == kTypeMxfp4 && dt == kTypeMxfp4)
        return (uint64_t) n_out * (n_in / 32) * 17 + (uint64_t) n_in * (n_out / 32) * 17;
    using namespace basalt::kernels::cpu;
    if (!exl3_supported(gu) || !exl3_supported(dt) || n_in <= 0 || n_out <= 0 ||
        n_in % kExl3Had || n_out % kExl3Had || n_in > kExl3MaxN || n_out > kExl3MaxN)
        return 0;
    return exl3_gateless_blob_bytes(gu, dt, n_in, n_out);
}
}  // namespace

bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_moe, std::string& err) {
    blocks.clear();
    n_moe = 0;
    int mixers = 0;
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        Block b;
        b.layer = (int) i;
        if (c == 'M' || c == '*') {
            b.kind = c == 'M' ? Kind::Gdp : Kind::Sdsa;
            b.mixer = mixers++;
            if (i + 1 < pattern.size() && pattern[i + 1] == 'E') {
                b.moe = n_moe++;
                ++i;
            }
        } else if (c == '-') {
            b.kind = Kind::Mlp;
            b.mixer = std::max(mixers - 1, 0);
        } else {
            err = std::string("layer pattern: sublayer ") + std::to_string(i) + " is '" + c + "' (M, *, - or E after a mixer)";
            return false;
        }
        blocks.push_back(b);
    }
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "mistral5") {
        err = path + ": not a mistral5 pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("mistral5." + s);
        if (!j && missing.empty()) missing = "mistral5." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    auto opt = [&](const std::string& s, double d) { return num_or(kv->get("mistral5." + s), d); };
    Geometry& g = p.geo;
    if (const Json* j = k("layer_pattern"); j && j->is_string()) g.pattern = j->s;
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_vocab = (int) num("vocab_size");
    g.context_length = (int64_t) num("context_length");
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.n_head = (int) num("attention.head_count");
    g.head_dim = (int) num("attention.key_length");
    g.idx_heads = (int) num("attention.indexer.head_count");
    g.idx_dim = (int) num("attention.indexer.key_length");
    g.top_k = (int) num("attention.indexer.top_k");
    g.idx_eps = (float) num("attention.indexer.layer_norm_epsilon");
    g.gdp.heads = (int) num("gdp.head_count");
    g.gdp.n = (int) num("gdp.householder_count");
    g.gdp.conv = (int) num("gdp.conv_kernel");
    const int gk = (int) num("gdp.key_length"), gv = (int) num("gdp.value_length");
    const int streams = (int) num("residual.stream_count");
    g.max_forget = (float) num("residual.max_forget");
    g.n_expert = (int) num("expert_count");
    g.n_used = (int) num("expert_used_count");
    g.n_ff_exp = (int) num("expert_feed_forward_length");
    g.n_latent = (int) num("expert_latent_length");
    g.routed_scale = (float) num("expert_weights_scale");
    g.clamp = (float) num("activation_clamp");
    g.mtp_layers = (int) opt("nextn_predict_layers", 0);
    g.mtp_depth = (int) opt("nextn_depth", 0);
    if (kv->get("mistral5.vision.block_count")) {
        g.vision = true;
        g.v_layers = (int) num("vision.block_count");
        g.v_width = (int) num("vision.embedding_length");
        g.v_ff = (int) num("vision.feed_forward_length");
        g.v_heads = (int) num("vision.head_count");
        g.v_patch = (int) num("vision.patch_size");
        g.v_image = (int) num("vision.image_size");
        g.v_merge = (int) num("vision.spatial_merge_size");
        g.v_theta = (float) num("vision.rope.freq_base");
        g.img_token = (int) num("vision.image_token_id");
        g.img_break = (int) num("vision.image_break_token_id");
        g.img_end = (int) num("vision.image_end_token_id");
    }
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    int n_moe = 0;
    if (!parse_pattern(g.pattern, g.blocks, n_moe, err)) return false;
    g.n_moe = n_moe;
    if (g.n_embd % 256 || g.n_vocab <= 0 || g.n_ff % 256 || streams != kStreams || gk != kGdpK || gv != kGdpV ||
        g.gdp.n < 1 || g.gdp.n > kGdpMaxN || g.head_dim != kSdsaHeadDim || g.n_head > kSdsaMaxHeads ||
        g.idx_dim != kIdxDim || g.idx_heads > kIdxMaxHeads || g.n_expert > 512 || g.n_used > 16 || g.n_latent % 256 ||
        g.n_ff_exp % 256 || g.top_k <= 0 || g.top_k % 128) {
        err = path + ": a Mistral 5 geometry this engine does not run";
        return false;
    }
    if (g.vision && (g.v_width % 256 || g.v_heads <= 0 || g.v_width / g.v_heads != 128 || g.v_merge != 2)) {
        err = path + ": a vision tower this engine does not run";
        return false;
    }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        const core::ModelFile::Section* sec = p.file.find("gguf");
        if (!sec || !t.get("offset")) {
            err = path + ": tensor " + name + " has no place in the gguf section";
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        if (kernels::cpu::exl3_supported(r.type)) g.exl3_dense = true;
        p.tensors.emplace(name, std::move(r));
    }

    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    return parse_experts(std::string(text.begin(), text.end()), p, err);
}

bool parse_experts(const std::string& layout, Pack& p, std::string& err) {
    Geometry& g = p.geo;
    const int n_layers = g.n_moe + (g.mtp_layers > 0 ? 1 : 0);
    const uint64_t size = p.experts_range.bytes;
    auto fail = [&](const std::string& why) {
        err = "experts.layout: " + why;
        return false;
    };
    if (!size || g.n_expert <= 0) return fail("empty experts section or geometry");
    p.experts.assign((size_t) n_layers, ExpertLayer{});
    std::istringstream in(layout);
    std::string line;
    int version = 0;
    auto type_ok = [](int t) { return t == kTypeMxfp4 || kernels::cpu::exl3_supported(t); };
    while (std::getline(in, line)) {
        if (line.rfind("# experts v", 0) == 0) {
            if (version || !(std::istringstream(line.substr(11)) >> version) || (version != 6 && version != 8))
                return fail("bad version header");
        }
        if (line.empty() || line[0] == '#') continue;
        std::istringstream row(line);
        row >> std::ws;
        if (row.eof()) continue;
        const bool individual = row.peek() == 'e';
        int l = -1, gu = 0, dt = 0, up = 0, e = -1;
        uint64_t off = 0, bytes = 0;
        if (individual) {
            row.get();
            if (version != 8 || !(row >> l >> e >> gu >> dt >> up >> bytes) || e < 0 || e >= g.n_expert || up != gu)
                return fail("bad expert record '" + line + "'");
        } else {
            if (!(row >> l >> gu >> dt >> off >> bytes)) return fail("bad layer record '" + line + "'");
            if (version == 8) {
                if (!(row >> up) || up != gu) return fail("bad v8 layer record '" + line + "'");
            }
        }
        const uint64_t expected = expert_blob_bytes_min(gu, dt, g.n_latent, g.n_ff_exp);
        if (l < 0 || l >= n_layers || !type_ok(gu) || !type_ok(dt) || !expected || !bytes || off > size ||
            !(row >> std::ws).eof())
            return fail("bad type, index or size '" + line + "'");
        ExpertLayer& el = p.experts[(size_t) l];
        if (!individual) {
            if (el.blob_bytes) return fail("duplicate layer " + std::to_string(l));
            el.gu_type = gu;
            el.d_type = dt;
            el.offset = off;
            el.blob_bytes = bytes;
            continue;
        }
        if (bytes != expected) return fail("wrong expert size '" + line + "'");
        if (!el.has_per_expert()) {
            el.expert_gu_type.resize((size_t) g.n_expert);
            el.expert_up_type.resize((size_t) g.n_expert);
            el.expert_d_type.resize((size_t) g.n_expert);
            el.expert_bytes.resize((size_t) g.n_expert);
            el.expert_off.resize((size_t) g.n_expert);
        }
        if (el.expert_bytes[(size_t) e]) return fail("duplicate expert '" + line + "'");
        el.expert_gu_type[(size_t) e] = el.expert_up_type[(size_t) e] = gu;
        el.expert_d_type[(size_t) e] = dt;
        el.expert_bytes[(size_t) e] = bytes;
    }
    bool any_per_expert = false;
    uint64_t max_blob = 0;
    for (int l = 0; l < n_layers; ++l) {
        ExpertLayer& el = p.experts[(size_t) l];
        if (!el.blob_bytes) return fail("lists no experts for layer " + std::to_string(l));
        const uint64_t available = size - el.offset;
        if (!el.has_per_expert()) {
            const uint64_t expected = expert_blob_bytes_min(el.gu_type, el.d_type, g.n_latent, g.n_ff_exp);
            const bool size_ok =
                el.gu_type == kTypeMxfp4 ? (el.blob_bytes == expected) : (el.blob_bytes >= expected);
            if (!size_ok || el.blob_bytes > available / (uint64_t) g.n_expert)
                return fail("invalid uniform layer size for layer " + std::to_string(l));
            max_blob = std::max(max_blob, el.blob_bytes);
            continue;
        }
        any_per_expert = true;
        uint64_t total = 0, widest = 0;
        for (int e = 0; e < g.n_expert; ++e) {
            const uint64_t bytes = el.expert_bytes[(size_t) e];
            if (!bytes || bytes > available - total || (el.gu_type == kTypeMxfp4) != (el.gu_type_of(e) == kTypeMxfp4))
                return fail("missing, out-of-bounds or incompatible expert in layer " + std::to_string(l));
            el.expert_off[(size_t) e] = total;
            total += bytes;
            widest = std::max(widest, bytes);
        }
        if (widest != el.blob_bytes) return fail("slot size differs from widest expert in layer " + std::to_string(l));
        max_blob = std::max(max_blob, widest);
    }
    // Uniform v6 layers share one evaluation layout; v8 mixed-rate layers may vary blob_bytes/types per expert.
    if (!any_per_expert) {
        for (int l = 1; l < n_layers; ++l)
            if (p.experts[(size_t) l].gu_type != p.experts[0].gu_type ||
                p.experts[(size_t) l].d_type != p.experts[0].d_type ||
                p.experts[(size_t) l].blob_bytes != p.experts[0].blob_bytes)
                return fail("the layers mix expert types or strides, which this engine does not run");
    }
    if (n_layers > 0) {
        g.ex_gu_type = p.experts[0].gu_type;
        g.ex_d_type = p.experts[0].d_type;
        g.ex_blob_bytes = max_blob;
        g.exl3_v8 = any_per_expert && kernels::cpu::exl3_supported(g.ex_gu_type);
    }
    return true;
}

}  // namespace basalt::models::mistral5
