// Official Nano native loader. Projection weights keep official BF16 bits and FP32 qscale_weight;
// restore follows Kestrel scaled() (divide, E4M3 round, multiply) and then stores BF16 for the BF16 GEMM.
#include "models/mistral5/native_pack.hpp"
#include "models/mistral5/native_exl3.hpp"
#include "models/mistral5/native_plan.hpp"
#include "core/down_image.hpp"
#include "plan.hpp"
#include "load_order.hpp"
#include "kestrel_weights.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/core/startup_timing.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace basalt::models::mistral5 {
namespace fs = std::filesystem;
namespace {


const char* kOfficial[] = {
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
    "consolidated.safetensors.index.json",
    "params.json",
    "tekken.json",
};

bool read_file(const fs::path& path, std::string& text, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot read " + path.string();
        return false;
    }
    text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

bool pread_all(const std::string& path, uint64_t off, void* dst, uint64_t n, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open " + path;
        return false;
    }
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, p + got, (size_t) std::min<uint64_t>(n - got, 8ull << 20), (off_t) (off + got));
        if (r <= 0) {
            ::close(fd);
            err = "short read " + path;
            return false;
        }
        got += (uint64_t) r;
    }
    ::close(fd);
    return true;
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

float e4m3_level(int code) {
    const int exp = code >> 3, frac = code & 7;
    if (exp == 0) return (float) frac * 0x1p-9f;
    return (1.f + (float) frac / 8.f) * std::ldexp(1.f, exp - 7);
}

const float* e4m3_table() {
    static float table[127];
    static const bool ready = [] {
        for (int i = 0; i < 127; ++i) table[i] = e4m3_level(i);
        return true;
    }();
    (void) ready;
    return table;
}

float round_e4m3(float x) {
    if (!std::isfinite(x)) return x;
    const float sign = std::copysign(1.f, x);
    const float v = std::min(std::fabs(x), 448.f);
    const float* table = e4m3_table();
    int lo = 0, hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (table[mid] < v) lo = mid + 1;
        else hi = mid;
    }
    const int upper = lo;
    const int lower = std::max(upper - 1, 0);
    const float d_lo = v - table[lower], d_hi = table[upper] - v;
    const bool choose_lower = d_lo < d_hi || (d_lo == d_hi && (lower & 1) == 0);
    return sign * table[choose_lower ? lower : upper];
}

bool fill_geometry(const core::Json& prm, Geometry& g, std::string& err) {
    auto num = [&](const core::Json* j, double d = 0) { return j && j->is_number() ? j->num() : d; };
    auto str = [&](const core::Json* j) { return j && j->is_string() ? j->s : std::string(); };
    g.pattern = str(prm.get("hybrid_layer_pattern"));
    g.n_embd = (int) num(prm.get("dim"));
    g.n_ff = (int) num(prm.get("hidden_dim"));
    g.n_vocab = (int) num(prm.get("vocab_size"));
    g.context_length = (int64_t) num(prm.get("max_position_embeddings"));
    g.rms_eps = (float) num(prm.get("norm_eps"), 1e-5);
    g.n_head = (int) num(prm.get("n_heads"));
    g.head_dim = (int) num(prm.get("head_dim"));
    const core::Json* dsa = prm.get("dsa");
    const core::Json* gdp = prm.get("gdp");
    const core::Json* moe = prm.get("moe");
    const core::Json* residual = prm.get("residual");
    const core::Json* mtp = prm.get("mtp");
    if (!dsa || !gdp || !moe) {
        err = "params.json lacks dsa/gdp/moe";
        return false;
    }
    g.idx_heads = (int) num(dsa->get("n_heads"));
    g.idx_dim = (int) num(dsa->get("head_dim"));
    g.top_k = (int) num(dsa->get("topk"));
    g.idx_eps = (float) num(dsa->get("norm_eps"), 1e-6);
    g.gdp.heads = (int) num(gdp->get("n_v_heads"));
    g.gdp.n = (int) num(gdp->get("num_householder"));
    g.gdp.conv = (int) num(gdp->get("conv_kernel_size"));
    if (residual) {
        if (const core::Json* wr = residual->get("wide_residual")) {
            if (const core::Json* ret = wr->get("retention")) g.max_forget = (float) num(ret->get("max_forget"), 0.1);
        }
    }
    g.n_expert = (int) num(moe->get("num_experts"));
    g.n_used = (int) num(moe->get("num_experts_per_tok"));
    g.n_ff_exp = (int) num(moe->get("expert_hidden_dim"));
    g.n_latent = (int) num(moe->get("expert_latent_dim"));
    g.routed_scale = (float) num(moe->get("routed_scale"), 1);
    g.clamp = (float) num(prm.get("squared_relu_tanh_clamp_scale"), 16);
    if (mtp) {
        g.mtp_layers = (int) num(mtp->get("n_layers"));
        g.mtp_depth = (int) num(mtp->get("depth"));
    }
    if (const core::Json* vis = prm.get("vision_encoder")) {
        g.vision = true;
        g.v_layers = (int) num(vis->get("num_hidden_layers"));
        g.v_width = (int) num(vis->get("hidden_size"));
        g.v_ff = (int) num(vis->get("intermediate_size"));
        g.v_heads = (int) num(vis->get("num_attention_heads"));
        g.v_patch = (int) num(vis->get("patch_size"));
        g.v_image = (int) num(vis->get("image_size"));
        g.v_merge = (int) num(vis->get("spatial_merge_size"));
        g.img_token = (int) num(vis->get("image_token_id"), 10);
        g.img_break = (int) num(vis->get("image_break_token_id"), 12);
        g.img_end = (int) num(vis->get("image_end_token_id"), 13);
        g.v_theta = (float) num(vis->get("rope_theta"), 10000);
        if (g.v_layers < 1 || g.v_width % 256 || g.v_heads <= 0 || g.v_width / g.v_heads != 128 ||
            g.v_merge != 2 || g.v_patch <= 0 || g.v_ff <= 0 || g.v_image <= 0) {
            err = "official Nano vision geometry is not the mistral5 image encoder shape";
            return false;
        }
    }
    int n_moe = 0;
    if (!parse_pattern(g.pattern, g.blocks, n_moe, err)) return false;
    g.n_moe = n_moe;
    const int gk = (int) num(gdp->get("qk_head_dim"));
    const int gv = (int) num(gdp->get("v_head_dim"));
    if (g.n_embd % 256 || g.n_vocab <= 0 || g.n_ff % 256 || gk != 128 || gv != 64 || g.gdp.n < 1 ||
        g.head_dim != 256 || g.idx_dim != 128 || g.n_expert > 512 || g.n_used > 16 || g.n_latent % 256 ||
        g.n_ff_exp % 256 || g.top_k <= 0 || g.top_k % 128) {
        err = "official Nano geometry is not the SM120 mistral5 shape";
        return false;
    }
    return true;
}

bool index_packed_shards(const fs::path& root, NativeIndex& ix, std::string& err) {
    std::map<std::string, kestrel::PackedTensor> packed;
    if (!kestrel::index_converted_pack(root, "nano-mxfp4", packed, err)) return false;
    for (auto& [name, rec] : packed) {
        NativeTensor t;
        t.shard = (root / rec.image).string();
        t.dtype = rec.dtype;
        t.shape = rec.shape;
        t.offset = rec.offset;
        t.bytes = rec.bytes;
        ix.src.emplace(name, std::move(t));
    }
    return true;
}

bool index_shards(const fs::path& root, NativeIndex& ix, std::string& err) {
    if (kestrel::is_converted_only_pack(root)) return index_packed_shards(root, ix, err);
    for (int i = 1; i <= 4; ++i) {
        char name[64];
        std::snprintf(name, sizeof name, "consolidated-%05d-of-00004.safetensors", i);
        const fs::path path = root / name;
        uint8_t prefix[8];
        if (!pread_all(path.string(), 0, prefix, 8, err)) return false;
        uint64_t header = 0;
        for (int b = 7; b >= 0; --b) header = (header << 8) | prefix[b];
        if (header == 0 || header > 100000000ull) {
            err = std::string("invalid safetensors header: ") + name;
            return false;
        }
        std::string text(header, '\0');
        if (!pread_all(path.string(), 8, text.data(), header, err)) return false;
        core::Json json;
        if (!core::parse_json(text.data(), text.size(), json, err) || !json.is_object()) {
            err = std::string("safetensors JSON: ") + name + ": " + err;
            return false;
        }
        const uint64_t base = 8 + header;
        for (const auto& [key, entry] : json.members) {
            if (key == "__metadata__") continue;
            NativeTensor t;
            t.shard = path.string();
            if (const core::Json* dt = entry.get("dtype"); dt && dt->is_string()) t.dtype = dt->s;
            if (const core::Json* sh = entry.get("shape"); sh && sh->is_array())
                for (const core::Json& d : sh->items) t.shape.push_back(d.u64());
            const core::Json* off = entry.get("data_offsets");
            if (!off || !off->is_array() || off->items.size() < 2) {
                err = "missing data_offsets: " + key;
                return false;
            }
            const uint64_t a = off->items[0].u64(), b = off->items[1].u64();
            t.offset = base + a;
            t.bytes = b - a;
            ix.src.emplace(key, std::move(t));
        }
    }
    return true;
}

bool map_kir_tensors(const fs::path& root, NativeIndex& ix, const std::map<std::string, kestrel::KirTensor>& kir,
                     std::string& err) {
    if (kir.size() != ix.src.size()) {
        err = "KIR tensor inventory does not match the official shards";
        return false;
    }
    const bool packed = kestrel::is_converted_only_pack(root);
    auto live = ix.src.begin();
    for (const auto& [name, rec] : kir) {
        // Both inventories are ordered maps. Advance in tandem, retaining
        // the first missing KIR name even if there is an extra live tensor.
        while (live != ix.src.end() && live->first < name) ++live;
        if (live == ix.src.end() || live->first != name) {
            err = "KIR tensor missing from official shards: " + name;
            return false;
        }
        NativeTensor& got = live++->second;
        if (packed) {
            if (got.dtype != rec.dtype || got.shape != rec.shape || got.bytes != rec.size) {
                err = "KIR tensor mismatch: " + name;
                return false;
            }
        } else if (fs::path(got.shard).filename().string() != rec.shard || got.dtype != rec.dtype || got.shape != rec.shape ||
                   got.offset != rec.offset || got.bytes != rec.size) {
            err = "KIR tensor mismatch: " + name;
            return false;
        }
        if (!packed) got.shard = (root / rec.shard).string();
        got.format = rec.format;
        got.layout_path = rec.layout_path;
    }
    return true;
}

void add_recipe(Pack& p, const std::string& name, NativeRecipe rec, uint64_t bytes, std::vector<uint64_t> shape) {
    p.native.recipes[name] = rec;
    TensorRef r;
    r.name = name;
    r.type = rec.type;
    r.shape = std::move(shape);
    r.bytes = bytes;
    p.tensors.emplace(name, std::move(r));
}

void add_f32(Pack& p, const std::string& name, const std::string& src, std::vector<uint64_t> shape) {
    NativeRecipe rec;
    rec.kind = NativeRecipe::Kind::Bf16ToF32;
    rec.srcs = {src};
    rec.type = kTypeF32;
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    add_recipe(p, name, rec, n * 4, std::move(shape));
}

void add_bf16(Pack& p, const std::string& name, const std::string& src, std::vector<uint64_t> shape) {
    NativeRecipe rec;
    rec.kind = NativeRecipe::Kind::Copy;
    rec.srcs = {src};
    rec.type = kTypeBF16;
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    add_recipe(p, name, rec, n * 2, std::move(shape));
}

void add_restore(Pack& p, const std::string& name, const std::string& src, int64_t rows, int64_t cols) {
    NativeRecipe rec;
    rec.kind = NativeRecipe::Kind::Restore;
    rec.srcs = {src};
    rec.rows = {rows};
    rec.cols = cols;
    rec.type = kTypeBF16;
    add_recipe(p, name, rec, (uint64_t) rows * (uint64_t) cols * 2, {(uint64_t) cols, (uint64_t) rows});
}

void add_restore_cat(Pack& p, const std::string& name, std::vector<std::string> srcs, std::vector<int64_t> rows, int64_t cols) {
    NativeRecipe rec;
    rec.kind = NativeRecipe::Kind::Restore;
    rec.srcs = std::move(srcs);
    rec.rows = std::move(rows);
    rec.cols = cols;
    rec.type = kTypeBF16;
    int64_t total = 0;
    for (int64_t r : rec.rows) total += r;
    add_recipe(p, name, rec, (uint64_t) total * (uint64_t) cols * 2, {(uint64_t) cols, (uint64_t) total});
}

void add_bf16_raw_cat(Pack& p, const std::string& name, std::vector<std::string> srcs, std::vector<int64_t> rows, int64_t cols) {
    NativeRecipe rec;
    rec.kind = NativeRecipe::Kind::Cat;
    rec.srcs = std::move(srcs);
    rec.rows = std::move(rows);
    rec.cols = cols;
    rec.type = kTypeBF16;
    int64_t total = 0;
    for (int64_t r : rec.rows) total += r;
    add_recipe(p, name, rec, (uint64_t) total * (uint64_t) cols * 2, {(uint64_t) cols, (uint64_t) total});
}

void add_pad_cat(Pack& p, const std::string& name, std::vector<std::string> srcs, std::vector<int64_t> rows, int64_t cols,
                 int64_t pad_to) {
    NativeRecipe rec;
    rec.kind = NativeRecipe::Kind::PadCat;
    rec.srcs = std::move(srcs);
    rec.rows = std::move(rows);
    rec.cols = cols;
    rec.pad_to = pad_to;
    rec.type = kTypeBF16;
    int64_t total = 0;
    for (int64_t r : rec.rows) total += r;
    if (pad_to) total = (total + pad_to - 1) / pad_to * pad_to;
    add_recipe(p, name, rec, (uint64_t) total * (uint64_t) cols * 2, {(uint64_t) cols, (uint64_t) total});
}

void add_conv(Pack& p, const std::string& name, std::vector<std::string> srcs, std::vector<int64_t> rows, int64_t k) {
    NativeRecipe rec;
    rec.kind = NativeRecipe::Kind::ConvF32;
    rec.srcs = std::move(srcs);
    rec.rows = std::move(rows);
    rec.cols = k;
    rec.type = kTypeF32;
    int64_t total = 0;
    for (int64_t r : rec.rows) total += r;
    add_recipe(p, name, rec, (uint64_t) total * (uint64_t) k * 4, {(uint64_t) k, (uint64_t) total});
}

void add_port(Pack& p, const std::string& b, const std::string& prefix) {
    add_f32(p, b + "_read", prefix + ".reader.read_logit", {3});
    add_f32(p, b + "_write", prefix + ".writer.write_logit", {3});
    add_f32(p, b + "_retain", prefix + ".writer.discount.retention_logit", {3});
}

void add_vision(Pack& p, const Geometry& g) {
    const int64_t W = g.v_width, F = g.v_ff, E = g.n_embd, patch = g.v_patch, merge = g.v_merge;
    add_bf16(p, "v.patch_embd", "vision_encoder.patch_conv.weight",
             {(uint64_t) W, 3, (uint64_t) patch, (uint64_t) patch});
    add_f32(p, "v.ln_pre", "vision_encoder.ln_pre.weight", {(uint64_t) W});
    for (int l = 0; l < g.v_layers; ++l) {
        const std::string pref = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        const std::string b = "v.blk." + std::to_string(l) + ".";
        add_f32(p, b + "attn_norm", pref + "attention_norm.weight", {(uint64_t) W});
        add_f32(p, b + "ffn_norm", pref + "ffn_norm.weight", {(uint64_t) W});
        add_bf16_raw_cat(p, b + "attn_qkv",
                         {pref + "attention.wq.weight", pref + "attention.wk.weight", pref + "attention.wv.weight"},
                         {W, W, W}, W);
        add_bf16(p, b + "attn_out", pref + "attention.wo.weight", {(uint64_t) W, (uint64_t) W});
        add_bf16_raw_cat(p, b + "ffn_gate_up",
                         {pref + "feed_forward.w1.weight", pref + "feed_forward.w3.weight"}, {F, F}, W);
        add_bf16(p, b + "ffn_down", pref + "feed_forward.w2.weight", {(uint64_t) W, (uint64_t) F});
    }
    add_f32(p, "v.pre_proj_norm", "pre_mm_projector_norm.weight", {(uint64_t) W});
    add_bf16(p, "v.merger", "patch_merger.merging_layer.weight", {(uint64_t) W, (uint64_t) (W * merge * merge)});
    add_bf16(p, "v.adapter_in", "vision_language_adapter.w_in.weight", {(uint64_t) E, (uint64_t) W});
    add_bf16(p, "v.adapter_out", "vision_language_adapter.w_out.weight", {(uint64_t) E, (uint64_t) E});
}

bool need_src(const Pack& p, const std::string& name, std::string& err) {
    if (p.native.src.count(name)) return true;
    err = "missing official tensor " + name;
    return false;
}

std::string qscale_name(const std::string& weight) {
    if (weight.size() < 6 || weight.compare(weight.size() - 6, 6, "weight") != 0) return {};
    return weight.substr(0, weight.size() - 6) + "qscale_weight";
}

std::string nano_layout_path(const std::string& fmt, const std::string& pairing) {
    if (fmt == "MXFP4-E2M1")
        return pairing == "high-nibble-even" ? "mxfp4-adjacent-sidecar-high-nibble" : "mxfp4-adjacent-sidecar";
    if (fmt == "BF16+FP8-qscale") return "qscale-restore-bf16";
    if (fmt == "BF16") return "bf16-native";
    if (fmt == "F32") return "f32-native";
    if (fmt == "UE8M0") return "ue8m0-sidecar";
    if (fmt == "F32-pow2") return "f32-pow2-sidecar";
    return {};
}

bool require_format(const Pack& p, const std::string& name, const std::string& fmt, std::string& err) {
    const auto it = p.native.src.find(name);
    if (it == p.native.src.end()) {
        err = "KIR tensor missing: " + name;
        return false;
    }
    if (it->second.format != fmt) {
        err = "layout identity mismatch: " + name + " format is not " + fmt;
        return false;
    }
    const std::string expect = nano_layout_path(fmt, p.native.nibble_pairing);
    if (expect.empty() || it->second.layout_path != expect) {
        err = "layout identity mismatch: " + name + " layout path does not match format " + fmt;
        return false;
    }
    return true;
}

bool require_float_src(const Pack& p, const std::string& name, std::string& err) {
    const auto it = p.native.src.find(name);
    if (it == p.native.src.end()) {
        err = "KIR tensor missing: " + name;
        return false;
    }
    if (it->second.format != "BF16" && it->second.format != "F32") {
        err = "layout identity mismatch: " + name + " is not BF16/F32";
        return false;
    }
    return require_format(p, name, it->second.format, err);
}

bool assemble_from_load_order(Pack& p, const kestrel::LoadOrderIndex& order, std::string& err) {
    const Geometry& g = p.geo;
    const int64_t H = g.n_embd;
    const int64_t conv_q = g.gdp.q_cols(), conv_k = g.gdp.k_cols(), conv_v = g.gdp.v_cols(), gdp_out = g.gdp.out_cols();
    auto have = [&](const std::string& name) { return order.contains(name); };
    auto have_all = [&](const std::vector<std::string>& names) {
        for (const std::string& name : names)
            if (!have(name)) return false;
        return true;
    };
    auto have_restore = [&](const std::vector<std::string>& weights) {
        for (const std::string& weight : weights) {
            const std::string scale = qscale_name(weight);
            if (scale.empty() || !have(weight) || !have(scale)) return false;
        }
        return true;
    };
    auto bind_restore = [&](const std::vector<std::string>& weights) {
        for (const std::string& weight : weights) {
            if (!require_format(p, weight, "BF16+FP8-qscale", err)) return false;
            const std::string scale = qscale_name(weight);
            if (!require_format(p, scale, "F32-pow2", err)) return false;
        }
        return true;
    };
    auto bind_recipes = [&]() -> bool {
        if (have({"norm.weight"}) && !p.native.recipes.count("output_norm")) {
            if (!require_float_src(p, "norm.weight", err)) return false;
            add_f32(p, "output_norm", "norm.weight", {(uint64_t) H});
        }
        if (have({"wide_residual_readout.read_logit"}) && !p.native.recipes.count("readout")) {
            if (!require_float_src(p, "wide_residual_readout.read_logit", err)) return false;
            add_f32(p, "readout", "wide_residual_readout.read_logit", {3});
        }
        if (have({"tok_embeddings.weight"}) && !p.native.recipes.count("token_embd")) {
            if (!require_format(p, "tok_embeddings.weight", "BF16", err)) return false;
            add_bf16(p, "token_embd", "tok_embeddings.weight", {(uint64_t) H, (uint64_t) g.n_vocab});
        }
        if (have({"output.weight"}) && !p.native.recipes.count("output")) {
            if (!require_format(p, "output.weight", "BF16", err)) return false;
            add_bf16(p, "output", "output.weight", {(uint64_t) H, (uint64_t) g.n_vocab});
        }
        auto bind_port = [&](const std::string& dest, const std::string& prefix) -> bool {
            const std::vector<std::string> srcs = {
                prefix + ".reader.read_logit", prefix + ".writer.write_logit",
                prefix + ".writer.discount.retention_logit"};
            if (have_all(srcs) && !p.native.recipes.count(dest + "_read")) {
                for (const std::string& src : srcs)
                    if (!require_float_src(p, src, err)) return false;
                add_port(p, dest, prefix);
            }
            return true;
        };
        auto bind_moe = [&](const std::string& dest, const std::string& prefix, bool wide) -> bool {
            if (have({prefix + "ffn_norm.weight"}) && !p.native.recipes.count(dest + "ffn_norm")) {
                if (!require_float_src(p, prefix + "ffn_norm.weight", err)) return false;
                add_f32(p, dest + "ffn_norm", prefix + "ffn_norm.weight", {(uint64_t) H});
            }
            if (wide) {
                if (!bind_port(dest + "ffn", prefix + "ffn_connection")) return false;
                if (have({prefix + "shortcut_moe_reader.read_logit"}) && !p.native.recipes.count(dest + "moe_read")) {
                    if (!require_float_src(p, prefix + "shortcut_moe_reader.read_logit", err)) return false;
                    add_f32(p, dest + "moe_read", prefix + "shortcut_moe_reader.read_logit", {3});
                }
            }
            if (have({prefix + "shortcut_moe_pre_norm.weight"}) && !p.native.recipes.count(dest + "moe_norm")) {
                if (!require_float_src(p, prefix + "shortcut_moe_pre_norm.weight", err)) return false;
                add_f32(p, dest + "moe_norm", prefix + "shortcut_moe_pre_norm.weight", {(uint64_t) H});
            }
            if (have({prefix + "gate.weight"}) && !p.native.recipes.count(dest + "moe_router")) {
                if (!require_format(p, prefix + "gate.weight", "BF16", err)) return false;
                add_bf16(p, dest + "moe_router", prefix + "gate.weight", {(uint64_t) H, (uint64_t) g.n_expert});
            }
            if (have({prefix + "router_biases"}) && !p.native.recipes.count(dest + "moe_router_bias")) {
                if (!require_float_src(p, prefix + "router_biases", err)) return false;
                add_f32(p, dest + "moe_router_bias", prefix + "router_biases", {(uint64_t) g.n_expert});
            }
            if (have({prefix + "routed_expert_down_proj.weight"}) && !p.native.recipes.count(dest + "moe_lat_down")) {
                if (!require_format(p, prefix + "routed_expert_down_proj.weight", "BF16", err)) return false;
                add_bf16(p, dest + "moe_lat_down", prefix + "routed_expert_down_proj.weight",
                         {(uint64_t) H, (uint64_t) g.n_latent});
            }
            if (have({prefix + "routed_expert_norm.weight"}) && !p.native.recipes.count(dest + "moe_lat_norm")) {
                if (!require_float_src(p, prefix + "routed_expert_norm.weight", err)) return false;
                add_f32(p, dest + "moe_lat_norm", prefix + "routed_expert_norm.weight", {(uint64_t) g.n_latent});
            }
            if (have({prefix + "routed_expert_up_proj.weight"}) && !p.native.recipes.count(dest + "moe_lat_up")) {
                if (!require_format(p, prefix + "routed_expert_up_proj.weight", "BF16", err)) return false;
                add_bf16(p, dest + "moe_lat_up", prefix + "routed_expert_up_proj.weight",
                         {(uint64_t) g.n_latent, (uint64_t) H});
            }
            const std::vector<std::string> shared = {prefix + "shared_experts.w1.weight",
                                                     prefix + "shared_experts.w2.weight"};
            if (have_restore(shared) && !p.native.recipes.count(dest + "shexp_up")) {
                if (!bind_restore(shared)) return false;
                add_restore(p, dest + "shexp_up", shared[0], g.n_ff_exp, H);
                add_restore(p, dest + "shexp_down", shared[1], H, g.n_ff_exp);
            }
            return true;
        };
        auto bind_sdsa = [&](const std::string& dest, const std::string& prefix) -> bool {
            const int64_t q_rows = (int64_t) g.n_head * g.head_dim;
            const std::string a = prefix + "attention.";
            const std::vector<std::string> qkv = {a + "wq.weight", a + "wk.weight", a + "wv.weight"};
            if (have_restore(qkv) && !p.native.recipes.count(dest + "attn_qkv")) {
                if (!bind_restore(qkv)) return false;
                add_restore_cat(p, dest + "attn_qkv", qkv, {q_rows, g.head_dim, g.head_dim}, H);
            }
            if (have_restore({a + "wo.weight"}) && !p.native.recipes.count(dest + "attn_out")) {
                if (!bind_restore({a + "wo.weight"})) return false;
                add_restore(p, dest + "attn_out", a + "wo.weight", H, q_rows);
            }
            if (have_restore({a + "indexer.wq_b.weight"}) && !p.native.recipes.count(dest + "idx_q")) {
                if (!bind_restore({a + "indexer.wq_b.weight"})) return false;
                add_restore(p, dest + "idx_q", a + "indexer.wq_b.weight", (int64_t) g.idx_heads * g.idx_dim, H);
            }
            const std::vector<std::string> kw = {a + "indexer.wk.weight", a + "indexer.weights_proj.weight"};
            if (have_all(kw) && !p.native.recipes.count(dest + "idx_kw")) {
                if (!require_format(p, kw[0], "BF16", err) || !require_format(p, kw[1], "BF16", err)) return false;
                add_pad_cat(p, dest + "idx_kw", kw, {g.idx_dim, g.idx_heads}, H, 16);
            }
            if (have({a + "indexer.q_input_norm.weight"}) && !p.native.recipes.count(dest + "idx_q_norm")) {
                if (!require_float_src(p, a + "indexer.q_input_norm.weight", err)) return false;
                add_f32(p, dest + "idx_q_norm", a + "indexer.q_input_norm.weight", {(uint64_t) H});
            }
            if (have({a + "indexer.q_input_norm.bias"}) && !p.native.recipes.count(dest + "idx_q_norm_b")) {
                if (!require_float_src(p, a + "indexer.q_input_norm.bias", err)) return false;
                add_f32(p, dest + "idx_q_norm_b", a + "indexer.q_input_norm.bias", {(uint64_t) H});
            }
            if (have({a + "indexer.k_norm.weight"}) && !p.native.recipes.count(dest + "idx_k_norm")) {
                if (!require_float_src(p, a + "indexer.k_norm.weight", err)) return false;
                add_f32(p, dest + "idx_k_norm", a + "indexer.k_norm.weight", {(uint64_t) g.idx_dim});
            }
            if (have({a + "indexer.k_norm.bias"}) && !p.native.recipes.count(dest + "idx_k_norm_b")) {
                if (!require_float_src(p, a + "indexer.k_norm.bias", err)) return false;
                add_f32(p, dest + "idx_k_norm_b", a + "indexer.k_norm.bias", {(uint64_t) g.idx_dim});
            }
            return true;
        };
        for (const Block& blk : g.blocks) {
            const std::string pref = "layers." + std::to_string(blk.layer) + ".";
            const std::string b = "blk." + std::to_string(blk.layer) + ".";
            if (blk.kind == Kind::Mlp) {
                if (have({pref + "ffn_norm.weight"}) && !p.native.recipes.count(b + "ffn_norm")) {
                    if (!require_float_src(p, pref + "ffn_norm.weight", err)) return false;
                    add_f32(p, b + "ffn_norm", pref + "ffn_norm.weight", {(uint64_t) H});
                }
                if (!bind_port(b + "ffn", pref + "ffn_connection")) return false;
                const std::vector<std::string> dense = {pref + "ffn.ffn.w1.weight", pref + "ffn.ffn.w2.weight"};
                if (have_restore(dense) && !p.native.recipes.count(b + "ffn_up")) {
                    if (!bind_restore(dense)) return false;
                    add_restore(p, b + "ffn_up", dense[0], g.n_ff, H);
                    add_restore(p, b + "ffn_down", dense[1], H, g.n_ff);
                }
            } else {
                if (have({pref + "attention_norm.weight"}) && !p.native.recipes.count(b + "attn_norm")) {
                    if (!require_float_src(p, pref + "attention_norm.weight", err)) return false;
                    add_f32(p, b + "attn_norm", pref + "attention_norm.weight", {(uint64_t) H});
                }
                if (!bind_port(b + "attn", pref + "attention_connection")) return false;
                if (blk.kind == Kind::Gdp) {
                    const std::vector<std::string> gdp_in = {
                        pref + "attention.wq.weight", pref + "attention.wk.weight", pref + "attention.wv.weight",
                        pref + "attention.wo_gate.weight"};
                    if (have_all(gdp_in) && !p.native.recipes.count(b + "gdp_in")) {
                        for (const std::string& src : gdp_in)
                            if (!require_format(p, src, "BF16", err)) return false;
                        add_bf16_raw_cat(p, b + "gdp_in", gdp_in, {conv_q, conv_k, conv_v, gdp_out}, H);
                    }
                    const std::vector<std::string> gdp_ab = {pref + "attention.w_decay.weight",
                                                             pref + "attention.w_beta.weight"};
                    if (have_all(gdp_ab) && !p.native.recipes.count(b + "gdp_ab")) {
                        for (const std::string& src : gdp_ab)
                            if (!require_format(p, src, "BF16", err)) return false;
                        add_pad_cat(p, b + "gdp_ab", gdp_ab, {g.gdp.heads, g.gdp.heads * g.gdp.n}, H, 0);
                    }
                    const std::vector<std::string> conv = {pref + "attention.q_conv1d.weight",
                                                           pref + "attention.k_conv1d.weight",
                                                           pref + "attention.v_conv1d.weight"};
                    if (have_all(conv) && !p.native.recipes.count(b + "gdp_conv")) {
                        for (const std::string& src : conv)
                            if (!require_float_src(p, src, err)) return false;
                        add_conv(p, b + "gdp_conv", conv, {conv_q, conv_k, conv_v}, g.gdp.conv);
                    }
                    if (have({pref + "attention.decay.A_log"}) && !p.native.recipes.count(b + "gdp_a_log")) {
                        if (!require_float_src(p, pref + "attention.decay.A_log", err)) return false;
                        add_f32(p, b + "gdp_a_log", pref + "attention.decay.A_log", {(uint64_t) g.gdp.heads});
                    }
                    if (have({pref + "attention.decay.dt_bias"}) && !p.native.recipes.count(b + "gdp_dt_bias")) {
                        if (!require_float_src(p, pref + "attention.decay.dt_bias", err)) return false;
                        add_f32(p, b + "gdp_dt_bias", pref + "attention.decay.dt_bias", {(uint64_t) g.gdp.heads});
                    }
                    if (have({pref + "attention.o_norm.weight"}) && !p.native.recipes.count(b + "gdp_norm")) {
                        if (!require_float_src(p, pref + "attention.o_norm.weight", err)) return false;
                        add_f32(p, b + "gdp_norm", pref + "attention.o_norm.weight", {(uint64_t) gdp_out});
                    }
                    if (have({pref + "attention.wo.weight"}) && !p.native.recipes.count(b + "gdp_out")) {
                        if (!require_format(p, pref + "attention.wo.weight", "BF16", err)) return false;
                        add_bf16(p, b + "gdp_out", pref + "attention.wo.weight", {(uint64_t) gdp_out, (uint64_t) H});
                    }
                } else if (!bind_sdsa(b, pref)) {
                    return false;
                }
            }
            if (blk.moe >= 0 && !bind_moe(b, pref, true)) return false;
        }
        if (g.mtp_layers > 0) {
            if (have({"mtp_norm_e.weight"}) && !p.native.recipes.count("mtp.enorm")) {
                if (!require_float_src(p, "mtp_norm_e.weight", err)) return false;
                add_f32(p, "mtp.enorm", "mtp_norm_e.weight", {(uint64_t) H});
            }
            if (have({"mtp_norm_h.weight"}) && !p.native.recipes.count("mtp.hnorm")) {
                if (!require_float_src(p, "mtp_norm_h.weight", err)) return false;
                add_f32(p, "mtp.hnorm", "mtp_norm_h.weight", {(uint64_t) H});
            }
            if (have({"mtp_norm.weight"}) && !p.native.recipes.count("mtp.norm")) {
                if (!require_float_src(p, "mtp_norm.weight", err)) return false;
                add_f32(p, "mtp.norm", "mtp_norm.weight", {(uint64_t) H});
            }
            if (have_restore({"mtp_linear.weight"}) && !p.native.recipes.count("mtp.eh_proj")) {
                if (!bind_restore({"mtp_linear.weight"})) return false;
                add_restore(p, "mtp.eh_proj", "mtp_linear.weight", H, 2 * H);
            }
            if (have({"mtp_layers.0.attention_norm.weight"}) && !p.native.recipes.count("mtp.attn_norm")) {
                if (!require_float_src(p, "mtp_layers.0.attention_norm.weight", err)) return false;
                add_f32(p, "mtp.attn_norm", "mtp_layers.0.attention_norm.weight", {(uint64_t) H});
            }
            if (!bind_sdsa("mtp.", "mtp_layers.0.")) return false;
            if (!bind_moe("mtp.", "mtp_layers.0.", false)) return false;
        }
        return true;
    };

    for (const std::string& name : p.native.load_order) {
        if (!p.native.src.count(name)) {
            err = "KIR tensor missing: " + name;
            return false;
        }
    }
    // The complete order was validated before binding. Each destination
    // depends on a fixed group of names, independent of unrelated experts.
    if (!bind_recipes()) return false;
    auto need_dest = [&](const std::string& name) {
        if (p.native.recipes.count(name)) return true;
        err = "layout identity mismatch: load_order did not bind " + name;
        return false;
    };
    auto need_port = [&](const std::string& dest) {
        return need_dest(dest + "_read") && need_dest(dest + "_write") && need_dest(dest + "_retain");
    };
    auto need_sdsa = [&](const std::string& b) {
        return need_dest(b + "attn_qkv") && need_dest(b + "attn_out") && need_dest(b + "idx_q") &&
               need_dest(b + "idx_kw") && need_dest(b + "idx_q_norm") && need_dest(b + "idx_q_norm_b") &&
               need_dest(b + "idx_k_norm") && need_dest(b + "idx_k_norm_b");
    };
    auto need_moe = [&](const std::string& b, bool wide) {
        if (!need_dest(b + "ffn_norm") || !need_dest(b + "moe_norm") || !need_dest(b + "moe_router") ||
            !need_dest(b + "moe_router_bias") || !need_dest(b + "moe_lat_down") ||
            !need_dest(b + "moe_lat_norm") || !need_dest(b + "moe_lat_up") || !need_dest(b + "shexp_up") ||
            !need_dest(b + "shexp_down"))
            return false;
        if (wide && (!need_port(b + "ffn") || !need_dest(b + "moe_read"))) return false;
        return true;
    };
    if (!need_dest("token_embd") || !need_dest("output") || !need_dest("output_norm") || !need_dest("readout"))
        return false;
    for (const Block& blk : g.blocks) {
        const std::string b = "blk." + std::to_string(blk.layer) + ".";
        if (blk.kind == Kind::Mlp) {
            if (!need_dest(b + "ffn_norm") || !need_port(b + "ffn") || !need_dest(b + "ffn_up") ||
                !need_dest(b + "ffn_down"))
                return false;
        } else {
            if (!need_dest(b + "attn_norm") || !need_port(b + "attn")) return false;
            if (blk.kind == Kind::Gdp) {
                if (!need_dest(b + "gdp_in") || !need_dest(b + "gdp_ab") || !need_dest(b + "gdp_conv") ||
                    !need_dest(b + "gdp_a_log") || !need_dest(b + "gdp_dt_bias") || !need_dest(b + "gdp_norm") ||
                    !need_dest(b + "gdp_out"))
                    return false;
            } else if (!need_sdsa(b)) {
                return false;
            }
        }
        if (blk.moe >= 0 && !need_moe(b, true)) return false;
    }
    if (g.mtp_layers > 0 &&
        (!need_dest("mtp.enorm") || !need_dest("mtp.hnorm") || !need_dest("mtp.norm") ||
         !need_dest("mtp.eh_proj") || !need_dest("mtp.attn_norm") || !need_sdsa("mtp.") ||
         !need_moe("mtp.", false)))
        return false;
    return true;
}

bool restore_matrix(const NativeTensor& w, const NativeTensor& s, int64_t rows, int64_t cols, int64_t group,
                    std::vector<uint8_t>& out, std::string& err) {
    if (group <= 0) group = 32;
    if (w.dtype != "BF16" || s.dtype != "F32" || cols % group) {
        err = "restore expects BF16 weight and F32 qscale";
        return false;
    }
    std::vector<uint16_t> wb((size_t) rows * (size_t) cols);
    std::vector<float> sb((size_t) rows * (size_t) (cols / group));
    if (!pread_all(w.shard, w.offset, wb.data(), w.bytes, err)) return false;
    if (!pread_all(s.shard, s.offset, sb.data(), s.bytes, err)) return false;
    out.resize((size_t) rows * (size_t) cols * 2);
    auto* dst = reinterpret_cast<uint16_t*>(out.data());
    std::atomic<bool> bad{false};
    const auto restore_rows = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1 && !bad.load(std::memory_order_relaxed); ++r) {
            for (int64_t c0 = 0; c0 < cols; c0 += group) {
                const float scale = sb[(size_t) r * (size_t) (cols / group) + (size_t) (c0 / group)];
                int exp = 0;
                const float frac = std::frexp(scale, &exp);
                if (!(scale > 0) || !std::isfinite(scale) || frac != 0.5f) {
                    bad.store(true, std::memory_order_relaxed);
                    return;
                }
                for (int i = 0; i < group; ++i) {
                    const float v = bf16_to_f32(wb[(size_t) r * (size_t) cols + (size_t) (c0 + i)]);
                    dst[(size_t) r * (size_t) cols + (size_t) (c0 + i)] = f32_to_bf16(round_e4m3(v / scale) * scale);
                }
            }
        }
    };
    unsigned workers = std::thread::hardware_concurrency();
    if (workers < 1) workers = 1;
    if (rows < 64 || workers == 1) {
        restore_rows(0, rows);
    } else {
        if ((int64_t) workers > rows) workers = (unsigned) rows;
        std::vector<std::thread> pool;
        pool.reserve(workers);
        const int64_t chunk = (rows + (int64_t) workers - 1) / (int64_t) workers;
        for (unsigned t = 0; t < workers; ++t) {
            const int64_t r0 = (int64_t) t * chunk;
            const int64_t r1 = std::min(rows, r0 + chunk);
            if (r0 >= r1) break;
            pool.emplace_back(restore_rows, r0, r1);
        }
        for (std::thread& th : pool) th.join();
    }
    if (bad.load(std::memory_order_relaxed)) {
        err = "qscale_weight is not a positive power of two";
        return false;
    }
    return true;
}

void mxfp4_rows_ggml(const uint8_t* codes, const uint8_t* scales, int rows, int cols, uint8_t* out,
                     bool remap_nibbles) {
    const int half = cols / 2, nb = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rc = codes + (size_t) r * half;
        const uint8_t* rs = scales + (size_t) r * nb;
        uint8_t* ro = out + (size_t) r * nb * 17;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = ro + b * 17;
            blk[0] = rs[b];
            uint8_t remapped[16];
            const uint8_t* c = rc + b * 16;
            if (remap_nibbles) {
                for (int i = 0; i < 16; ++i)
                    remapped[i] = (uint8_t) (((c[i] & 0x0F) << 4) | (c[i] >> 4));
                c = remapped;
            }
            uint64_t lo = 0, hi = 0;
            std::memcpy(&lo, c, 8);
            std::memcpy(&hi, c + 8, 8);
            const uint64_t m = 0x0F0F0F0F0F0F0F0Full;
            const uint64_t ev = (lo & m) | ((hi & m) << 4);
            const uint64_t od = ((lo >> 4) & m) | (hi & (m << 4));
            uint8_t* q = blk + 1;
            for (int i = 0; i < 8; ++i) {
                const uint8_t e = (uint8_t) (ev >> (8 * i));
                const uint8_t o = (uint8_t) (od >> (8 * i));
                q[i * 2] = e;
                q[i * 2 + 1] = o;
            }
        }
    }
}

}  // namespace

bool native_fsync_path(const std::string& path, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0 || ::fsync(fd) != 0) {
        if (fd >= 0) ::close(fd);
        err = "cannot sync " + path;
        return false;
    }
    ::close(fd);
    return true;
}

void native_fsync_dir(const std::string& dir) {
    const int fd = ::open(dir.c_str(), O_RDONLY);
    if (fd < 0) return;
    ::fsync(fd);
    ::close(fd);
}

bool is_official_dir(const std::string& path) {
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return false;
    if (kestrel::is_converted_only_pack(path) &&
        kestrel::kestrel_pack_family(path) == "nano-mxfp4")
        return fs::is_regular_file(fs::path(path) / "params.json", ec) &&
               fs::is_regular_file(fs::path(path) / "tekken.json", ec);
    for (const char* name : kOfficial)
        if (!fs::is_regular_file(fs::path(path) / name, ec)) return false;
    return true;
}

bool open_native(const std::string& path, Pack& p, std::string& err) {
    p = Pack{};
    if (is_exl3_dir(path)) return open_exl3(path, p, err);
    if (!is_official_dir(path)) {
        err = path + ": not an official Nano directory";
        return false;
    }
    if (!verify_native_plan(path, err)) return false;
    const kestrel::startup::Stage binding{"native_parse_bind"};
    kestrel::LayoutMapping mapping;
    std::filesystem::path cache;
    if (const char* env = std::getenv("KESTREL_CACHE"); env && *env) cache = env;
    if (!kestrel::load_layout_mapping(path, cache, mapping, err)) return false;
    kestrel::PlanDefaults defaults;
    if (!kestrel::load_kplan_defaults(path, cache, defaults, err)) return false;
    if (defaults.mapping != mapping.name || defaults.rewrite != "none") {
        err = "layout identity mismatch: kplan defaults do not match the recorded mapping";
        return false;
    }
    kestrel::SelectedKernel selected;
    if (!kestrel::select_kplan_kernel(defaults, selected, err)) return false;
    if (selected.family != "mistral5") {
        err = "unimplemented kernel default: " + selected.kernel;
        return false;
    }
    p.native.kernel = selected.kernel;
    p.native.experts_kernel = selected.kernels["experts"];
    p.native.projections_kernel = selected.kernels["projections"];
    p.native.gdp_kernel = selected.kernels["gdp"];
    p.native.output_kernel = selected.kernels["output"];
    p.native.restore_kernel = selected.kernels["restore"];
    p.native.mapping = mapping.name;
    p.native.nibble_pairing = mapping.nibble_pairing;
    p.native.remap_nibbles = mapping.remap_nibbles;
    p.native.group_values = mapping.group_values;
    p.native.load_order = mapping.load_order;
    p.native.source_order = mapping.source_order;
    p.native.expert_roles = mapping.expert_roles;
    p.native.concat_sources = mapping.concat_sources;
    for (const auto& entry : fs::directory_iterator(path)) {
        if (entry.path().extension() == ".basalt") {
            err = "refusing .basalt pack";
            return false;
        }
    }
    std::string text;
    if (!read_file(fs::path(path) / "params.json", text, err)) return false;
    core::Json prm;
    if (!core::parse_json(text.data(), text.size(), prm, err) || !prm.is_object()) {
        err = "params.json: " + err;
        return false;
    }
    if (!fill_geometry(prm, p.geo, err)) return false;
    p.native.root = path;
    p.native_mode = true;
    if (!index_shards(path, p.native, err)) return false;
    std::map<std::string, kestrel::KirTensor> kir_tensors;
    if (!kestrel::load_kir_content_id(path, cache, p.native.content_id, err)) return false;
    if (!kestrel::load_kir_tensors(path, cache, kir_tensors, err)) return false;
    if (!map_kir_tensors(path, p.native, kir_tensors, err)) return false;
    std::vector<std::string> visited;
    if (!kestrel::follow_kir_load_order(path, mapping, kir_tensors, visited, err)) return false;
    p.native.load_order = visited;
    basalt::log::info("basalt mistral5", "native load: KIR load_order %zu tensors, first %s",
                      visited.size(), visited.front().c_str());
    basalt::log::info("basalt mistral5", "native kernel: %s experts=%s projections=%s restore=%s",
                      p.native.kernel.c_str(), p.native.experts_kernel.c_str(),
                      p.native.projections_kernel.c_str(), p.native.restore_kernel.c_str());

    const Geometry& g = p.geo;
    const kestrel::LoadOrderIndex order(p.native.load_order);
    if (!assemble_from_load_order(p, order, err)) return false;
    basalt::log::info("basalt mistral5", "native assemble: bound dest tensors from KIR load_order");
    if (g.vision) add_vision(p, g);
    struct ConcatHash {
        size_t operator()(const std::vector<std::string>& names) const {
            size_t h = 0;
            for (const auto& name : names) h = h * 31 + std::hash<std::string>{}(name);
            return h;
        }
    };
    const std::unordered_set<std::vector<std::string>, ConcatHash> concats(
        p.native.concat_sources.begin(), p.native.concat_sources.end());
    for (const auto& [name, rec] : p.native.recipes) {
        for (const std::string& src : rec.srcs) {
            if (!need_src(p, src, err)) return false;
            if (!p.native.load_order.empty() && !order.contains(src)) {
                err = "layout identity mismatch: load_order missing " + src;
                return false;
            }
            const auto src_it = p.native.src.find(src);
            if (src_it == p.native.src.end()) {
                err = "KIR tensor missing: " + src;
                return false;
            }
            if (rec.kind == NativeRecipe::Kind::Restore && src_it->second.format != "BF16+FP8-qscale") {
                err = "layout identity mismatch: " + src + " is not BF16+FP8-qscale";
                return false;
            }
        }
        if (rec.srcs.size() > 1 && !p.native.concat_sources.empty() && name.rfind("v.", 0) != 0) {
            if (!order.ordered(rec.srcs) || !concats.count(rec.srcs)) {
                err = "layout identity mismatch: concat order for " + name;
                return false;
            }
        }
        if (rec.kind == NativeRecipe::Kind::Restore) {
            for (const std::string& src : rec.srcs) {
                const std::string scale = src.substr(0, src.size() - 6) + "qscale_weight";
                if (src.size() < 6 || src.substr(src.size() - 6) != "weight" || !need_src(p, scale, err)) {
                    if (err.empty()) err = "missing qscale for " + src;
                    return false;
                }
                const auto scale_it = p.native.src.find(scale);
                if (scale_it == p.native.src.end() || scale_it->second.format != "F32-pow2") {
                    err = "layout identity mismatch: " + scale + " is not F32-pow2 sidecar";
                    return false;
                }
            }
        }
    }
    if (p.native.expert_roles != std::vector<std::string>{"w1", "w2"}) {
        err = "layout identity mismatch: expert blob roles";
        return false;
    }
    if (p.native.mapping != "official-nano-mxfp4-low-nibble" &&
        p.native.mapping != "remap-mxfp4-high-nibble") {
        err = "layout identity mismatch: no native mapping";
        return false;
    }
    const uint64_t up_row = (uint64_t) g.n_latent / 32 * 17;
    const uint64_t d_row = (uint64_t) g.n_ff_exp / 32 * 17;
    const uint64_t blob = (uint64_t) g.n_ff_exp * up_row + (uint64_t) g.n_latent * d_row;
    const int layers = g.n_moe + (g.mtp_layers > 0 ? 1 : 0);
    p.experts.assign((size_t) layers, ExpertLayer{});
    uint64_t off = 0;
    for (int l = 0; l < layers; ++l) {
        ExpertLayer layer;
        layer.gu_type = kTypeMxfp4;
        layer.d_type = kTypeMxfp4;
        layer.offset = off;
        layer.blob_bytes = blob;
        p.experts[(size_t) l] = std::move(layer);
        off += blob * (uint64_t) g.n_expert;
    }
    p.experts_range = core::FileRange();
    std::vector<int> moe_layers;
    for (const Block& b : g.blocks)
        if (b.moe >= 0) moe_layers.push_back(b.layer);
    if (g.mtp_layers > 0) moe_layers.push_back(-1);
    const std::string expect_w = p.native.nibble_pairing == "high-nibble-even"
        ? "mxfp4-adjacent-sidecar-high-nibble" : "mxfp4-adjacent-sidecar";
    for (int layer : moe_layers) {
        const std::string pref = layer < 0 ? "mtp_layers.0." : "layers." + std::to_string(layer) + ".";
        for (int e = 0; e < g.n_expert; ++e) {
            for (const std::string& role_name : p.native.expert_roles) {
                const std::string wn = pref + "experts." + std::to_string(e) + "." + role_name + ".weight";
                const std::string sn = pref + "experts." + std::to_string(e) + "." + role_name + ".weight_scale";
                const auto w = p.native.src.find(wn), s = p.native.src.find(sn);
                if (w == p.native.src.end() || s == p.native.src.end()) {
                    err = "missing expert tensor " + wn;
                    return false;
                }
                if (w->second.format != "MXFP4-E2M1" || s->second.format != "UE8M0" ||
                    w->second.layout_path != expect_w || s->second.layout_path != "ue8m0-sidecar") {
                    err = "layout identity mismatch: expert packing for " + wn;
                    return false;
                }
                if (!order.contains(wn) || !order.contains(sn)) {
                    err = "layout identity mismatch: load_order missing " + wn;
                    return false;
                }
            }
        }
    }
    binding.finish(kestrel::unpinned_weights_env() ? "nano_unpinned" : "nano_mxfp4");
    return true;
}

bool native_realize(const Pack& p, const std::string& name, std::vector<uint8_t>& out, std::string& err) {
    if (p.native_exl3_kernel()) return native_exl3_realize(p, name, out, err);
    auto it = p.native.recipes.find(name);
    if (it == p.native.recipes.end()) {
        err = name + " is missing from the official recipe";
        return false;
    }
    const NativeRecipe& rec = it->second;
    auto src = [&](const std::string& n) -> const NativeTensor* {
        auto s = p.native.src.find(n);
        return s == p.native.src.end() ? nullptr : &s->second;
    };
    if (rec.kind == NativeRecipe::Kind::Copy) {
        const NativeTensor* t = src(rec.srcs[0]);
        if (!t) {
            err = "missing " + rec.srcs[0];
            return false;
        }
        out.resize(t->bytes);
        return pread_all(t->shard, t->offset, out.data(), t->bytes, err);
    }
    if (rec.kind == NativeRecipe::Kind::Bf16ToF32) {
        const NativeTensor* t = src(rec.srcs[0]);
        if (!t) {
            err = "missing " + rec.srcs[0];
            return false;
        }
        if (t->dtype == "F32") {
            out.resize(t->bytes);
            return pread_all(t->shard, t->offset, out.data(), t->bytes, err);
        }
        if (t->dtype != "BF16" || t->bytes % 2) {
            err = rec.srcs[0] + " is not BF16/F32";
            return false;
        }
        std::vector<uint16_t> raw(t->bytes / 2);
        if (!pread_all(t->shard, t->offset, raw.data(), t->bytes, err)) return false;
        out.resize(raw.size() * 4);
        auto* dst = reinterpret_cast<float*>(out.data());
        for (size_t i = 0; i < raw.size(); ++i) dst[i] = bf16_to_f32(raw[i]);
        return true;
    }
    if (rec.kind == NativeRecipe::Kind::Cat || rec.kind == NativeRecipe::Kind::PadCat) {
        out.clear();
        int64_t rows = 0;
        for (size_t i = 0; i < rec.srcs.size(); ++i) {
            const NativeTensor* t = src(rec.srcs[i]);
            if (!t || t->dtype != "BF16") {
                err = rec.srcs[i] + " is not BF16";
                return false;
            }
            const size_t at = out.size();
            out.resize(at + t->bytes);
            if (!pread_all(t->shard, t->offset, out.data() + at, t->bytes, err)) return false;
            rows += rec.rows[i];
        }
        if (rec.kind == NativeRecipe::Kind::PadCat && rec.pad_to) {
            const int64_t padded = (rows + rec.pad_to - 1) / rec.pad_to * rec.pad_to;
            out.resize(out.size() + (size_t) (padded - rows) * (size_t) rec.cols * 2, 0);
        }
        return true;
    }
    if (rec.kind == NativeRecipe::Kind::ConvF32) {
        out.clear();
        for (const std::string& n : rec.srcs) {
            const NativeTensor* t = src(n);
            if (!t) {
                err = "missing " + n;
                return false;
            }
            std::vector<uint8_t> raw;
            if (t->dtype == "F32") {
                raw.resize(t->bytes);
                if (!pread_all(t->shard, t->offset, raw.data(), t->bytes, err)) return false;
            } else if (t->dtype == "BF16" && t->bytes % 2 == 0) {
                std::vector<uint16_t> half(t->bytes / 2);
                if (!pread_all(t->shard, t->offset, half.data(), t->bytes, err)) return false;
                raw.resize(half.size() * 4);
                auto* dst = reinterpret_cast<float*>(raw.data());
                for (size_t i = 0; i < half.size(); ++i) dst[i] = bf16_to_f32(half[i]);
            } else {
                err = n + " is not BF16/F32";
                return false;
            }
            out.insert(out.end(), raw.begin(), raw.end());
        }
        return true;
    }
    if (rec.kind == NativeRecipe::Kind::Restore) {
        out.clear();
        for (size_t i = 0; i < rec.srcs.size(); ++i) {
            const NativeTensor* w = src(rec.srcs[i]);
            const std::string scale = rec.srcs[i].substr(0, rec.srcs[i].size() - 6) + "qscale_weight";
            const NativeTensor* s = src(scale);
            if (!w || !s) {
                err = "missing restore source " + rec.srcs[i];
                return false;
            }
            std::vector<uint8_t> part;
            if (!restore_matrix(*w, *s, rec.rows[i], rec.cols, p.native.group_values, part, err)) return false;
            out.insert(out.end(), part.begin(), part.end());
        }
        return true;
    }
    err = "unknown native recipe";
    return false;
}

bool native_materialize_dense(Pack& p, const std::string& dest, std::string& err) {
    if (p.native_exl3_kernel()) return native_exl3_materialize_dense(p, dest, err);
    const kestrel::startup::Stage cache_time{"dense_cache"};
    const std::string idx_path = dest + ".idx";
    uint64_t expect = 0;
    for (const auto& [name, t] : p.tensors) expect += t.bytes;
    struct stat st {};
    std::ifstream idx(idx_path);
    const bool idx_open = static_cast<bool>(idx);
    std::string idx_text;
    if (idx_open) idx_text.assign(std::istreambuf_iterator<char>(idx), std::istreambuf_iterator<char>());
    const std::string stamp_path = dest + ".mapping";
    const std::string identity = std::string("native-dense-mxfp4-v1\n") + p.native.kernel + "\n" +
                                 p.native.mapping + "\n" + p.native.content_id + "\n";
    const std::string legacy_identity = std::string("native-dense-mxfp4-v1\n") + p.native.kernel + "\n" +
                                        p.native.mapping + "\n";
    std::ifstream stamp(stamp_path);
    std::string recorded;
    if (stamp) recorded.assign(std::istreambuf_iterator<char>(stamp), std::istreambuf_iterator<char>());
    const bool stamp_ok = recorded == identity ||
                          (!kestrel::unpinned_weights_env() && recorded == legacy_identity);
    const bool identity_ok = idx_open && stamp_ok && kestrel::native_dense_index_matches(
        idx_text, p.native.content_id, ::stat(dest.c_str(), &st) == 0 ? (uint64_t) st.st_size : 0, expect);
    // Official pinned Nano may still reuse a pre-identity cache, but only when the
    // legacy index file is readable. A missing index rematerializes instead of failing short.
    const bool legacy_ok = idx_open && stamp_ok && !kestrel::unpinned_weights_env() &&
                           idx_text.rfind("identity ", 0) != 0 &&
                           ::stat(dest.c_str(), &st) == 0 && (uint64_t) st.st_size == expect && expect > 0;
    if ((identity_ok || legacy_ok) && expect > 0) {
        std::istringstream rows(idx_text);
        std::string name;
        uint64_t off = 0, bytes = 0;
        size_t seen = 0;
        if (identity_ok) rows >> name >> name;  // skip "identity" and the content_id
        while (rows >> name >> off >> bytes) {
            auto it = p.tensors.find(name);
            if (it == p.tensors.end() || it->second.bytes != bytes || off + bytes > expect) {
                err = "native dense index does not match " + name;
                return false;
            }
            it->second.offset = off;
            ++seen;
        }
        if (seen == p.tensors.size()) {
            basalt::log::info("basalt mistral5", "native dense image reused, %llu bytes", (unsigned long long) expect);
            cache_time.finish("reuse");
            return true;
        }
        err = "native dense index is short";
        return false;
    }
    basalt::log::info("basalt mistral5", "native dense image: writing %llu bytes once", (unsigned long long) expect);
    const std::string tmp = dest + ".tmp";
    const int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) {
        err = "cannot write native dense image";
        return false;
    }
    uint64_t off = 0;
    std::ofstream out_idx(idx_path + ".tmp");
    if (!out_idx) {
        ::close(fd);
        err = "cannot write native dense index";
        return false;
    }
    if (p.native.content_id.size() != 64) {
        ::close(fd);
        err = "native Nano content_id is missing";
        return false;
    }
    out_idx << "identity " << p.native.content_id << '\n';
    for (auto& [name, t] : p.tensors) {
        std::vector<uint8_t> host;
        if (!native_realize(p, name, host, err) || host.size() != t.bytes) {
            ::close(fd);
            if (err.empty()) err = name + " native realize size mismatch";
            return false;
        }
        if (::pwrite(fd, host.data(), host.size(), (off_t) off) != (ssize_t) host.size()) {
            ::close(fd);
            err = "short write of native dense image";
            return false;
        }
        t.offset = off;
        out_idx << name << ' ' << off << ' ' << t.bytes << '\n';
        off += t.bytes;
        if ((off & ((64ull << 20) - 1)) < t.bytes)
            basalt::log::info("basalt mistral5", "native dense image %llu / %llu", (unsigned long long) off,
                              (unsigned long long) expect);
    }
    if (::fsync(fd) != 0) {
        ::close(fd);
        err = "cannot sync native dense image";
        return false;
    }
    ::close(fd);
    out_idx.flush();
    if (!out_idx) {
        err = "cannot write native dense index";
        return false;
    }
    out_idx.close();
    if (!native_fsync_path(idx_path + ".tmp", err)) return false;
    std::error_code ec;
    fs::rename(tmp, dest, ec);
    if (ec) {
        err = "cannot publish native dense image";
        return false;
    }
    fs::rename(idx_path + ".tmp", idx_path, ec);
    if (ec) {
        err = "cannot publish native dense index";
        return false;
    }
    std::ofstream stamp_out(stamp_path);
    stamp_out << identity;
    stamp_out.flush();
    if (!stamp_out) {
        err = "cannot write native dense mapping";
        return false;
    }
    stamp_out.close();
    if (!native_fsync_path(stamp_path, err)) return false;
    native_fsync_dir(fs::path(dest).parent_path().string());
    basalt::log::info("basalt mistral5", "native dense image durable, %llu bytes", (unsigned long long) expect);
    cache_time.finish("build");
    return true;
}

std::string native_engine_cache_root(const std::string& path) {
    const bool packed = path.ends_with(".kestrel") || fs::is_regular_file(fs::path(path) / "kestrel.manifest");
    if (kestrel::unpinned_weights_env() && !packed) {
        const char* cache = std::getenv("KESTREL_CACHE");
        return cache ? cache : "";
    }
    const char* home = std::getenv("HOME");
    return std::string(home ? home : ".") + "/.kestrel";
}

std::string expert_cache_identity(const Pack& p) {
    std::string roles;
    for (size_t i = 0; i < p.native.expert_roles.size(); ++i) {
        if (i) roles += ',';
        roles += p.native.expert_roles[i];
    }
    return p.native.mapping + "\n" + p.native.nibble_pairing + "\n" +
           (p.native.remap_nibbles ? "remap" : "keep") + "\n" +
           std::to_string(p.native.group_values) + "\n" + roles + "\n" +
           p.native.content_id + "\n";
}

std::shared_ptr<core::DownImage> native_expert_image(const Pack& p, const std::string& dest, std::string& err) {
    const Geometry& g = p.geo;
    const int layers = (int) p.experts.size();
    if (!p.native_bf16_kernel() || p.native.content_id.empty() || !layers || g.n_expert <= 0) {
        err = "missing native MXFP4 expert configuration";
        return {};
    }
    const uint64_t stride = p.experts.front().blob_bytes;
    for (int l = 0; l < layers; ++l) {
        const auto& layer = p.experts[l];
        if (layer.has_per_expert() || layer.blob_bytes != stride ||
            layer.offset != uint64_t(l) * stride * g.n_expert) {
            err = "unexpected native MXFP4 expert layout";
            return {};
        }
    }
    // The model can refer to the input through an alias (including a
    // symlinked directory). Never replace a shard, pack image or its mapping.
    std::unordered_set<std::string> shards;
    for (const auto& [name, t] : p.native.src) shards.insert(t.shard);
    for (const auto& shard : shards) {
        struct stat source{};
        if (::stat(shard.c_str(), &source)) {
            err = "cannot identify native expert source";
            return {};
        }
        for (const auto& target : {dest, dest + ".mapping"}) {
            struct stat st{};
            if (!::stat(target.c_str(), &st) && st.st_dev == source.st_dev && st.st_ino == source.st_ino) {
                err = "native expert cache aliases model source";
                return {};
            }
        }
    }
    if (fs::exists(fs::path(dest).parent_path() / "kestrel.manifest")) {
        err = "native expert cache inside a model pack";
        return {};
    }
    std::vector<int> moe_layers;
    for (const Block& b : g.blocks)
        if (b.moe >= 0) moe_layers.push_back(b.layer);
    if (g.mtp_layers > 0) moe_layers.push_back(-1);
    if ((int) moe_layers.size() < layers) {
        err = "native expert layer map is short";
        return {};
    }
    // Used both by initial materialization and by an in-flight digest repair.
    auto read = [&p, moe_layers = std::move(moe_layers), order = kestrel::LoadOrderIndex(p.native.load_order)]
                (int li, int e, uint8_t* blob, std::string& err) {
        const Geometry& g = p.geo;
        const int up_rows = g.n_ff_exp, up_cols = g.n_latent, dn_rows = g.n_latent, dn_cols = g.n_ff_exp;
        std::vector<uint8_t> codes, scales;
        const std::string pref = moe_layers[(size_t) li] < 0 ? "mtp_layers.0." : "layers." + std::to_string(moe_layers[(size_t) li]) + ".";
        size_t at = 0;
        for (const std::string& role_name : p.native.expert_roles) {
            const bool up = role_name == "w1";
            const int rows = up ? up_rows : dn_rows, cols = up ? up_cols : dn_cols;
            const std::string wn = pref + "experts." + std::to_string(e) + "." + role_name + ".weight";
            const std::string sn = pref + "experts." + std::to_string(e) + "." + role_name + ".weight_scale";
            auto w = p.native.src.find(wn), s = p.native.src.find(sn);
            if (w == p.native.src.end() || s == p.native.src.end()) {
                err = "missing expert tensor " + wn;
                return false;
            }
            if (w->second.format != "MXFP4-E2M1" || s->second.format != "UE8M0") {
                err = "layout identity mismatch: expert packing for " + wn;
                return false;
            }
            const std::string expect_w = p.native.nibble_pairing == "high-nibble-even"
                ? "mxfp4-adjacent-sidecar-high-nibble" : "mxfp4-adjacent-sidecar";
            if (w->second.layout_path != expect_w || s->second.layout_path != "ue8m0-sidecar") {
                err = "layout identity mismatch: expert layout path for " + wn;
                return false;
            }
            if (!order.contains(wn) || !order.contains(sn)) {
                err = "layout identity mismatch: load_order missing " + wn;
                return false;
            }
            codes.resize(w->second.bytes);
            scales.resize(s->second.bytes);
            if (!pread_all(w->second.shard, w->second.offset, codes.data(), codes.size(), err) ||
                !pread_all(s->second.shard, s->second.offset, scales.data(), scales.size(), err)) {
                return false;
            }
            mxfp4_rows_ggml(codes.data(), scales.data(), rows, cols, blob + at,
                            p.native.remap_nibbles);
            at += (size_t) rows * (size_t) (cols / p.native.group_values) * 17;
        }
        return true;
    };
    core::ExpertCacheScope scope;
#if defined(__linux__)
    if (fs::path(dest).filename() == "native-experts-" + p.native.content_id + ".bin") {
        scope.root = native_engine_cache_root(p.native.root);
        if (scope.root.empty()) {
            err = "missing native engine cache directory";
            return {};
        }
        scope.content_id = p.native.content_id;
        scope.model_layers = g.n_moe + (g.mtp_layers > 0 ? 1 : 0);
        scope.sources.assign(shards.begin(), shards.end());
    }
#endif
    return std::make_shared<core::DownImage>(dest, expert_cache_identity(p), layers, g.n_expert, g.n_latent,
                                             g.n_ff_exp, stride, std::move(read), std::move(scope));
}

bool native_write_experts(const Pack& p, const std::string& dest, std::string& err) {
    if (p.native_exl3_kernel()) return native_exl3_write_experts(p, dest, err);
    auto image = native_expert_image(p, dest, err);
    return image && image->open(false, err);
}

}  // namespace basalt::models::mistral5
