// Official Nano native loader. Projection weights keep official BF16 bits and FP32 qscale_weight;
// restore follows Kestrel scaled() (divide, E4M3 round, multiply) and then stores BF16 for the BF16 GEMM.
#include "models/mistral5/native_pack.hpp"
#include "models/mistral5/native_plan.hpp"
#include "plan.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"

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
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {
namespace fs = std::filesystem;
namespace {

constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp4 = 39;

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

bool index_shards(const fs::path& root, NativeIndex& ix, std::string& err) {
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
    std::map<std::string, NativeTensor> mapped;
    for (const auto& [name, rec] : kir) {
        const auto live = ix.src.find(name);
        if (live == ix.src.end()) {
            err = "KIR tensor missing from official shards: " + name;
            return false;
        }
        const NativeTensor& got = live->second;
        const std::string shard = fs::path(got.shard).filename().string();
        if (shard != rec.shard || got.dtype != rec.dtype || got.shape != rec.shape || got.offset != rec.offset ||
            got.bytes != rec.size) {
            err = "KIR tensor mismatch: " + name;
            return false;
        }
        NativeTensor mapped_rec;
        mapped_rec.shard = (root / rec.shard).string();
        mapped_rec.dtype = rec.dtype;
        mapped_rec.shape = rec.shape;
        mapped_rec.offset = rec.offset;
        mapped_rec.bytes = rec.size;
        mapped.emplace(name, std::move(mapped_rec));
    }
    for (const auto& [name, _] : ix.src) {
        if (!kir.count(name)) {
            err = "official tensor missing from model.kir: " + name;
            return false;
        }
    }
    ix.src = std::move(mapped);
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

void add_sdsa(Pack& p, const std::string& b, const std::string& prefix, const Geometry& g) {
    const int64_t H = g.n_embd, q_rows = (int64_t) g.n_head * g.head_dim;
    const std::string a = prefix + "attention.";
    add_restore_cat(p, b + "attn_qkv", {a + "wq.weight", a + "wk.weight", a + "wv.weight"},
                    {q_rows, g.head_dim, g.head_dim}, H);
    add_restore(p, b + "attn_out", a + "wo.weight", H, q_rows);
    add_restore(p, b + "idx_q", a + "indexer.wq_b.weight", (int64_t) g.idx_heads * g.idx_dim, H);
    add_pad_cat(p, b + "idx_kw", {a + "indexer.wk.weight", a + "indexer.weights_proj.weight"},
                {g.idx_dim, g.idx_heads}, H, 16);
    add_f32(p, b + "idx_q_norm", a + "indexer.q_input_norm.weight", {(uint64_t) H});
    add_f32(p, b + "idx_q_norm_b", a + "indexer.q_input_norm.bias", {(uint64_t) H});
    add_f32(p, b + "idx_k_norm", a + "indexer.k_norm.weight", {(uint64_t) g.idx_dim});
    add_f32(p, b + "idx_k_norm_b", a + "indexer.k_norm.bias", {(uint64_t) g.idx_dim});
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

void add_moe(Pack& p, const std::string& b, const std::string& prefix, const Geometry& g, bool wide) {
    const int64_t H = g.n_embd;
    add_f32(p, b + "ffn_norm", prefix + "ffn_norm.weight", {(uint64_t) H});
    if (wide) {
        add_port(p, b + "ffn", prefix + "ffn_connection");
        add_f32(p, b + "moe_read", prefix + "shortcut_moe_reader.read_logit", {3});
    }
    add_f32(p, b + "moe_norm", prefix + "shortcut_moe_pre_norm.weight", {(uint64_t) H});
    add_bf16(p, b + "moe_router", prefix + "gate.weight", {(uint64_t) H, (uint64_t) g.n_expert});
    add_f32(p, b + "moe_router_bias", prefix + "router_biases", {(uint64_t) g.n_expert});
    add_bf16(p, b + "moe_lat_down", prefix + "routed_expert_down_proj.weight", {(uint64_t) H, (uint64_t) g.n_latent});
    add_f32(p, b + "moe_lat_norm", prefix + "routed_expert_norm.weight", {(uint64_t) g.n_latent});
    add_bf16(p, b + "moe_lat_up", prefix + "routed_expert_up_proj.weight", {(uint64_t) g.n_latent, (uint64_t) H});
    add_restore(p, b + "shexp_up", prefix + "shared_experts.w1.weight", g.n_ff_exp, H);
    add_restore(p, b + "shexp_down", prefix + "shared_experts.w2.weight", H, g.n_ff_exp);
}

bool need_src(const Pack& p, const std::string& name, std::string& err) {
    if (p.native.src.count(name)) return true;
    err = "missing official tensor " + name;
    return false;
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

bool is_official_dir(const std::string& path) {
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return false;
    for (const char* name : kOfficial)
        if (!fs::is_regular_file(fs::path(path) / name, ec)) return false;
    return true;
}

bool open_native(const std::string& path, Pack& p, std::string& err) {
    p = Pack{};
    if (!is_official_dir(path)) {
        err = path + ": not an official Nano directory";
        return false;
    }
    if (!verify_native_plan(path, err)) return false;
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
    if (!kestrel::load_kir_tensors(path, cache, kir_tensors, err)) return false;
    if (!map_kir_tensors(path, p.native, kir_tensors, err)) return false;

    const Geometry& g = p.geo;
    const int64_t H = g.n_embd;
    const int64_t conv_q = g.gdp.q_cols(), conv_k = g.gdp.k_cols(), conv_v = g.gdp.v_cols(), gdp_out = g.gdp.out_cols();
    for (const Block& blk : g.blocks) {
        const std::string pref = "layers." + std::to_string(blk.layer) + ".";
        const std::string b = "blk." + std::to_string(blk.layer) + ".";
        if (blk.kind == Kind::Mlp) {
            add_f32(p, b + "ffn_norm", pref + "ffn_norm.weight", {(uint64_t) H});
            add_port(p, b + "ffn", pref + "ffn_connection");
            add_restore(p, b + "ffn_up", pref + "ffn.ffn.w1.weight", g.n_ff, H);
            add_restore(p, b + "ffn_down", pref + "ffn.ffn.w2.weight", H, g.n_ff);
        } else {
            add_f32(p, b + "attn_norm", pref + "attention_norm.weight", {(uint64_t) H});
            add_port(p, b + "attn", pref + "attention_connection");
            if (blk.kind == Kind::Gdp) {
                add_bf16_raw_cat(p, b + "gdp_in",
                                 {pref + "attention.wq.weight", pref + "attention.wk.weight", pref + "attention.wv.weight",
                                  pref + "attention.wo_gate.weight"},
                                 {conv_q, conv_k, conv_v, gdp_out}, H);
                add_pad_cat(p, b + "gdp_ab", {pref + "attention.w_decay.weight", pref + "attention.w_beta.weight"},
                            {g.gdp.heads, g.gdp.heads * g.gdp.n}, H, 0);
                add_conv(p, b + "gdp_conv",
                         {pref + "attention.q_conv1d.weight", pref + "attention.k_conv1d.weight",
                          pref + "attention.v_conv1d.weight"},
                         {conv_q, conv_k, conv_v}, g.gdp.conv);
                add_f32(p, b + "gdp_a_log", pref + "attention.decay.A_log", {(uint64_t) g.gdp.heads});
                add_f32(p, b + "gdp_dt_bias", pref + "attention.decay.dt_bias", {(uint64_t) g.gdp.heads});
                add_f32(p, b + "gdp_norm", pref + "attention.o_norm.weight", {(uint64_t) gdp_out});
                add_bf16(p, b + "gdp_out", pref + "attention.wo.weight", {(uint64_t) gdp_out, (uint64_t) H});
            } else {
                add_sdsa(p, b, pref, g);
            }
        }
        if (blk.moe >= 0) add_moe(p, b, pref, g, true);
    }
    add_f32(p, "output_norm", "norm.weight", {(uint64_t) H});
    add_f32(p, "readout", "wide_residual_readout.read_logit", {3});
    add_bf16(p, "token_embd", "tok_embeddings.weight", {(uint64_t) H, (uint64_t) g.n_vocab});
    add_bf16(p, "output", "output.weight", {(uint64_t) H, (uint64_t) g.n_vocab});
    if (g.mtp_layers > 0) {
        add_f32(p, "mtp.enorm", "mtp_norm_e.weight", {(uint64_t) H});
        add_f32(p, "mtp.hnorm", "mtp_norm_h.weight", {(uint64_t) H});
        add_f32(p, "mtp.norm", "mtp_norm.weight", {(uint64_t) H});
        add_restore(p, "mtp.eh_proj", "mtp_linear.weight", H, 2 * H);
        add_f32(p, "mtp.attn_norm", "mtp_layers.0.attention_norm.weight", {(uint64_t) H});
        add_sdsa(p, "mtp.", "mtp_layers.0.", g);
        add_moe(p, "mtp.", "mtp_layers.0.", g, false);
    }
    if (g.vision) add_vision(p, g);
    auto in_order = [](const std::vector<std::string>& order, const std::string& name) {
        return std::find(order.begin(), order.end(), name) != order.end();
    };
    for (const auto& [name, rec] : p.native.recipes) {
        for (const std::string& src : rec.srcs) {
            if (!need_src(p, src, err)) return false;
            if (!p.native.source_order.empty() && !in_order(p.native.source_order, src)) {
                err = "layout identity mismatch: source order missing " + src;
                return false;
            }
        }
        if (rec.srcs.size() > 1 && !p.native.concat_sources.empty() && name.rfind("v.", 0) != 0) {
            bool matched = false;
            for (const auto& sources : p.native.concat_sources)
                if (sources == rec.srcs) matched = true;
            if (!matched) {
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
        p.experts[(size_t) l] = {kTypeMxfp4, kTypeMxfp4, off, blob};
        off += blob * (uint64_t) g.n_expert;
    }
    p.experts_range = core::FileRange();
    return true;
}

bool native_realize(const Pack& p, const std::string& name, std::vector<uint8_t>& out, std::string& err) {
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
    const std::string idx_path = dest + ".idx";
    uint64_t expect = 0;
    for (const auto& [name, t] : p.tensors) expect += t.bytes;
    struct stat st {};
    std::ifstream idx(idx_path);
    if (::stat(dest.c_str(), &st) == 0 && (uint64_t) st.st_size == expect && expect > 0 && idx) {
        std::string name;
        uint64_t off = 0, bytes = 0;
        size_t seen = 0;
        while (idx >> name >> off >> bytes) {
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
    ::close(fd);
    out_idx.close();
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
    return true;
}

std::string expert_cache_identity(const Pack& p) {
    std::string roles;
    for (size_t i = 0; i < p.native.expert_roles.size(); ++i) {
        if (i) roles += ',';
        roles += p.native.expert_roles[i];
    }
    return p.native.mapping + "\n" + p.native.nibble_pairing + "\n" +
           (p.native.remap_nibbles ? "remap" : "keep") + "\n" +
           std::to_string(p.native.group_values) + "\n" + roles + "\n";
}

bool native_write_experts(const Pack& p, const std::string& dest, std::string& err) {
    const Geometry& g = p.geo;
    const int layers = (int) p.experts.size();
    const uint64_t expect = p.experts.empty() ? 0 : p.experts.back().offset + p.experts.back().blob_bytes * (uint64_t) g.n_expert;
    const std::string identity = expert_cache_identity(p);
    const std::string stamp_path = dest + ".mapping";
    struct stat st {};
    std::ifstream stamp(stamp_path);
    std::string recorded;
    if (stamp) recorded.assign(std::istreambuf_iterator<char>(stamp), std::istreambuf_iterator<char>());
    if (::stat(dest.c_str(), &st) == 0 && (uint64_t) st.st_size == expect && expect > 0 && recorded == identity)
        return true;
    const int fd = ::open(dest.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) {
        err = "cannot write native expert cache";
        return false;
    }
    std::vector<int> moe_layers;
    for (const Block& b : g.blocks)
        if (b.moe >= 0) moe_layers.push_back(b.layer);
    if (g.mtp_layers > 0) moe_layers.push_back(-1);
    if ((int) moe_layers.size() < layers) {
        ::close(fd);
        err = "native expert layer map is short";
        return false;
    }
    const int up_rows = g.n_ff_exp, up_cols = g.n_latent, dn_rows = g.n_latent, dn_cols = g.n_ff_exp;
    std::vector<uint8_t> codes, scales, blob(p.experts[0].blob_bytes);
    for (int li = 0; li < layers; ++li) {
        const std::string pref = moe_layers[(size_t) li] < 0 ? "mtp_layers.0." : "layers." + std::to_string(moe_layers[(size_t) li]) + ".";
        for (int e = 0; e < g.n_expert; ++e) {
            size_t at = 0;
            for (const std::string& role_name : p.native.expert_roles) {
                const bool up = role_name == "w1";
                const int rows = up ? up_rows : dn_rows, cols = up ? up_cols : dn_cols;
                const std::string wn = pref + "experts." + std::to_string(e) + "." + role_name + ".weight";
                const std::string sn = pref + "experts." + std::to_string(e) + "." + role_name + ".weight_scale";
                auto w = p.native.src.find(wn), s = p.native.src.find(sn);
                if (w == p.native.src.end() || s == p.native.src.end()) {
                    ::close(fd);
                    err = "missing expert tensor " + wn;
                    return false;
                }
                codes.resize(w->second.bytes);
                scales.resize(s->second.bytes);
                if (!pread_all(w->second.shard, w->second.offset, codes.data(), codes.size(), err) ||
                    !pread_all(s->second.shard, s->second.offset, scales.data(), scales.size(), err)) {
                    ::close(fd);
                    return false;
                }
                mxfp4_rows_ggml(codes.data(), scales.data(), rows, cols, blob.data() + at,
                                p.native.remap_nibbles);
                at += (size_t) rows * (size_t) (cols / p.native.group_values) * 17;
            }
            const uint64_t off = p.experts[(size_t) li].offset + (uint64_t) e * p.experts[(size_t) li].blob_bytes;
            if (::pwrite(fd, blob.data(), blob.size(), (off_t) off) != (ssize_t) blob.size()) {
                ::close(fd);
                err = "short write of native expert cache";
                return false;
            }
        }
    }
    ::close(fd);
    std::ofstream stamp_out(stamp_path, std::ios::binary | std::ios::trunc);
    if (!stamp_out) {
        err = "cannot write native expert cache mapping";
        return false;
    }
    stamp_out << identity;
    if (!stamp_out) {
        err = "cannot write native expert cache mapping";
        return false;
    }
    return true;
}

}  // namespace basalt::models::mistral5
