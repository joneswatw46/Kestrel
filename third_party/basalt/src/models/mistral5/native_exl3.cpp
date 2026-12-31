// Nano EXL3 native loader: HF safetensors, no .basalt pack. Dense EXL3 slices keep
// trellis + suh + svh; experts pack gateless [up | down | four fp16 vectors].
#include "models/mistral5/native_exl3.hpp"
#include "models/mistral5/native_pack.hpp"
#include "plan.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {
namespace fs = std::filesystem;
namespace cpu = kernels::cpu;

namespace {

bool pread_all(const std::string& path, uint64_t off, void* dst, uint64_t n, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open " + path;
        return false;
    }
    auto* p = static_cast<uint8_t*>(dst);
    uint64_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, p + got, (size_t) (n - got), (off_t) (off + got));
        if (r <= 0) {
            ::close(fd);
            err = "short read of " + path;
            return false;
        }
        got += (uint64_t) r;
    }
    ::close(fd);
    return true;
}

bool read_file(const fs::path& path, std::string& text, std::string& err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot read " + path.string();
        return false;
    }
    text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

int type_from_trellis(const NativeTensor& t) {
    if (t.shape.size() != 3 || t.shape[0] == 0 || t.shape[1] == 0) return 0;
    const uint64_t words = t.shape[2];
    if (words == 0 || words % 8) return 0;
    const int k2 = (int) (words / 8);
    const int type = cpu::kExl3TypeBase + k2;
    return cpu::exl3_supported(type) ? type : 0;
}

void reorder_tiles(const uint16_t* src, uint16_t* dst, int kt, int nt, int words) {
    for (int k = 0; k < kt; ++k)
        for (int n = 0; n < nt; ++n)
            std::memcpy(dst + ((size_t) n * (size_t) kt + (size_t) k) * (size_t) words,
                        src + ((size_t) k * (size_t) nt + (size_t) n) * (size_t) words,
                        (size_t) words * 2);
}

bool load_tensor(const NativeTensor& t, std::vector<uint8_t>& out, std::string& err) {
    out.resize((size_t) t.bytes);
    return pread_all(t.shard, t.offset, out.data(), t.bytes, err);
}

bool index_exl3_shards(const fs::path& root, NativeIndex& ix, std::string& err) {
    std::string text;
    if (!read_file(root / "model.safetensors.index.json", text, err)) return false;
    core::Json idx;
    if (!core::parse_json(text.data(), text.size(), idx, err) || !idx.is_object()) {
        err = "model.safetensors.index.json: " + err;
        return false;
    }
    const core::Json* wm = idx.get("weight_map");
    if (!wm || !wm->is_object()) {
        err = "model.safetensors.index.json lacks weight_map";
        return false;
    }
    std::map<std::string, std::vector<std::string>> by_shard;
    for (const auto& [name, shard] : wm->members) {
        if (!shard.is_string()) {
            err = "weight_map entry is not a shard name: " + name;
            return false;
        }
        by_shard[shard.s].push_back(name);
    }
    for (const auto& [shard, names] : by_shard) {
        const fs::path path = root / shard;
        uint8_t prefix[8];
        if (!pread_all(path.string(), 0, prefix, 8, err)) return false;
        uint64_t header = 0;
        for (int b = 7; b >= 0; --b) header = (header << 8) | prefix[b];
        if (header == 0 || header > 200000000ull) {
            err = "invalid safetensors header: " + shard;
            return false;
        }
        std::string hdr(header, '\0');
        if (!pread_all(path.string(), 8, hdr.data(), header, err)) return false;
        core::Json json;
        if (!core::parse_json(hdr.data(), hdr.size(), json, err) || !json.is_object()) {
            err = "safetensors JSON: " + shard + ": " + err;
            return false;
        }
        const uint64_t base = 8 + header;
        for (const std::string& key : names) {
            const core::Json* entry = json.get(key);
            if (!entry || !entry->is_object()) {
                err = "shard " + shard + " missing " + key;
                return false;
            }
            NativeTensor t;
            t.shard = path.string();
            if (const core::Json* dt = entry->get("dtype"); dt && dt->is_string()) t.dtype = dt->s;
            if (const core::Json* sh = entry->get("shape"); sh && sh->is_array())
                for (const core::Json& d : sh->items) t.shape.push_back(d.u64());
            const core::Json* off = entry->get("data_offsets");
            if (!off || !off->is_array() || off->items.size() < 2) {
                err = "missing data_offsets: " + key;
                return false;
            }
            t.offset = base + off->items[0].u64();
            t.bytes = off->items[1].u64() - off->items[0].u64();
            if (key.size() > 8 && key.compare(key.size() - 8, 8, ".trellis") == 0) t.format = "EXL3-trellis";
            else if (key.size() > 4 && (key.compare(key.size() - 4, 4, ".suh") == 0 ||
                                        key.compare(key.size() - 4, 4, ".svh") == 0))
                t.format = "EXL3-scale";
            else t.format = t.dtype;
            ix.src.emplace(key, std::move(t));
        }
    }
    return true;
}

bool fill_exl3_geometry(const core::Json& cfg, Geometry& g, std::string& err) {
    const core::Json* tc = cfg.get("text_config");
    if (!tc || !tc->is_object()) {
        err = "config.json lacks text_config";
        return false;
    }
    auto num = [&](const core::Json* j, double d = 0) { return j && j->is_number() ? j->num() : d; };
    auto str = [&](const core::Json* j) { return j && j->is_string() ? j->s : std::string(); };
    g.pattern = str(tc->get("hybrid_layer_pattern"));
    g.n_embd = (int) num(tc->get("hidden_size"));
    g.n_ff = (int) num(tc->get("intermediate_size"));
    g.n_vocab = (int) num(tc->get("vocab_size"));
    g.context_length = (int64_t) num(tc->get("max_position_embeddings"));
    g.rms_eps = (float) num(tc->get("rms_norm_eps"), 1e-5);
    g.n_head = (int) num(tc->get("num_attention_heads"));
    g.head_dim = (int) num(tc->get("head_dim"));
    g.idx_heads = (int) num(tc->get("dsa_n_heads"));
    g.idx_dim = (int) num(tc->get("dsa_head_dim"));
    g.top_k = (int) num(tc->get("dsa_topk"));
    g.idx_eps = (float) num(tc->get("dsa_norm_eps"), 1e-6);
    g.gdp.heads = (int) num(tc->get("gdp_n_v_heads"));
    g.gdp.n = (int) num(tc->get("gdp_num_householder"));
    g.gdp.conv = (int) num(tc->get("gdp_conv_kernel_size"));
    g.max_forget = (float) num(tc->get("wide_residual_max_forget"), 0.1);
    g.n_expert = (int) num(tc->get("moe_num_experts"));
    g.n_used = (int) num(tc->get("moe_num_experts_per_tok"));
    g.n_ff_exp = (int) num(tc->get("moe_expert_hidden_dim"));
    g.n_latent = (int) num(tc->get("moe_expert_latent_dim"));
    g.routed_scale = (float) num(tc->get("moe_routed_scale"), 1);
    g.clamp = (float) num(tc->get("squared_relu_tanh_clamp_scale"), 16);
    g.mtp_layers = (int) num(tc->get("mtp_num_hidden_layers"));
    g.mtp_depth = (int) num(tc->get("mtp_depth"));
    if (const core::Json* vis = cfg.get("vision_config"); vis && vis->is_object()) {
        g.vision = true;
        g.v_layers = (int) num(vis->get("num_hidden_layers"));
        g.v_width = (int) num(vis->get("hidden_size"));
        g.v_ff = (int) num(vis->get("intermediate_size"));
        g.v_heads = (int) num(vis->get("num_attention_heads"));
        g.v_patch = (int) num(vis->get("patch_size"));
        g.v_image = (int) num(vis->get("image_size"));
        g.v_merge = (int) num(cfg.get("spatial_merge_size"), 2);
        g.img_token = (int) num(cfg.get("image_token_id"), 10);
        g.img_break = (int) num(cfg.get("image_break_token_id"), 12);
        g.img_end = (int) num(cfg.get("image_end_token_id"), 13);
        g.v_theta = (float) num(vis->get("rope_theta"), 10000);
    }
    int n_moe = 0;
    if (!parse_pattern(g.pattern, g.blocks, n_moe, err)) return false;
    g.n_moe = n_moe;
    const int gk = (int) num(tc->get("gdp_qk_head_dim"));
    const int gv = (int) num(tc->get("gdp_v_head_dim"));
    if (g.n_embd % 256 || g.n_vocab <= 0 || g.n_ff % 256 || gk != 128 || gv != 64 || g.gdp.n < 1 ||
        g.head_dim != 256 || g.idx_dim != 128 || g.n_expert > 512 || g.n_used > 16 || g.n_latent % 256 ||
        g.n_ff_exp % 256 || g.top_k <= 0 || g.top_k % 128) {
        err = "Nano EXL3 geometry is not the SM120 mistral5 shape";
        return false;
    }
    return true;
}

const NativeTensor* src(const Pack& p, const std::string& name) {
    auto it = p.native.src.find(name);
    return it == p.native.src.end() ? nullptr : &it->second;
}

void add_dest(Pack& p, const std::string& name, int type, std::vector<uint64_t> shape, uint64_t bytes) {
    TensorRef t;
    t.name = name;
    t.type = type;
    t.shape = std::move(shape);
    t.bytes = bytes;
    p.tensors[name] = std::move(t);
}

bool bind_exl3_matrix(Pack& p, const std::string& dest, const std::string& prefix, int64_t rows, int64_t K,
                      std::string& err) {
    const NativeTensor* tr = src(p, prefix + ".trellis");
    const NativeTensor* suh = src(p, prefix + ".suh");
    const NativeTensor* svh = src(p, prefix + ".svh");
    if (!tr || !suh || !svh) {
        err = "missing EXL3 matrix " + prefix;
        return false;
    }
    const int type = type_from_trellis(*tr);
    if (!type) {
        err = prefix + " trellis is not a supported EXL3 bitrate";
        return false;
    }
    const uint64_t bytes = cpu::exl3_matrix_bytes(type, K, rows) + (uint64_t) (K + rows) * 2;
    add_dest(p, dest, type, {(uint64_t) K, (uint64_t) rows}, bytes);
    NativeRecipe rec;
    rec.kind = NativeRecipe::Kind::Copy;
    rec.srcs = {prefix + ".trellis", prefix + ".suh", prefix + ".svh"};
    rec.rows = {rows};
    rec.cols = K;
    rec.type = type;
    p.native.recipes[dest] = std::move(rec);
    return true;
}

bool bind_copy(Pack& p, const std::string& dest, const std::string& src_name, int type, std::string& err) {
    const NativeTensor* t = src(p, src_name);
    if (!t) {
        err = "missing tensor " + src_name;
        return false;
    }
    add_dest(p, dest, type, t->shape, t->bytes);
    NativeRecipe rec;
    rec.kind = NativeRecipe::Kind::Copy;
    rec.srcs = {src_name};
    rec.type = type;
    p.native.recipes[dest] = std::move(rec);
    return true;
}

bool bind_exl3_pack(Pack& p, std::string& err) {
    const Geometry& g = p.geo;
    const int64_t E = g.n_embd, V = g.n_vocab;
    if (!src(p, "model.language_model.embed_tokens.trellis") || !src(p, "model.language_model.embed_tokens.signs")) {
        err = "missing EXL3 token embedding";
        return false;
    }
    add_dest(p, "token_embd", kTypeBF16, {(uint64_t) E, (uint64_t) V}, (uint64_t) E * (uint64_t) V * 2);
    p.native.recipes["token_embd"] = NativeRecipe{NativeRecipe::Kind::Copy,
                                                  {"model.language_model.embed_tokens.trellis",
                                                   "model.language_model.embed_tokens.signs"},
                                                  {}, 0, 0, kTypeBF16};
    if (!bind_exl3_matrix(p, "output", "lm_head", V, E, err)) return false;
    if (!bind_copy(p, "output_norm", "model.language_model.norm.weight", kTypeF32, err)) return false;
    if (!bind_copy(p, "readout", "model.language_model.wide_residual_readout.read_logit", kTypeF32, err)) return false;

    auto bind_port = [&](const std::string& dest, const std::string& prefix) -> bool {
        return bind_copy(p, dest + "_read", prefix + ".reader.read_logit", kTypeF32, err) &&
               bind_copy(p, dest + "_write", prefix + ".writer.write_logit", kTypeF32, err) &&
               bind_copy(p, dest + "_retain", prefix + ".writer.retention_logit", kTypeF32, err);
    };
    auto bind_sdsa = [&](const std::string& dest, const std::string& prefix) -> bool {
        const int64_t q_rows = (int64_t) g.n_head * g.head_dim;
        const std::string a = prefix + "mixer.";
        return bind_exl3_matrix(p, dest + "attn_qkv.0", a + "q_proj", q_rows, E, err) &&
               bind_exl3_matrix(p, dest + "attn_qkv.1", a + "k_proj", g.head_dim, E, err) &&
               bind_exl3_matrix(p, dest + "attn_qkv.2", a + "v_proj", g.head_dim, E, err) &&
               bind_exl3_matrix(p, dest + "attn_out", a + "o_proj", E, q_rows, err) &&
               bind_copy(p, dest + "idx_kw", a + "indexer_wk.weight", kTypeBF16, err) &&
               bind_copy(p, dest + "idx_q_norm", a + "indexer_q_input_norm.weight", kTypeF32, err) &&
               bind_copy(p, dest + "idx_q_norm_b", a + "indexer_q_input_norm.bias", kTypeF32, err) &&
               bind_copy(p, dest + "idx_k_norm", a + "indexer_k_norm.weight", kTypeF32, err) &&
               bind_copy(p, dest + "idx_k_norm_b", a + "indexer_k_norm.bias", kTypeF32, err);
    };
    auto bind_moe = [&](const std::string& dest, const std::string& prefix, bool wide) -> bool {
        if (!bind_copy(p, dest + "ffn_norm", prefix + "ffn_norm.weight", kTypeF32, err)) return false;
        if (wide && !bind_port(dest + "ffn", prefix + "ffn_connection")) return false;
        if (wide && !bind_copy(p, dest + "moe_read", prefix + "ffn.shortcut_moe_reader.read_logit", kTypeF32, err))
            return false;
        return bind_copy(p, dest + "moe_norm", prefix + "ffn.shortcut_moe_pre_norm.weight", kTypeF32, err) &&
               bind_copy(p, dest + "moe_router", prefix + "ffn.gate.weight", kTypeBF16, err) &&
               bind_copy(p, dest + "moe_router_bias", prefix + "ffn.router_biases", kTypeF32, err) &&
               bind_exl3_matrix(p, dest + "moe_lat_down", prefix + "ffn.routed_expert_down_proj", g.n_latent, E, err) &&
               bind_copy(p, dest + "moe_lat_norm", prefix + "ffn.routed_expert_norm.weight", kTypeF32, err) &&
               bind_exl3_matrix(p, dest + "moe_lat_up", prefix + "ffn.routed_expert_up_proj", E, g.n_latent, err) &&
               bind_exl3_matrix(p, dest + "shexp_up", prefix + "ffn.shared_w1", g.n_ff_exp, E, err) &&
               bind_exl3_matrix(p, dest + "shexp_down", prefix + "ffn.shared_w2", E, g.n_ff_exp, err);
    };

    for (const Block& blk : g.blocks) {
        const std::string pref = "model.language_model.layers." + std::to_string(blk.layer) + ".";
        const std::string b = "blk." + std::to_string(blk.layer) + ".";
        if (blk.kind == Kind::Mlp) {
            if (!bind_copy(p, b + "ffn_norm", pref + "ffn_norm.weight", kTypeF32, err) ||
                !bind_port(b + "ffn", pref + "ffn_connection"))
                return false;
        } else {
            if (!bind_copy(p, b + "attn_norm", pref + "attention_norm.weight", kTypeF32, err) ||
                !bind_port(b + "attn", pref + "attention_connection"))
                return false;
            if (blk.kind == Kind::Gdp) {
                const int64_t conv_q = (int64_t) g.gdp.heads * 128;
                const int64_t conv_k = conv_q;
                const int64_t conv_v = (int64_t) g.gdp.heads * 64;
                const int64_t gdp_out = conv_v;
                if (!bind_exl3_matrix(p, b + "gdp_in.0", pref + "mixer.q_proj", conv_q, E, err) ||
                    !bind_exl3_matrix(p, b + "gdp_in.1", pref + "mixer.k_proj", conv_k, E, err) ||
                    !bind_exl3_matrix(p, b + "gdp_in.2", pref + "mixer.v_proj", conv_v, E, err) ||
                    !bind_exl3_matrix(p, b + "gdp_in.3", pref + "mixer.o_gate_proj", gdp_out, E, err) ||
                    !bind_copy(p, b + "gdp_ab", pref + "mixer.decay_proj.weight", kTypeBF16, err) ||
                    !bind_copy(p, b + "gdp_conv", pref + "mixer.conv1d.weight", kTypeF32, err) ||
                    !bind_copy(p, b + "gdp_a_log", pref + "mixer.A_log", kTypeF32, err) ||
                    !bind_copy(p, b + "gdp_dt_bias", pref + "mixer.dt_bias", kTypeF32, err) ||
                    !bind_copy(p, b + "gdp_norm", pref + "mixer.o_norm.weight", kTypeF32, err) ||
                    !bind_exl3_matrix(p, b + "gdp_out", pref + "mixer.o_proj", E, gdp_out, err))
                    return false;
            } else if (!bind_sdsa(b, pref)) {
                return false;
            }
        }
        if (blk.moe >= 0 && !bind_moe(b, pref, true)) return false;
    }
    if (g.mtp_layers > 0) {
        if (!bind_copy(p, "mtp.enorm", "mtp.pre_fc_norm_embedding.weight", kTypeF32, err) ||
            !bind_copy(p, "mtp.hnorm", "mtp.pre_fc_norm_hidden.weight", kTypeF32, err) ||
            !bind_copy(p, "mtp.norm", "mtp.norm.weight", kTypeF32, err) ||
            !bind_exl3_matrix(p, "mtp.eh_proj", "mtp.fc", E, 2 * E, err) ||
            !bind_copy(p, "mtp.attn_norm", "mtp.layers.0.attention_norm.weight", kTypeF32, err) ||
            !bind_sdsa("mtp.", "mtp.layers.0.") || !bind_moe("mtp.", "mtp.layers.0.", false))
            return false;
    }
    p.geo.exl3_dense = true;
    return true;
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

bool realize_exl3_matrix(const Pack& p, const NativeRecipe& rec, std::vector<uint8_t>& out, std::string& err) {
    if (rec.srcs.size() != 3) {
        err = "EXL3 recipe needs trellis, suh, svh";
        return false;
    }
    const NativeTensor* tr = src(p, rec.srcs[0]);
    const NativeTensor* suh = src(p, rec.srcs[1]);
    const NativeTensor* svh = src(p, rec.srcs[2]);
    if (!tr || !suh || !svh) {
        err = "missing EXL3 source";
        return false;
    }
    std::vector<uint8_t> raw, su, sv;
    if (!load_tensor(*tr, raw, err) || !load_tensor(*suh, su, err) || !load_tensor(*svh, sv, err)) return false;
    const int kt = (int) tr->shape[0], nt = (int) tr->shape[1], words = (int) tr->shape[2];
    std::vector<uint16_t> ordered((size_t) kt * (size_t) nt * (size_t) words);
    reorder_tiles(reinterpret_cast<const uint16_t*>(raw.data()), ordered.data(), kt, nt, words);
    out.resize(ordered.size() * 2 + su.size() + sv.size());
    std::memcpy(out.data(), ordered.data(), ordered.size() * 2);
    std::memcpy(out.data() + ordered.size() * 2, su.data(), su.size());
    std::memcpy(out.data() + ordered.size() * 2 + su.size(), sv.data(), sv.size());
    return true;
}

bool realize_copy(const Pack& p, const NativeRecipe& rec, std::vector<uint8_t>& out, std::string& err) {
    if (rec.srcs.size() != 1) {
        err = "copy recipe needs one source";
        return false;
    }
    const NativeTensor* t = src(p, rec.srcs[0]);
    if (!t) {
        err = "missing tensor " + rec.srcs[0];
        return false;
    }
    if (!load_tensor(*t, out, err)) return false;
    if (rec.type == kTypeF32 && (t->dtype == "BF16" || t->dtype == "F16")) {
        std::vector<uint8_t> f32(out.size() * 2);
        const size_t n = out.size() / 2;
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, out.data() + i * 2, 2);
            float v;
            if (t->dtype == "BF16") {
                uint32_t u = (uint32_t) h << 16;
                std::memcpy(&v, &u, 4);
            } else {
                const uint32_t sign = (uint32_t) (h >> 15) << 31;
                uint32_t exp = (h >> 10) & 31, man = h & 1023;
                uint32_t u;
                if (exp == 0) u = sign;
                else if (exp == 31) u = sign | 0x7f800000u | (man << 13);
                else u = sign | ((exp + 112) << 23) | (man << 13);
                std::memcpy(&v, &u, 4);
            }
            std::memcpy(f32.data() + i * 4, &v, 4);
        }
        out.swap(f32);
    }
    return true;
}

// Compact EXL3 embedding decode: rings of 256, mul1 codebook, signs, Hadamard-256.
bool realize_embedding(const Pack& p, std::vector<uint8_t>& out, std::string& err) {
    const NativeTensor* tr = src(p, "model.language_model.embed_tokens.trellis");
    const NativeTensor* sg = src(p, "model.language_model.embed_tokens.signs");
    if (!tr || !sg || tr->shape.size() != 2 || sg->shape.size() != 2) {
        err = "EXL3 embedding tensors are missing or malformed";
        return false;
    }
    const int rows = (int) tr->shape[0], words = (int) tr->shape[1], groups = (int) sg->shape[0];
    if (groups <= 0 || words % groups) {
        err = "EXL3 embedding rings do not match signs";
        return false;
    }
    const int per = words / groups;
    const int k = (per - 1) / 16;
    if (k < 1 || k > 8 || per != 1 + 16 * k) {
        err = "EXL3 embedding row is not a mul1 ring";
        return false;
    }
    std::vector<uint8_t> raw, signs;
    if (!load_tensor(*tr, raw, err) || !load_tensor(*sg, signs, err)) return false;
    const int width = groups * 256;
    out.assign((size_t) rows * (size_t) width * 2, 0);
    // Decode one row at a time. Full reconstruct is reserved for GPU load; this path
    // writes BF16 rows the native embedding gather already understands.
    std::vector<float> table(65536);
    for (int s = 0; s < 65536; ++s) {
        const uint32_t prod = (uint32_t) s * cpu::kExl3Mul1;
        const int sum = (int) ((prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255));
        table[(size_t) s] = cpu::kExl3KInv * (float) (1024 + sum) + cpu::kExl3KBias;
    }
    std::vector<float> had(256 * 256);
    had[0] = 1.f;
    int n = 1;
    while (n < 256) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                const float v = had[(size_t) i * 256 + j];
                had[(size_t) i * 256 + j + n] = v;
                had[(size_t) (i + n) * 256 + j] = v;
                had[(size_t) (i + n) * 256 + j + n] = -v;
            }
        n *= 2;
    }
    const float inv = 1.f / 16.f;
    for (float& v : had) v *= inv;
    const auto* tre = reinterpret_cast<const uint16_t*>(raw.data());
    const auto* sgn = reinterpret_cast<const uint16_t*>(signs.data());
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < groups; ++g) {
            const uint16_t* row = tre + ((size_t) r * (size_t) words) + (size_t) g * (size_t) per;
            uint16_t scale_bits = row[0];
            float scale;
            {
                const uint32_t sign = (uint32_t) (scale_bits >> 15) << 31;
                uint32_t exp = (scale_bits >> 10) & 31, man = scale_bits & 1023, u;
                if (exp == 0) u = sign;
                else if (exp == 31) u = sign | 0x7f800000u | (man << 13);
                else u = sign | ((exp + 112) << 23) | (man << 13);
                std::memcpy(&scale, &u, 4);
            }
            std::vector<int> stream(per - 1);
            for (int i = 0; i < per - 1; ++i) stream[(size_t) i] = row[1 + i];
            std::vector<float> vals(256);
            for (int t = 0; t < 256; ++t) {
                int st = 0;
                for (int j = 0; j < (15 + k) / k; ++j) {
                    const int tt = (t - j + 256) % 256;
                    const int b2 = tt * k;
                    const int i2 = b2 >> 4, s2 = b2 & 15;
                    const int a0 = stream[(size_t) i2];
                    const int a1 = stream[(size_t) ((i2 + 1) % (per - 1))];
                    st |= (((a0 | (a1 << 16)) >> s2) & ((1 << k) - 1)) << (j * k);
                }
                vals[(size_t) t] = table[(size_t) (st & 0xffff)] * scale;
            }
            std::vector<float> mixed(256, 0.f);
            for (int i = 0; i < 256; ++i)
                for (int j = 0; j < 256; ++j) mixed[(size_t) i] += vals[(size_t) j] * had[(size_t) j * 256 + i];
            for (int i = 0; i < 256; ++i) {
                uint16_t sb = sgn[(size_t) g * 256 + i];
                float signv;
                const uint32_t sign = (uint32_t) (sb >> 15) << 31;
                uint32_t exp = (sb >> 10) & 31, man = sb & 1023, u;
                if (exp == 0) u = sign;
                else if (exp == 31) u = sign | 0x7f800000u | (man << 13);
                else u = sign | ((exp + 112) << 23) | (man << 13);
                std::memcpy(&signv, &u, 4);
                const uint16_t bf = f32_to_bf16(mixed[(size_t) i] * signv);
                std::memcpy(out.data() + (((size_t) r * (size_t) width) + (size_t) g * 256 + (size_t) i) * 2, &bf, 2);
            }
        }
        if ((r & 4095) == 0)
            basalt::log::info("basalt mistral5", "EXL3 embedding decode %d / %d", r, rows);
    }
    return true;
}

std::string dense_identity(const Pack& p) {
    return std::string("native-dense-exl3-v1\n") + p.native.kernel + "\n" + p.native.mapping + "\n" +
           p.native.root + "\n";
}

}  // namespace

bool is_exl3_dir(const std::string& path) {
    std::error_code ec;
    const fs::path root(path);
    if (!fs::is_directory(root, ec)) return false;
    if (!fs::is_regular_file(root / "config.json", ec)) return false;
    if (!fs::is_regular_file(root / "quantization_config.json", ec)) return false;
    if (!fs::is_regular_file(root / "model.safetensors.index.json", ec)) return false;
    if (!fs::is_regular_file(root / "tekken.json", ec)) return false;
    if (fs::is_regular_file(root / "params.json", ec)) return false;
    std::string head;
    std::ifstream in(root / "quantization_config.json");
    if (!in) return false;
    head.assign(256, '\0');
    in.read(head.data(), 256);
    head.resize((size_t) in.gcount());
    return head.find("exl3") != std::string::npos;
}

bool open_exl3(const std::string& path, Pack& p, std::string& err) {
    p = Pack{};
    if (!is_exl3_dir(path)) {
        err = path + ": not a Nano EXL3 directory";
        return false;
    }
    if (!verify_native_plan(path, err)) return false;
    kestrel::LayoutMapping mapping;
    std::filesystem::path cache;
    if (const char* env = std::getenv("KESTREL_CACHE"); env && *env) cache = env;
    kestrel::PlanDefaults defaults;
    if (!kestrel::load_kplan_defaults(path, cache, defaults, err)) return false;
    kestrel::SelectedKernel selected;
    if (!kestrel::select_kplan_kernel(defaults, selected, err)) return false;
    if (selected.family != "mistral5" || selected.kernels["experts"] != "basalt.mistral5.exl3") {
        err = "unimplemented kernel default: " + selected.kernel;
        return false;
    }
    p.native.kernel = selected.kernel;
    p.native.experts_kernel = selected.kernels["experts"];
    p.native.projections_kernel = selected.kernels["projections"];
    p.native.gdp_kernel = selected.kernels["gdp"];
    p.native.output_kernel = selected.kernels["output"];
    p.native.restore_kernel = selected.kernels["restore"];
    p.native.mapping = defaults.mapping;
    p.native.expert_roles = {"w1", "w2"};
    for (const auto& entry : fs::directory_iterator(path)) {
        if (entry.path().extension() == ".basalt") {
            err = "refusing .basalt pack";
            return false;
        }
    }
    std::string text;
    if (!read_file(fs::path(path) / "config.json", text, err)) return false;
    core::Json cfg;
    if (!core::parse_json(text.data(), text.size(), cfg, err) || !cfg.is_object()) {
        err = "config.json: " + err;
        return false;
    }
    if (!fill_exl3_geometry(cfg, p.geo, err)) return false;
    p.native.root = path;
    p.native_mode = true;
    if (!index_exl3_shards(path, p.native, err)) return false;
    if (!bind_exl3_pack(p, err)) return false;

    const Geometry& g = p.geo;
    int max_k2_u = 0, max_k2_d = 0;
    bool mixed = false;
    int first_u = 0, first_d = 0;
    const int layers = g.n_moe + (g.mtp_layers > 0 ? 1 : 0);
    p.experts.assign((size_t) layers, ExpertLayer{});
    uint64_t off = 0;
    std::vector<int> moe_layers;
    for (const Block& b : g.blocks)
        if (b.moe >= 0) moe_layers.push_back(b.layer);
    if (g.mtp_layers > 0) moe_layers.push_back(-1);
    for (int l = 0; l < layers; ++l) {
        ExpertLayer& el = p.experts[(size_t) l];
        el.offset = off;
        const std::string pref = moe_layers[(size_t) l] < 0
                                     ? "mtp.layers.0.ffn.experts."
                                     : "model.language_model.layers." + std::to_string(moe_layers[(size_t) l]) +
                                           ".ffn.experts.";
        uint64_t widest = 0;
        for (int e = 0; e < g.n_expert; ++e) {
            const std::string base = pref + std::to_string(e) + ".";
            const NativeTensor* u = src(p, base + "w1.trellis");
            const NativeTensor* d = src(p, base + "w2.trellis");
            if (!u || !d) {
                err = "missing EXL3 expert " + base;
                return false;
            }
            const int ut = type_from_trellis(*u), dt = type_from_trellis(*d);
            if (!ut || !dt) {
                err = "unsupported EXL3 expert bitrate at " + base;
                return false;
            }
            if (e == 0 && l == 0) {
                first_u = ut;
                first_d = dt;
            }
            if (ut != first_u || dt != first_d) mixed = true;
            max_k2_u = std::max(max_k2_u, cpu::exl3_k2(ut));
            max_k2_d = std::max(max_k2_d, cpu::exl3_k2(dt));
            const uint64_t bytes = cpu::exl3_gateless_blob_bytes(ut, dt, g.n_latent, g.n_ff_exp);
            el.expert_gu_type.push_back(ut);
            el.expert_up_type.push_back(ut);
            el.expert_d_type.push_back(dt);
            el.expert_off.push_back(off);
            el.expert_bytes.push_back(bytes);
            widest = std::max(widest, bytes);
            off += bytes;
        }
        el.gu_type = first_u ? first_u : el.expert_gu_type.front();
        el.d_type = first_d ? first_d : el.expert_d_type.front();
        el.blob_bytes = widest;
    }
    p.geo.ex_gu_type = p.experts.empty() ? 39 : p.experts.front().gu_type;
    p.geo.ex_d_type = p.experts.empty() ? 39 : p.experts.front().d_type;
    p.geo.ex_blob_bytes = p.experts.empty() ? 0 : p.experts.front().blob_bytes;
    p.geo.exl3_v8 = mixed;
    p.experts_range = core::FileRange();
    basalt::log::info("basalt mistral5", "native EXL3 open: %zu tensors, %d expert layers, mixed=%d",
                      p.native.src.size(), layers, mixed ? 1 : 0);
    return true;
}

}  // namespace basalt::models::mistral5

// Materialize hooks live here so native_pack.cpp stays the official MXFP4 path.
namespace basalt::models::mistral5 {

bool native_exl3_realize(const Pack& p, const std::string& name, std::vector<uint8_t>& out, std::string& err) {
    if (name == "token_embd") return realize_embedding(p, out, err);
    auto it = p.native.recipes.find(name);
    if (it == p.native.recipes.end()) {
        err = "no EXL3 recipe for " + name;
        return false;
    }
    if (it->second.srcs.size() == 3) return realize_exl3_matrix(p, it->second, out, err);
    return realize_copy(p, it->second, out, err);
}

bool native_exl3_materialize_dense(Pack& p, const std::string& dest, std::string& err) {
    const std::string stamp_path = dest + ".mapping";
    const std::string identity = dense_identity(p);
    uint64_t expect = 0;
    for (const auto& [name, t] : p.tensors) expect += t.bytes;
    struct stat st {};
    std::ifstream stamp(stamp_path);
    std::string recorded;
    if (stamp) recorded.assign(std::istreambuf_iterator<char>(stamp), std::istreambuf_iterator<char>());
    const std::string idx_path = dest + ".idx";
    std::ifstream idx(idx_path);
    if (::stat(dest.c_str(), &st) == 0 && (uint64_t) st.st_size == expect && expect > 0 && recorded == identity && idx) {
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
            basalt::log::info("basalt mistral5", "native EXL3 dense image reused, %llu bytes",
                              (unsigned long long) expect);
            return true;
        }
        err = "native dense index is short";
        return false;
    }
    basalt::log::info("basalt mistral5", "native EXL3 dense image: writing %llu bytes once",
                      (unsigned long long) expect);
    const std::string tmp = dest + ".tmp";
    const int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) {
        err = "cannot write native dense image";
        return false;
    }
    uint64_t off = 0;
    std::ofstream out_idx(idx_path + ".tmp");
    for (auto& [name, t] : p.tensors) {
        std::vector<uint8_t> host;
        if (!native_exl3_realize(p, name, host, err) || host.size() != t.bytes) {
            ::close(fd);
            if (err.empty()) err = name + " native EXL3 realize size mismatch";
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
    std::ofstream stamp_out(stamp_path);
    stamp_out << identity;
    return true;
}

bool native_exl3_write_experts(const Pack& p, const std::string& dest, std::string& err) {
    const Geometry& g = p.geo;
    uint64_t expect = 0;
    for (const ExpertLayer& el : p.experts) expect += el.total_bytes(g.n_expert);
    const std::string identity = std::string("native-experts-exl3-v1\n") + p.native.mapping + "\n" + p.native.kernel + "\n";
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
    for (int li = 0; li < (int) p.experts.size(); ++li) {
        const ExpertLayer& el = p.experts[(size_t) li];
        const std::string pref = moe_layers[(size_t) li] < 0
                                     ? "mtp.layers.0.ffn.experts."
                                     : "model.language_model.layers." + std::to_string(moe_layers[(size_t) li]) +
                                           ".ffn.experts.";
        for (int e = 0; e < g.n_expert; ++e) {
            const std::string base = pref + std::to_string(e) + ".";
            std::vector<uint8_t> blob(el.blob_size(e), 0);
            size_t at = 0;
            for (const char* role : {"w1", "w2"}) {
                const NativeTensor* tr = src(p, base + role + ".trellis");
                const NativeTensor* suh = src(p, base + role + ".suh");
                const NativeTensor* svh = src(p, base + role + ".svh");
                if (!tr || !suh || !svh) {
                    ::close(fd);
                    err = "missing expert tensor " + base + role;
                    return false;
                }
                std::vector<uint8_t> raw, su, sv;
                if (!load_tensor(*tr, raw, err) || !load_tensor(*suh, su, err) || !load_tensor(*svh, sv, err)) {
                    ::close(fd);
                    return false;
                }
                const int kt = (int) tr->shape[0], nt = (int) tr->shape[1], words = (int) tr->shape[2];
                std::vector<uint16_t> ordered((size_t) kt * (size_t) nt * (size_t) words);
                reorder_tiles(reinterpret_cast<const uint16_t*>(raw.data()), ordered.data(), kt, nt, words);
                std::memcpy(blob.data() + at, ordered.data(), ordered.size() * 2);
                at += ordered.size() * 2;
            }
            // vectors at the blob end: suh_u, svh_u, suh_d, svh_d
            const size_t tail = cpu::exl3_gateless_vec_bytes(g.n_latent, g.n_ff_exp);
            size_t vo = blob.size() - tail;
            for (const char* role : {"w1", "w2"}) {
                for (const char* vec : {"suh", "svh"}) {
                    const NativeTensor* t = src(p, base + role + "." + vec);
                    std::vector<uint8_t> raw;
                    if (!t || !load_tensor(*t, raw, err)) {
                        ::close(fd);
                        return false;
                    }
                    std::memcpy(blob.data() + vo, raw.data(), raw.size());
                    vo += raw.size();
                }
            }
            const uint64_t off = el.offset_of(e);
            if (::pwrite(fd, blob.data(), blob.size(), (off_t) off) != (ssize_t) blob.size()) {
                ::close(fd);
                err = "short write of native expert cache";
                return false;
            }
        }
    }
    ::close(fd);
    std::ofstream stamp_out(stamp_path);
    stamp_out << identity;
    return true;
}

}  // namespace basalt::models::mistral5
