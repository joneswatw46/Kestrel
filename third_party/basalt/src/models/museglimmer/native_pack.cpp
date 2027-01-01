// Official Muse NVFP4 native loader. Codes and tensor scales stay the release bytes; block scales
// move into NVFP4_PLANES tiles and short matrices pad to 128-row tiles, matching the museglimmer kernels.
#include "models/museglimmer/native_pack.hpp"
#include "models/museglimmer/native_plan.hpp"
#include "muse_native.hpp"
#include "muse_tokenizer.hpp"
#include "plan.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/core/startup_timing.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <cmath>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {
namespace fs = std::filesystem;
namespace {

bool read_file(const fs::path& path, std::string& text, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot read config.json";
        return false;
    }
    text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

double num(const core::Json* j, double d = 0) { return j && j->is_number() ? j->num() : d; }

bool fill_geometry(const core::Json& cfg, Geometry& g, std::string& err) {
    const core::Json* text = cfg.get("text_config");
    const core::Json& tc = text && text->is_object() ? *text : cfg;
    if (const core::Json* mt = cfg.get("model_type"); !mt || !mt->is_string() || mt->s != "muse_glimmer") {
        err = "config.json is not muse_glimmer";
        return false;
    }
    g.n_layers = (int) num(tc.get("num_hidden_layers"));
    g.n_embd = (int) num(tc.get("hidden_size"));
    g.n_ff = (int) num(tc.get("intermediate_size"));
    g.n_vocab = (int) num(tc.get("vocab_size"));
    g.n_head = (int) num(tc.get("num_attention_heads"));
    g.n_kv = (int) num(tc.get("num_key_value_heads"));
    g.hd = (int) num(tc.get("head_dim"));
    g.window = (int) num(tc.get("sliding_window"));
    g.rms_eps = (float) num(tc.get("rms_norm_eps"), 1e-5);
    g.post_eps = (float) num(tc.get("post_norm_eps"), 1e-8);
    g.q_scale = (float) num(tc.get("qk_scale_factor"), 1);
    g.out_mult = (float) num(tc.get("output_multiplier"), 1);
    g.softcap = (float) num(tc.get("final_logit_softcapping"));
    g.context_length = (int64_t) num(tc.get("max_position_embeddings"));
    g.image_token = (int) num(cfg.get("image_token_id"), -1);
    const core::Json* rope = tc.get("rope_parameters");
    g.rope_base = (float) num(rope ? rope->get("rope_theta") : tc.get("rope_theta"), 5e5);
    g.swa.clear();
    if (const core::Json* kinds = tc.get("layer_types"); kinds && kinds->is_array()) {
        for (const core::Json& item : kinds->items)
            g.swa.push_back(item.is_string() && item.s == "sliding_attention");
    }
    if (g.n_layers <= 0 || (int) g.swa.size() != g.n_layers || g.n_vocab <= 0 || g.n_embd % 256 ||
        g.n_ff % 256 || g.window <= 0 || g.softcap <= 0.f || g.rms_eps <= 0.f || g.post_eps <= 0.f ||
        g.q_scale <= 0.f || g.out_mult <= 0.f) {
        err = "official Muse geometry is incomplete";
        return false;
    }
    if (g.hd != kHeadDim || g.n_kv < 1 || g.n_head % g.n_kv || (g.n_head * g.hd) % 256) {
        err = "official Muse attention layout is not the museglimmer shape";
        return false;
    }
    return true;
}

int video_ratio(const core::Json* from_config, const core::Json& vid) {
    double raw = 1;
    if (from_config && from_config->is_number()) raw = from_config->num();
    else if (const core::Json* v = vid.get("video_compression_ratio"); v && v->is_number()) raw = v->num();
    const int r = (int) raw;
    if (r < 1) return 1;
    const int s = (int) std::sqrt((double) r);
    return s * s == r ? r : 1;
}

bool fill_native_vision_kv(const fs::path& root, const core::Json& cfg, Pack& p, std::string& err) {
    p.native_kv = {};
    if (!p.find("v.patch_embd")) return true;
    const core::Json* vis = cfg.get("vision_config");
    if (!vis || !vis->is_object()) {
        err = "config.json has a Muse vision tower and no vision_config";
        return false;
    }
    if (const core::Json* mt = vis->get("model_type");
        !mt || !mt->is_string() || mt->s != "muse_glimmer_vision") {
        err = "config.json vision model_type is not muse_glimmer_vision";
        return false;
    }
    const int layers = (int) num(vis->get("num_hidden_layers"));
    const int width = (int) num(vis->get("hidden_size"));
    const int ff = (int) num(vis->get("intermediate_size"));
    const int heads = (int) num(vis->get("num_attention_heads"));
    const int patch = (int) num(vis->get("patch_size"));
    const int merge = (int) num(vis->get("merge_size"));
    const int temporal = (int) num(vis->get("patch_temporal"));
    const int grid = (int) num(vis->get("pos_emb_height"));
    const int grid_w = (int) num(vis->get("pos_emb_width"));
    const float eps = (float) num(vis->get("layer_norm_eps"), 1e-5);
    const core::Json* rope = vis->get("rope_parameters");
    const float theta = (float) num(rope ? rope->get("rope_theta") : vis->get("rope_theta"), 10000);
    const int proj = (int) num(cfg.get("projector_hidden_size"));
    const core::Json* kinds = vis->get("layer_types");
    if (layers < 1 || !kinds || !kinds->is_array() || (int) kinds->items.size() != layers || grid != grid_w) {
        err = "official Muse vision geometry is incomplete";
        return false;
    }
    core::Json proc;
    const fs::path proc_path = root / "processor_config.json";
    if (fs::is_regular_file(proc_path)) {
        std::string text;
        if (!read_file(proc_path, text, err)) return false;
        if (!core::parse_json(text.data(), text.size(), proc, err) || !proc.is_object()) {
            err = "processor_config.json: " + err;
            return false;
        }
    }
    const core::Json* img = proc.get("image_processor");
    const core::Json* vid = proc.get("video_processor");
    const core::Json empty;
    const core::Json& image = img && img->is_object() ? *img : empty;
    const core::Json& video = vid && vid->is_object() ? *vid : empty;
    std::ostringstream kv;
    kv << "{\"gguf_kv\":{";
    kv << "\"museglimmer.vision.block_count\":" << layers << ",";
    kv << "\"museglimmer.vision.embedding_length\":" << width << ",";
    kv << "\"museglimmer.vision.feed_forward_length\":" << ff << ",";
    kv << "\"museglimmer.vision.attention.head_count\":" << heads << ",";
    kv << "\"museglimmer.vision.attention.layer_norm_epsilon\":" << eps << ",";
    kv << "\"museglimmer.vision.full_attention_pattern\":[";
    for (size_t i = 0; i < kinds->items.size(); ++i) {
        if (i) kv << ",";
        const core::Json& item = kinds->items[i];
        kv << (item.is_string() && item.s == "full_attention" ? "true" : "false");
    }
    kv << "],";
    kv << "\"museglimmer.vision.patch_size\":" << patch << ",";
    kv << "\"museglimmer.vision.merge_size\":" << merge << ",";
    kv << "\"museglimmer.vision.temporal_patch_size\":" << temporal << ",";
    kv << "\"museglimmer.vision.position_grid\":" << grid << ",";
    kv << "\"museglimmer.vision.rope.freq_base\":" << theta << ",";
    kv << "\"museglimmer.vision.projector_hidden_size\":" << proj << ",";
    kv << "\"museglimmer.vision.max_image_tokens\":" << (int) num(image.get("max_image_tokens"), 4096) << ",";
    kv << "\"museglimmer.vision.max_video_frame_tokens\":" << (int) num(video.get("max_video_frame_tokens"), 256) << ",";
    kv << "\"museglimmer.vision.video_fps\":" << num(video.get("fps"), 2.0) << ",";
    kv << "\"museglimmer.vision.video_max_frames\":" << (int) num(video.get("num_frames"), 600) << ",";
    kv << "\"museglimmer.vision.video_compression_ratio\":" << video_ratio(vis->get("video_compression_ratio"), video);
    kv << "}}";
    const std::string text = kv.str();
    if (!core::parse_json(text.data(), text.size(), p.native_kv, err) || !p.native_kv.is_object()) {
        err = "native Muse vision metadata: " + err;
        return false;
    }
    return true;
}

}  // namespace

bool is_official_dir(const std::string& path) {
    return kestrel::muse::is_official_dir(path);
}

bool open_native(const std::string& path, Pack& p, std::string& err) {
    p = Pack{};
    if (!is_official_dir(path)) {
        err = "not an official Muse NVFP4 directory";
        return false;
    }
    // open_native_index runs the shared native verification gate before parsing.
    kestrel::muse::NativeIndex ix;
    std::filesystem::path cache;
    if (const char* env = std::getenv("KESTREL_CACHE"); env && *env) cache = env;
    if (!kestrel::muse::open_native_index(path, cache, ix, err, !kestrel::unpinned_weights_env())) return false;
    std::string text;
    if (!read_file(fs::path(path) / "config.json", text, err)) return false;
    core::Json cfg;
    if (!core::parse_json(text.data(), text.size(), cfg, err) || !cfg.is_object()) {
        err = "config.json: " + err;
        return false;
    }
    if (!fill_geometry(cfg, p.geo, err)) return false;
    if (ix.dflash) {
        const char* assistant = std::getenv("KESTREL_ASSISTANT");
        std::string packed_assistant;
        if ((!assistant || !*assistant) && fs::is_directory(fs::path(path) / "assistant")) {
            packed_assistant = (fs::path(path) / "assistant").string();
            assistant = packed_assistant.c_str();
        }
        if (!assistant || !*assistant) {
            err = "plan records a drafter but the assistant directory is missing";
            return false;
        }
        std::string assistant_text;
        if (!read_file(fs::path(assistant) / "config.json", assistant_text, err)) {
            err = "cannot read assistant config.json";
            return false;
        }
        core::Json acfg;
        if (!core::parse_json(assistant_text.data(), assistant_text.size(), acfg, err) || !acfg.is_object()) {
            err = "assistant config.json: " + err;
            return false;
        }
        DraftGeometry& d = p.geo.draft;
        const core::Json* dc = acfg.get("dflash_config");
        d.layers = (int) num(acfg.get("num_hidden_layers"));
        d.block = (int) num(dc ? dc->get("block_size") : nullptr);
        d.mask_id = (int) num(dc ? dc->get("mask_token_id") : nullptr);
        d.targets.clear();
        if (dc && dc->get("target_layer_ids") && dc->get("target_layer_ids")->is_array()) {
            for (const core::Json& item : dc->get("target_layer_ids")->items)
                d.targets.push_back((int) num(&item));
        }
        d.conv_kernel = (int) num(dc ? dc->get("conv_kernel_size") : nullptr);
        d.conv_group = (int) num(dc ? dc->get("conv_group_size") : nullptr);
        d.rank = (int) num(dc ? dc->get("selector_rank") : nullptr);
        d.top_k = (int) num(dc ? dc->get("selector_top_k") : nullptr);
        d.window = (int) num(acfg.get("sliding_window"));
        d.n_head = (int) num(acfg.get("num_attention_heads"));
        d.n_kv = (int) num(acfg.get("num_key_value_heads"));
        d.hd = (int) num(acfg.get("head_dim"));
        d.n_ff = (int) num(acfg.get("intermediate_size"));
        const core::Json* rope = acfg.get("rope_parameters");
        d.rope_base = (float) num(rope ? rope->get("rope_theta") : acfg.get("rope_theta"), 5e5);
        d.eps = (float) num(acfg.get("rms_norm_eps"), 1e-5);
        bool targets_ok = (int) d.targets.size() == kTaps;
        for (int j = 0; targets_ok && j < kTaps; ++j) targets_ok = d.targets[(size_t) j] == kTapLayers[j];
        if (d.layers < 1 || d.block < 2 || d.block > 16 || d.mask_id < 0 || d.mask_id >= p.geo.n_vocab ||
            !targets_ok || d.conv_kernel != 2 || d.conv_group < 1 || p.geo.n_embd % d.conv_group ||
            d.hd != 128 || d.n_kv < 1 || d.n_head % d.n_kv || d.rank % 32 || d.rank < 32 ||
            d.top_k < 1 || d.top_k > 64 || d.window < 1 || d.rope_base <= 0.f || d.eps <= 0.f) {
            err = "official Muse assistant geometry is not the museglimmer DFlash2 shape";
            return false;
        }
        basalt::log::info("basalt museglimmer",
                          "native assistant: DFlash 2, %d layers, blocks of %d", d.layers, d.block);
    }
    p.native_mode = true;
    p.native = std::move(ix);
    if (p.native.selected.family != "museglimmer" ||
        p.native.selected.kernels["mlp"] != "basalt.museglimmer.nvfp4" ||
        p.native.selected.kernels["attention"] != "basalt.museglimmer.w4a16-nvfp4" ||
        p.native.selected.kernels["embed"] != "basalt.museglimmer.w4a16-nvfp4" ||
        p.native.selected.kernels["output"] != "basalt.museglimmer.w4a16-nvfp4") {
        err = "unimplemented kernel default: " + p.native.selected.kernel;
        return false;
    }
    p.mx8 = false;
    p.has_stq = false;
    for (const auto& [name, rec] : p.native.recipes) {
        TensorRef r;
        r.name = name;
        r.type = rec.type;
        r.shape = rec.shape;
        r.bytes = rec.bytes;
        r.section = "native";
        p.tensors.emplace(name, std::move(r));
    }
    if (!p.find("token_embd.weight") || !p.find("output.weight") || !p.find("blk.0.attn_qgkv.weight")) {
        err = "native Muse recipe is missing text tensors";
        return false;
    }
    if (!fill_native_vision_kv(fs::path(path), cfg, p, err)) return false;
    return true;
}

bool native_realize(const Pack& p, const std::string& name, std::vector<uint8_t>& out, std::string& err) {
    return kestrel::muse::realize(p.native, name, out, err);
}

bool pwrite_all(int fd, const uint8_t* data, size_t n, uint64_t off, std::string& err) {
    size_t wrote = 0;
    while (wrote < n) {
        const ssize_t chunk = ::pwrite(fd, data + wrote, n - wrote, (off_t) (off + wrote));
        if (chunk <= 0) {
            err = "short write of native dense image";
            return false;
        }
        wrote += (size_t) chunk;
    }
    return true;
}

bool native_materialize_dense(Pack& p, const std::string& dest, std::string& err) {
    const kestrel::startup::Stage cache_time{"dense_cache"};
    const std::string idx_path = dest + ".idx";
    uint64_t expect = 0;
    for (const auto& [name, t] : p.tensors) expect += t.bytes;
    const std::string identity = p.native.content_id;
    if (identity.size() != 64) {
        err = "native Muse content_id is missing";
        return false;
    }
    const int lock_fd = ::open((dest + ".lock").c_str(), O_CREAT | O_RDWR, 0600);
    if (lock_fd < 0) {
        err = "cannot lock native dense image";
        return false;
    }
    while (::flock(lock_fd, LOCK_EX) != 0) {
        if (errno == EINTR) continue;
        ::close(lock_fd);
        err = "cannot lock native dense image";
        return false;
    }
    struct Unlock {
        int fd;
        ~Unlock() {
            ::flock(fd, LOCK_UN);
            ::close(fd);
        }
    } unlock{lock_fd};

    const fs::path dest_path(dest);
    const fs::path cache_dir = dest_path.parent_path();
    const std::string dest_name = dest_path.filename().string();
    std::error_code clean_ec;
    if (fs::is_directory(cache_dir, clean_ec)) {
        for (const auto& entry : fs::directory_iterator(cache_dir, clean_ec)) {
            const std::string name = entry.path().filename().string();
            if (name.size() > dest_name.size() + 4 && name.compare(0, dest_name.size(), dest_name) == 0 &&
                name.compare(name.size() - 4, 4, ".tmp") == 0)
                fs::remove(entry.path(), clean_ec);
        }
    }

    struct stat st {};
    std::ifstream idx(idx_path);
    if (::stat(dest.c_str(), &st) == 0 && (uint64_t) st.st_size == expect && expect > 0 && idx) {
        std::map<std::string, kestrel::muse::DenseSlot> slots;
        for (const auto& [name, t] : p.tensors) slots[name] = {t.bytes, t.offset};
        std::string reuse_err;
        if (kestrel::muse::reuse_dense_index(idx, identity, slots, expect, reuse_err)) {
            for (auto& [name, t] : p.tensors) t.offset = slots[name].offset;
            basalt::log::info("basalt museglimmer", "native dense image reused, %llu bytes",
                              (unsigned long long) expect);
            cache_time.finish("reuse");
            return true;
        }
        basalt::log::info("basalt museglimmer", "native dense image cache is stale; rewriting");
    }
    basalt::log::info("basalt museglimmer", "native dense image: writing %llu bytes once",
                      (unsigned long long) expect);
    const std::string tmp = dest + "." + std::to_string(::getpid()) + ".tmp";
    const std::string idx_tmp = idx_path + "." + std::to_string(::getpid()) + ".tmp";
    struct TempGuard {
        std::string tmp;
        std::string idx_tmp;
        int fd = -1;
        bool published = false;
        ~TempGuard() {
            if (fd >= 0) ::close(fd);
            if (!published) {
                std::error_code ec;
                if (!tmp.empty()) fs::remove(tmp, ec);
                if (!idx_tmp.empty()) fs::remove(idx_tmp, ec);
            }
        }
    } temps{tmp, idx_tmp};
    temps.fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (temps.fd < 0) {
        err = "cannot write native dense image";
        return false;
    }
    uint64_t off = 0;
    std::ofstream out_idx(idx_tmp);
    if (!out_idx) {
        err = "cannot write native dense index";
        return false;
    }
    out_idx << "identity " << identity << '\n';
    for (auto& [name, t] : p.tensors) {
        std::vector<uint8_t> host;
        if (!native_realize(p, name, host, err) || host.size() != t.bytes) {
            if (err.empty()) err = name + " native realize size mismatch";
            return false;
        }
        if (!pwrite_all(temps.fd, host.data(), host.size(), off, err)) return false;
        t.offset = off;
        out_idx << name << ' ' << off << ' ' << t.bytes << '\n';
        off += t.bytes;
    }
    if (::fsync(temps.fd) != 0) {
        err = "cannot sync native dense image";
        return false;
    }
    ::close(temps.fd);
    temps.fd = -1;
    out_idx.flush();
    if (!out_idx) {
        err = "cannot write native dense index";
        return false;
    }
    out_idx.close();
    const int idx_fd = ::open(idx_tmp.c_str(), O_RDONLY);
    if (idx_fd < 0 || ::fsync(idx_fd) != 0) {
        if (idx_fd >= 0) ::close(idx_fd);
        err = "cannot sync native dense index";
        return false;
    }
    ::close(idx_fd);
    std::error_code ec;
    fs::rename(tmp, dest, ec);
    if (ec) {
        err = "cannot publish native dense image";
        return false;
    }
    fs::rename(idx_tmp, idx_path, ec);
    if (ec) {
        err = "cannot publish native dense index";
        return false;
    }
    const int dir_fd = ::open(cache_dir.c_str(), O_RDONLY);
    if (dir_fd >= 0) {
        ::fsync(dir_fd);
        ::close(dir_fd);
    }
    temps.published = true;
    cache_time.finish("build");
    return true;
}

bool native_tokenizer_tables(const std::string& path,
                             std::map<std::string, std::vector<uint8_t>>& tables, std::string& err) {
    return kestrel::muse::tokenizer_tables(path, tables, err);
}

}  // namespace basalt::models::museglimmer
