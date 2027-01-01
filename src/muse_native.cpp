// Official Muse Glimmer NVFP4 directory index: read safetensors, honor KIR
// records, and realize NVFP4_PLANES for the existing museglimmer kernels.
#include "muse_native.hpp"
#include "load_order.hpp"
#include "../third_party/basalt/include/basalt/core/startup_timing.hpp"
#include "kestrel_weights.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include <simdjson.h>

namespace kestrel::muse {
namespace fs = std::filesystem;

std::string tensor_file(const NativeIndex& ix, const LiveTensor& t);
std::string tensor_file(const NativeIndex& ix, const KirTensor& t);
bool read_f32(const NativeIndex& ix, const std::string& name, float& value, std::string& err);

namespace {

constexpr const char* kOfficial[] = {
    "config.json",
    "hf_quant_config.json",
    "qat_quantization_spec.json",
    "model.safetensors.index.json",
    "model-00001-of-00005.safetensors",
    "model-00002-of-00005.safetensors",
    "model-00003-of-00005.safetensors",
    "model-00004-of-00005.safetensors",
    "model-00005-of-00005.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
};

bool fail(std::string& err, const std::string& message) {
    err = message;
    return false;
}

bool ends_with(const std::string& value, const std::string& suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool refuse_basalt(const fs::path& root, std::string& err) {
    std::error_code ec;
    if (fs::exists(root / "model.basalt", ec) || ends_with(root.filename().string(), ".basalt"))
        return fail(err, "refusing .basalt pack");
    if (!fs::is_directory(root, ec)) return true;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
        if (ends_with(entry.path().filename().string(), ".basalt"))
            return fail(err, "refusing .basalt pack");
    }
    return true;
}

bool pread_all(const std::string& path, std::uint64_t off, void* dst, std::uint64_t n, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return fail(err, "cannot open official shard");
    auto* p = static_cast<std::uint8_t*>(dst);
    std::uint64_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, p + got, (size_t)std::min<std::uint64_t>(n - got, 8ull << 20),
                                  (off_t)(off + got));
        if (r <= 0) {
            ::close(fd);
            return fail(err, "short read of official shard");
        }
        got += (std::uint64_t)r;
    }
    ::close(fd);
    return true;
}

std::int64_t rows_of(const KirTensor& t) {
    return t.shape.empty() ? 1 : (std::int64_t)t.shape[0];
}

std::int64_t cols_of(const KirTensor& t) {
    if (t.shape.size() < 2) return 1;
    return (std::int64_t)t.shape[1];
}

bool is_nvfp4_weight(const KirTensor& t) {
    return (t.format == "NVFP4" || t.format == "W4A16_NVFP4") && t.dtype == "U8" && t.shape.size() == 2;
}

bool need_kir(const NativeIndex& ix, const std::string& name, const KirTensor*& rec, std::string& err) {
    auto it = ix.kir.find(name);
    if (it == ix.kir.end()) return fail(err, "KIR tensor missing: " + name);
    rec = &it->second;
    return true;
}

void add_recipe(NativeIndex& ix, const std::string& name, Recipe rec) {
    ix.recipes.emplace(name, std::move(rec));
}

bool add_copy(NativeIndex& ix, const std::string& dest, const std::string& src, int type, std::string& err,
              bool reverse_2d = false) {
    const KirTensor* rec = nullptr;
    if (!need_kir(ix, src, rec, err)) return false;
    if (rec->format != "BF16" || rec->layout_path != "bf16-native")
        return fail(err, "layout identity mismatch: " + src + " is not BF16");
    Recipe r;
    r.kind = Recipe::Kind::Copy;
    r.srcs = {src};
    r.type = type;
    r.bytes = rec->size;
    r.shape = rec->shape;
    // Engine BF16 matrices use GGUF order: shape[0] is columns, shape[1] is rows.
    if (reverse_2d && r.shape.size() == 2) std::reverse(r.shape.begin(), r.shape.end());
    add_recipe(ix, dest, std::move(r));
    return true;
}

bool add_scalar(NativeIndex& ix, const std::string& dest, const std::string& src, std::string& err) {
    const KirTensor* rec = nullptr;
    if (!need_kir(ix, src, rec, err)) return false;
    if (rec->dtype != "F32" || rec->size != 4)
        return fail(err, "layout identity mismatch: " + src + " is not one F32");
    const std::string expect_path =
        rec->format == "NVFP4" ? "nvfp4-e2m1-block16" :
        rec->format == "W4A16_NVFP4" ? "w4a16-nvfp4-block16" :
        rec->format == "F32" ? "f32-native" : "";
    if (expect_path.empty() || rec->layout_path != expect_path)
        return fail(err, "layout identity mismatch: " + src + " layout path does not match format " + rec->format);
    Recipe r;
    r.kind = Recipe::Kind::Scalar;
    r.srcs = {src};
    r.type = kTypeF32;
    r.bytes = 4;
    r.shape = {1};
    add_recipe(ix, dest, std::move(r));
    return true;
}

bool add_fp4(NativeIndex& ix, const std::string& dest, const std::vector<std::string>& bases,
             std::string& err) {
    Recipe r;
    r.kind = Recipe::Kind::Nvfp4Planes;
    r.type = kTypeNvfp4Planes;
    std::int64_t rows = 0;
    std::int64_t K = 0;
    std::string format;
    float shared_scale = 0;
    bool have_scale = false;
    for (const std::string& base : bases) {
        const KirTensor *w = nullptr, *sc = nullptr, *s2 = nullptr;
        if (!need_kir(ix, base + ".weight", w, err) || !need_kir(ix, base + ".weight_scale", sc, err) ||
            !need_kir(ix, base + ".weight_scale_2", s2, err))
            return false;
        if (!is_nvfp4_weight(*w))
            return fail(err, "layout identity mismatch: " + base + ".weight is not NVFP4/W4A16_NVFP4");
        if (sc->dtype != "F8_E4M3" || sc->shape.size() != 2)
            return fail(err, "layout identity mismatch: " + base + ".weight_scale layout");
        if (s2->dtype != "F32" || s2->size != 4)
            return fail(err, "layout identity mismatch: " + base + ".weight_scale_2 layout");
        float scale = 0;
        if (!read_f32(ix, base + ".weight_scale_2", scale, err)) return false;
        if (!std::isfinite(scale) || scale <= 0.f)
            return fail(err, "layout identity mismatch: " + base + ".weight_scale_2 is not a positive scale");
        if (!have_scale) {
            shared_scale = scale;
            have_scale = true;
        } else if (scale != shared_scale) {
            return fail(err, "layout identity mismatch: stacked NVFP4 tensors have different tensor scales");
        }
        const std::int64_t part_rows = rows_of(*w);
        const std::int64_t part_k = cols_of(*w) * 2;
        if (part_k <= 0 || part_k % 64)
            return fail(err, "layout identity mismatch: " + base + " K is not a multiple of 64");
        if (rows_of(*sc) != part_rows || cols_of(*sc) != part_k / 16)
            return fail(err, "layout identity mismatch: " + base + " scale shape");
        if (K == 0) K = part_k;
        if (part_k != K) return fail(err, "layout identity mismatch: stacked NVFP4 K differs");
        if (format.empty()) format = w->format;
        if (w->format != format)
            return fail(err, "layout identity mismatch: stacked tensors mix formats");
        r.srcs.push_back(base + ".weight");
        r.srcs.push_back(base + ".weight_scale");
        r.rows.push_back(part_rows);
        rows += part_rows;
    }
    const std::int64_t padded = pad128(rows);
    r.cols = K;
    r.bytes = planes_bytes(padded, K);
    r.shape = {(std::uint64_t)K, (std::uint64_t)padded};
    add_recipe(ix, dest + ".weight", r);
    return add_scalar(ix, dest + ".scale", bases.front() + ".weight_scale_2", err);
}

void tile_scales(const std::uint8_t* src, std::int64_t rows, std::int64_t K, std::uint8_t* dst) {
    const std::int64_t groups = K / 16;
    for (std::int64_t r = 0; r < rows; ++r) {
        for (std::int64_t g = 0; g < groups; ++g) {
            const std::int64_t idx =
                ((r / 128) * (K / 64) + g / 4) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3);
            dst[idx] = src[r * groups + g];
        }
    }
}

bool add_cat(NativeIndex& ix, const std::string& dest, const std::vector<std::string>& srcs, int type,
             std::string& err) {
    Recipe r;
    r.kind = Recipe::Kind::Cat;
    r.type = type;
    std::uint64_t bytes = 0;
    std::uint64_t width = 0;
    for (const std::string& src : srcs) {
        const KirTensor* rec = nullptr;
        if (!need_kir(ix, src, rec, err)) return false;
        if (type == kTypeBF16 && rec->dtype != "BF16")
            return fail(err, "layout identity mismatch: " + src + " is not BF16");
        r.srcs.push_back(src);
        bytes += rec->size;
        if (rec->shape.size() == 1) width += rec->shape[0];
    }
    r.bytes = bytes;
    r.shape = width ? std::vector<std::uint64_t>{width} : std::vector<std::uint64_t>{bytes};
    add_recipe(ix, dest, std::move(r));
    return true;
}

bool add_mx8(NativeIndex& ix, const std::string& dest, const std::vector<std::string>& bases,
             std::string& err) {
    Recipe r;
    r.kind = Recipe::Kind::Mxfp8Blocks;
    r.type = kTypeMxfp8;
    std::int64_t rows = 0;
    std::int64_t K = 0;
    for (const std::string& base : bases) {
        const KirTensor *w = nullptr, *sc = nullptr;
        if (!need_kir(ix, base + ".weight", w, err) || !need_kir(ix, base + ".weight_scale_inv", sc, err))
            return false;
        if (w->format != "MXFP8" || w->dtype != "F8_E4M3" || w->shape.size() != 2)
            return fail(err, "layout identity mismatch: " + base + ".weight is not MXFP8");
        if (sc->dtype != "U8" || sc->shape.size() != 2)
            return fail(err, "layout identity mismatch: " + base + ".weight_scale_inv layout");
        const std::int64_t part_rows = rows_of(*w);
        const std::int64_t part_k = cols_of(*w);
        if (part_k <= 0 || part_k % 128)
            return fail(err, "layout identity mismatch: " + base + " K is not a multiple of 128");
        if (rows_of(*sc) != part_rows || cols_of(*sc) != part_k / 32)
            return fail(err, "layout identity mismatch: " + base + " MXFP8 scale shape");
        if (K == 0) K = part_k;
        if (part_k != K) return fail(err, "layout identity mismatch: stacked MXFP8 K differs");
        r.srcs.push_back(base + ".weight");
        r.srcs.push_back(base + ".weight_scale_inv");
        r.rows.push_back(part_rows);
        rows += part_rows;
    }
    r.cols = K;
    r.bytes = mx8_bytes(rows, K);
    r.shape = {(std::uint64_t)K, (std::uint64_t)rows};
    add_recipe(ix, dest, std::move(r));
    return true;
}

bool bind_vision_recipes(NativeIndex& ix, std::string& err) {
    const std::string patch = "model.vision_tower.patch_embedder.patch_embedding.weight";
    if (!ix.kir.count(patch)) return true;
    int n_layers = 0;
    for (const auto& [name, _] : ix.kir) {
        const std::string prefix = "model.vision_tower.layers.";
        if (name.rfind(prefix, 0) != 0) continue;
        const auto rest = name.substr(prefix.size());
        const auto dot = rest.find('.');
        if (dot == std::string::npos) continue;
        n_layers = std::max(n_layers, std::stoi(rest.substr(0, dot)) + 1);
    }
    if (n_layers <= 0) return fail(err, "model.kir has a Muse vision patch embedder and no vision layers");
    if (!add_copy(ix, "v.patch_embd", patch, kTypeBF16, err) ||
        !add_copy(ix, "v.position_embd", "model.vision_tower.patch_embedder.position_embedding_table.weight",
                  kTypeBF16, err) ||
        !add_copy(ix, "v.ln_pre.weight", "model.vision_tower.ln_pre.weight", kTypeBF16, err) ||
        !add_copy(ix, "v.ln_pre.bias", "model.vision_tower.ln_pre.bias", kTypeBF16, err) ||
        !add_copy(ix, "v.ln_post.weight", "model.vision_tower.ln_post.weight", kTypeBF16, err) ||
        !add_copy(ix, "v.ln_post.bias", "model.vision_tower.ln_post.bias", kTypeBF16, err) ||
        !add_copy(ix, "v.adapter_fc1", "model.vision_adapter.fc1.weight", kTypeBF16, err) ||
        !add_copy(ix, "v.adapter_fc2", "model.vision_adapter.fc2.weight", kTypeBF16, err) ||
        !add_copy(ix, "v.projection", "model.vision_projection.weight", kTypeBF16, err))
        return false;
    for (int l = 0; l < n_layers; ++l) {
        const std::string L = "model.vision_tower.layers." + std::to_string(l) + ".";
        const std::string b = "v.blk." + std::to_string(l) + ".";
        if (!add_copy(ix, b + "ln1.weight", L + "norm1.weight", kTypeBF16, err) ||
            !add_copy(ix, b + "ln1.bias", L + "norm1.bias", kTypeBF16, err) ||
            !add_copy(ix, b + "ln2.weight", L + "norm2.weight", kTypeBF16, err) ||
            !add_copy(ix, b + "ln2.bias", L + "norm2.bias", kTypeBF16, err) ||
            !add_mx8(ix, b + "attn_qkv.weight", {L + "attn.q_proj", L + "attn.k_proj", L + "attn.v_proj"},
                     err) ||
            !add_cat(ix, b + "attn_qkv.bias",
                     {L + "attn.q_proj.bias", L + "attn.k_proj.bias", L + "attn.v_proj.bias"}, kTypeBF16,
                     err) ||
            !add_mx8(ix, b + "attn_out.weight", {L + "attn.proj"}, err) ||
            !add_copy(ix, b + "attn_out.bias", L + "attn.proj.bias", kTypeBF16, err) ||
            !add_fp4(ix, b + "ffn_up", {L + "mlp.fc1"}, err) ||
            !add_copy(ix, b + "ffn_up.bias", L + "mlp.fc1.bias", kTypeBF16, err) ||
            !add_mx8(ix, b + "ffn_down.weight", {L + "mlp.fc2"}, err) ||
            !add_copy(ix, b + "ffn_down.bias", L + "mlp.fc2.bias", kTypeBF16, err))
            return false;
        const KirTensor* fc1 = nullptr;
        if (!need_kir(ix, L + "mlp.fc1.weight", fc1, err)) return false;
        if (fc1->format != "W4A16_NVFP4")
            return fail(err, "layout identity mismatch: vision fc1 must stay W4A16_NVFP4");
    }
    return true;
}

bool add_fp4_slice(NativeIndex& ix, const std::string& dest, const std::string& src, int slice, int slices,
                   std::string& err) {
    const KirTensor *w = nullptr, *sc = nullptr, *s2 = nullptr;
    if (!need_kir(ix, src + ".weight", w, err) || !need_kir(ix, src + ".weight_scale", sc, err) ||
        !need_kir(ix, src + ".weight_scale_2", s2, err))
        return false;
    if (!is_nvfp4_weight(*w) || w->format != "W4A16_NVFP4")
        return fail(err, "layout identity mismatch: " + src + ".weight is not W4A16_NVFP4");
    const std::int64_t rows = rows_of(*w);
    const std::int64_t full_k = cols_of(*w) * 2;
    if (slices <= 0 || full_k % slices || (full_k / slices) % 64)
        return fail(err, "layout identity mismatch: " + src + " cannot split by 64-value groups");
    const std::int64_t K = full_k / slices;
    if (rows_of(*sc) != rows || cols_of(*sc) != full_k / 16)
        return fail(err, "layout identity mismatch: " + src + " scale shape");
    float scale = 0;
    if (!read_f32(ix, src + ".weight_scale_2", scale, err)) return false;
    if (!std::isfinite(scale) || scale <= 0.f)
        return fail(err, "layout identity mismatch: " + src + ".weight_scale_2 is not a positive scale");
    Recipe r;
    r.kind = Recipe::Kind::Nvfp4Planes;
    r.type = kTypeNvfp4Planes;
    r.srcs = {src + ".weight", src + ".weight_scale"};
    r.rows = {rows};
    r.cols = K;
    r.slice = slice;
    r.slices = slices;
    r.full_k = full_k;
    const std::int64_t padded = pad128(rows);
    r.bytes = planes_bytes(padded, K);
    r.shape = {(std::uint64_t)K, (std::uint64_t)padded};
    add_recipe(ix, dest + ".weight", r);
    return add_scalar(ix, dest + ".scale", src + ".weight_scale_2", err);
}

bool bind_dflash_recipes(NativeIndex& ix, std::string& err) {
    if (!ix.kir.count("fc.weight")) {
        ix.dflash = false;
        return true;
    }
    int n_layers = 0;
    for (const auto& [name, _] : ix.kir) {
        if (name.rfind("layers.", 0) != 0) continue;
        const auto rest = name.substr(7);
        const auto dot = rest.find('.');
        if (dot == std::string::npos) continue;
        n_layers = std::max(n_layers, std::stoi(rest.substr(0, dot)) + 1);
    }
    if (n_layers <= 0) return fail(err, "model.kir has assistant fc and no drafter layers");
    const KirTensor* fc = nullptr;
    if (!need_kir(ix, "fc.weight", fc, err)) return false;
    if (fc->shape.size() != 2) return fail(err, "assistant fc must stay one [H][5H] tensor");
    const std::int64_t hidden = rows_of(*fc);
    const std::int64_t full_k = cols_of(*fc) * 2;
    if (hidden <= 0 || full_k % hidden)
        return fail(err, "assistant fc must stay one [H][nH] tensor");
    const int slices = (int)(full_k / hidden);
    if (slices < 1) return fail(err, "assistant fc has no target-layer slices");
    for (int j = 0; j < slices; ++j) {
        if (!add_fp4_slice(ix, "dflash.fc." + std::to_string(j), "fc", j, slices, err)) return false;
    }
    if (!add_copy(ix, "dflash.hidden_norm.weight", "hidden_norm.weight", kTypeBF16, err) ||
        !add_copy(ix, "dflash.norm.weight", "norm.weight", kTypeBF16, err) ||
        !add_copy(ix, "dflash.selector.hidden.weight", "candidate_selector.hidden_projection.weight",
                  kTypeBF16, err, true) ||
        !add_copy(ix, "dflash.selector.pred", "candidate_selector.predecessor_codebook", kTypeBF16, err,
                  true) ||
        !add_copy(ix, "dflash.selector.succ", "candidate_selector.successor_codebook", kTypeBF16, err, true))
        return false;
    static const char* fp4[][2] = {
        {"attn_q", "self_attn.q_proj"}, {"attn_k", "self_attn.k_proj"}, {"attn_v", "self_attn.v_proj"},
        {"attn_output", "self_attn.o_proj"}, {"ffn_gate", "mlp.gate_proj"}, {"ffn_up", "mlp.up_proj"},
        {"ffn_down", "mlp.down_proj"},
    };
    static const char* bf16[][2] = {
        {"attn_norm.weight", "input_layernorm.weight"},
        {"post_attention_norm.weight", "post_attention_layernorm.weight"},
        {"attn_q_norm.weight", "self_attn.q_norm.weight"},
        {"attn_k_norm.weight", "self_attn.k_norm.weight"},
        {"attn_conv.base", "attention_conv.base_kernel"},
        {"attn_conv.weight", "attention_conv.kernel_projection.weight"},
        {"ffn_conv.base", "mlp_conv.base_kernel"},
        {"ffn_conv.weight", "mlp_conv.kernel_projection.weight"},
    };
    for (int l = 0; l < n_layers; ++l) {
        const std::string L = "layers." + std::to_string(l) + ".";
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        for (const auto& pair : fp4) {
            if (!add_fp4(ix, b + pair[0], {L + pair[1]}, err)) return false;
            const KirTensor* w = nullptr;
            if (!need_kir(ix, L + pair[1] + ".weight", w, err)) return false;
            if (w->format != "W4A16_NVFP4")
                return fail(err, "layout identity mismatch: assistant projections must stay W4A16_NVFP4");
        }
        for (const auto& pair : bf16) {
            const bool matrix = std::string(pair[0]).find("conv.weight") != std::string::npos;
            if (!add_copy(ix, b + pair[0], L + pair[1], kTypeBF16, err, matrix)) return false;
        }
    }
    ix.dflash = true;
    return true;
}

}  // namespace

std::string tensor_file(const NativeIndex& ix, const LiveTensor& t) {
    const std::string& root = t.root.empty() ? ix.root : t.root;
    return (fs::path(root) / t.shard).string();
}

std::string tensor_file(const NativeIndex& ix, const KirTensor& t) {
    const std::string& root = t.source == "assistant" && !ix.assistant_root.empty()
        ? ix.assistant_root : ix.root;
    return (fs::path(root) / t.shard).string();
}

bool read_f32(const NativeIndex& ix, const std::string& name, float& value, std::string& err) {
    auto it = ix.live.find(name);
    if (it == ix.live.end() || it->second.size != 4)
        return fail(err, "layout identity mismatch: " + name + " is not one F32");
    std::uint32_t bits = 0;
    if (!pread_all(tensor_file(ix, it->second), it->second.offset, &bits, 4, err))
        return false;
    std::memcpy(&value, &bits, 4);
    return true;
}

std::int64_t pad128(std::int64_t n) { return (n + 127) / 128 * 128; }

std::uint64_t planes_bytes(std::int64_t rows, std::int64_t K) {
    return (std::uint64_t)rows * (std::uint64_t)K / 64 * 36;
}

std::uint64_t mx8_bytes(std::int64_t rows, std::int64_t K) {
    return (std::uint64_t)rows * (std::uint64_t)(K / 128) * 132;
}

bool is_official_dir(const fs::path& path) {
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return false;
    if (!fs::is_regular_file(path / "config.json", ec) ||
        !fs::is_regular_file(path / "hf_quant_config.json", ec))
        return false;
    if (kestrel::is_converted_only_pack(path))
        return kestrel::kestrel_pack_family(path) == "muse-nvfp4" &&
               fs::is_regular_file(path / "tokenizer.json", ec) &&
               fs::is_regular_file(path / "muse-native-dense.bin", ec);
    for (const char* name : kOfficial)
        if (!fs::is_regular_file(path / name, ec)) return false;
    return true;
}

bool index_packed_live(const fs::path& root, const std::string& image, const std::string& source,
                       std::map<std::string, LiveTensor>& live, std::string& err) {
    std::map<std::string, kestrel::PackedTensor> packed;
    const bool ok = image == "native-assistant.bin"
        ? kestrel::index_converted_assistant(root, packed, err)
        : kestrel::read_packed_index(root, image, packed, err);
    if (!ok) return false;
    for (auto& [key, rec] : packed) {
        LiveTensor t;
        t.shard = rec.image;
        t.dtype = rec.dtype;
        t.shape = rec.shape;
        t.offset = rec.offset;
        t.size = rec.bytes;
        t.root = root.string();
        t.source = source;
        if (!live.emplace(key, std::move(t)).second)
            return fail(err, "duplicate official tensor: " + key);
    }
    return true;
}

bool index_shards(const fs::path& root, std::map<std::string, LiveTensor>& live, std::string& err) {
    live.clear();
    if (kestrel::is_converted_only_pack(root))
        return index_packed_live(root, "muse-native-dense.bin", "target", live, err);
    for (int i = 1; i <= 5; ++i) {
        char name[64];
        std::snprintf(name, sizeof name, "model-%05d-of-00005.safetensors", i);
        const fs::path path = root / name;
        std::uint8_t prefix[8];
        if (!pread_all(path.string(), 0, prefix, 8, err)) return false;
        std::uint64_t header = 0;
        for (int b = 7; b >= 0; --b) header = (header << 8) | prefix[b];
        if (header == 0 || header > 100000000ull)
            return fail(err, std::string("invalid safetensors header: ") + name);
        std::string text(header, '\0');
        if (!pread_all(path.string(), 8, text.data(), header, err)) return false;
        simdjson::dom::parser parser;
        simdjson::dom::element json;
        if (parser.parse(text).get(json) || !json.is_object())
            return fail(err, std::string("safetensors JSON: ") + name);
        const std::uint64_t base = 8 + header;
        for (auto field : json.get_object()) {
            const std::string key(field.key);
            if (key == "__metadata__") continue;
            if (!field.value.is_object()) return fail(err, "safetensors tensor is not an object: " + key);
            LiveTensor t;
            t.shard = name;
            auto dtype = field.value["dtype"];
            auto shape = field.value["shape"];
            auto offs = field.value["data_offsets"];
            if (dtype.error() || !dtype.value().is_string())
                return fail(err, "missing dtype: " + key);
            t.dtype = std::string(dtype.value().get_string().value());
            if (shape.error() || !shape.value().is_array())
                return fail(err, "missing shape: " + key);
            for (auto dim : shape.value().get_array()) {
                std::uint64_t v = 0;
                if (dim.get(v)) return fail(err, "invalid shape: " + key);
                t.shape.push_back(v);
            }
            if (offs.error() || !offs.value().is_array())
                return fail(err, "missing data_offsets: " + key);
            std::uint64_t bounds[2] = {0, 0};
            int n = 0;
            for (auto item : offs.value().get_array()) {
                if (n >= 2 || item.get(bounds[n])) return fail(err, "invalid data_offsets: " + key);
                ++n;
            }
            if (n != 2 || bounds[1] < bounds[0]) return fail(err, "invalid data_offsets: " + key);
            t.offset = base + bounds[0];
            t.size = bounds[1] - bounds[0];
            t.root = root.string();
            t.source = "target";
            if (!live.emplace(key, std::move(t)).second)
                return fail(err, "duplicate official tensor: " + key);
        }
    }
    if (live.empty()) return fail(err, "official Muse shards contain no tensors");
    return true;
}

bool index_assistant_shard(const fs::path& root, std::map<std::string, LiveTensor>& live, std::string& err) {
    if (kestrel::is_converted_only_pack(root) ||
        (!fs::is_regular_file(root / "model.safetensors") &&
         fs::is_regular_file(root / "native-assistant.bin"))) {
        const fs::path pack = fs::is_regular_file(root / "native-assistant.bin") ? root : root.parent_path();
        std::map<std::string, LiveTensor> assistant;
        if (!index_packed_live(pack, "native-assistant.bin", "assistant", assistant, err)) return false;
        if (assistant.size() != 153) return fail(err, "assistant tensor count is not 153");
        for (auto& [name, tensor] : assistant) {
            if (!live.emplace(name, std::move(tensor)).second)
                return fail(err, "duplicate official tensor: " + name);
        }
        return true;
    }
    const fs::path path = root / "model.safetensors";
    std::uint8_t prefix[8];
    if (!pread_all(path.string(), 0, prefix, 8, err)) return false;
    std::uint64_t header = 0;
    for (int b = 7; b >= 0; --b) header = (header << 8) | prefix[b];
    if (header == 0 || header > 100000000ull)
        return fail(err, "invalid safetensors header: model.safetensors");
    std::string text(header, '\0');
    if (!pread_all(path.string(), 8, text.data(), header, err)) return false;
    simdjson::dom::parser parser;
    simdjson::dom::element json;
    if (parser.parse(text).get(json) || !json.is_object())
        return fail(err, "safetensors JSON: model.safetensors");
    const std::uint64_t base = 8 + header;
    int count = 0;
    for (auto field : json.get_object()) {
        const std::string key(field.key);
        if (key == "__metadata__") continue;
        if (!field.value.is_object()) return fail(err, "safetensors tensor is not an object: " + key);
        LiveTensor t;
        t.shard = "model.safetensors";
        t.root = root.string();
        t.source = "assistant";
        auto dtype = field.value["dtype"];
        auto shape = field.value["shape"];
        auto offs = field.value["data_offsets"];
        if (dtype.error() || !dtype.value().is_string())
            return fail(err, "missing dtype: " + key);
        t.dtype = std::string(dtype.value().get_string().value());
        if (shape.error() || !shape.value().is_array())
            return fail(err, "missing shape: " + key);
        for (auto dim : shape.value().get_array()) {
            std::uint64_t v = 0;
            if (dim.get(v)) return fail(err, "invalid shape: " + key);
            t.shape.push_back(v);
        }
        if (offs.error() || !offs.value().is_array())
            return fail(err, "missing data_offsets: " + key);
        std::uint64_t bounds[2] = {0, 0};
        int n = 0;
        for (auto item : offs.value().get_array()) {
            if (n >= 2 || item.get(bounds[n])) return fail(err, "invalid data_offsets: " + key);
            ++n;
        }
        if (n != 2 || bounds[1] < bounds[0]) return fail(err, "invalid data_offsets: " + key);
        t.offset = base + bounds[0];
        t.size = bounds[1] - bounds[0];
        if (!live.emplace(key, std::move(t)).second)
            return fail(err, "duplicate official tensor: " + key);
        ++count;
    }
    if (count != 153) return fail(err, "assistant tensor count is not 153");
    return true;
}

bool match_kir(const std::map<std::string, LiveTensor>& live, const std::map<std::string, KirTensor>& kir,
               std::string& err) {
    if (kir.size() != live.size())
        return fail(err, "KIR tensor inventory does not match the official shards");
    auto it = live.begin();
    for (const auto& [name, rec] : kir) {
        while (it != live.end() && it->first < name) ++it;
        if (it == live.end() || it->first != name) return fail(err, "KIR tensor missing from official shards: " + name);
        const LiveTensor& got = it++->second;
        const bool packed = got.shard == "muse-native-dense.bin" || got.shard == "native-assistant.bin";
        if (packed) {
            if (got.dtype != rec.dtype || got.shape != rec.shape || got.size != rec.size)
                return fail(err, "KIR tensor mismatch: " + name);
        } else if (got.shard != rec.shard || got.dtype != rec.dtype || got.shape != rec.shape ||
                   got.offset != rec.offset || got.size != rec.size) {
            return fail(err, "KIR tensor mismatch: " + name);
        }
        if (!rec.source.empty() && !got.source.empty() && rec.source != got.source)
            return fail(err, "KIR tensor source mismatch: " + name);
        if (rec.format != "NVFP4" && rec.format != "W4A16_NVFP4" && rec.format != "MXFP8" &&
            rec.format != "BF16" && rec.format != "F32")
            return fail(err, "unknown format on KIR tensor " + name);
        const std::string expect_path =
            rec.format == "NVFP4" ? "nvfp4-e2m1-block16" :
            rec.format == "W4A16_NVFP4" ? "w4a16-nvfp4-block16" :
            rec.format == "MXFP8" ? "mxfp8-e4m3-block32" :
            rec.format == "BF16" ? "bf16-native" : "f32-native";
        if (rec.layout_path != expect_path)
            return fail(err, "layout identity mismatch: tensor " + name +
                        " layout path does not match format " + rec.format);
    }
    return true;
}

bool bind_text_recipes(NativeIndex& ix, std::string& err) {
    ix.recipes.clear();
    if (ix.load_order.empty()) ix.load_order = ix.mapping.load_order;
    if (ix.load_order.empty()) return fail(err, "layout identity mismatch: missing load_order");
    int n_layers = 0;
    for (const auto& [name, _] : ix.kir) {
        const std::string prefix = "model.language_model.layers.";
        if (name.rfind(prefix, 0) != 0) continue;
        const auto rest = name.substr(prefix.size());
        const auto dot = rest.find('.');
        if (dot == std::string::npos) continue;
        n_layers = std::max(n_layers, std::stoi(rest.substr(0, dot)) + 1);
    }
    if (n_layers <= 0) return fail(err, "model.kir has no Muse language layers");

    const LoadOrderIndex seen(ix.load_order);
    auto ready_fp4 = [&](const std::vector<std::string>& bases) {
        for (const std::string& base : bases) {
            if (!seen.contains(base + ".weight") || !seen.contains(base + ".weight_scale") ||
                !seen.contains(base + ".weight_scale_2"))
                return false;
        }
        return true;
    };
    auto bind_recipes = [&]() -> bool {
        if (ready_fp4({"model.language_model.embed_tokens"}) && !ix.recipes.count("token_embd.weight")) {
            if (!add_fp4(ix, "token_embd", {"model.language_model.embed_tokens"}, err)) return false;
        }
        if (ready_fp4({"lm_head"}) && !ix.recipes.count("output.weight")) {
            if (!add_fp4(ix, "output", {"lm_head"}, err)) return false;
        }
        if (seen.contains("model.language_model.norm.weight") && !ix.recipes.count("output_norm.weight")) {
            if (!add_copy(ix, "output_norm.weight", "model.language_model.norm.weight", kTypeBF16, err))
                return false;
        }
        for (int l = 0; l < n_layers; ++l) {
            const std::string L = "model.language_model.layers." + std::to_string(l) + ".";
            const std::string b = "blk." + std::to_string(l) + ".";
            if (seen.contains(L + "input_layernorm.weight") && !ix.recipes.count(b + "attn_norm.weight")) {
                if (!add_copy(ix, b + "attn_norm.weight", L + "input_layernorm.weight", kTypeBF16, err))
                    return false;
            }
            const std::vector<std::string> qgkv = {
                L + "self_attn.q_proj", L + "self_attn.gate_proj", L + "self_attn.k_proj",
                L + "self_attn.v_proj"};
            if (ready_fp4(qgkv) && !ix.recipes.count(b + "attn_qgkv.weight")) {
                if (!add_fp4(ix, b + "attn_qgkv", qgkv, err)) return false;
            }
            if (ready_fp4({L + "self_attn.o_proj"}) && !ix.recipes.count(b + "attn_output.weight")) {
                if (!add_fp4(ix, b + "attn_output", {L + "self_attn.o_proj"}, err)) return false;
            }
            if (seen.contains(L + "post_attention_layernorm.weight") &&
                !ix.recipes.count(b + "post_attention_norm.weight")) {
                if (!add_copy(ix, b + "post_attention_norm.weight", L + "post_attention_layernorm.weight",
                              kTypeBF16, err))
                    return false;
            }
            if (seen.contains(L + "pre_feedforward_layernorm.weight") &&
                !ix.recipes.count(b + "ffn_norm.weight")) {
                if (!add_copy(ix, b + "ffn_norm.weight", L + "pre_feedforward_layernorm.weight", kTypeBF16,
                              err))
                    return false;
            }
            if (ready_fp4({L + "mlp.gate_proj"}) && !ix.recipes.count(b + "ffn_gate.weight")) {
                if (!add_fp4(ix, b + "ffn_gate", {L + "mlp.gate_proj"}, err)) return false;
            }
            if (ready_fp4({L + "mlp.up_proj"}) && !ix.recipes.count(b + "ffn_up.weight")) {
                if (!add_fp4(ix, b + "ffn_up", {L + "mlp.up_proj"}, err)) return false;
            }
            if (ready_fp4({L + "mlp.down_proj"}) && !ix.recipes.count(b + "ffn_down.weight")) {
                if (!add_fp4(ix, b + "ffn_down", {L + "mlp.down_proj"}, err)) return false;
            }
            if (seen.contains(L + "mlp.gate_proj.input_scale") &&
                !ix.recipes.count(b + "ffn_gate.input_scale")) {
                if (!add_scalar(ix, b + "ffn_gate.input_scale", L + "mlp.gate_proj.input_scale", err))
                    return false;
            }
            if (seen.contains(L + "mlp.up_proj.input_scale") && !ix.recipes.count(b + "ffn_up.input_scale")) {
                if (!add_scalar(ix, b + "ffn_up.input_scale", L + "mlp.up_proj.input_scale", err))
                    return false;
            }
            if (seen.contains(L + "mlp.down_proj.input_scale") &&
                !ix.recipes.count(b + "ffn_down.input_scale")) {
                if (!add_scalar(ix, b + "ffn_down.input_scale", L + "mlp.down_proj.input_scale", err))
                    return false;
            }
            if (seen.contains(L + "post_feedforward_layernorm.weight") &&
                !ix.recipes.count(b + "post_ffw_norm.weight")) {
                if (!add_copy(ix, b + "post_ffw_norm.weight", L + "post_feedforward_layernorm.weight",
                              kTypeBF16, err))
                    return false;
            }
            if (ix.recipes.count(b + "ffn_gate.weight") && ix.recipes.count(b + "ffn_up.weight")) {
                const KirTensor *gate = nullptr, *up = nullptr;
                if (!need_kir(ix, L + "mlp.gate_proj.weight", gate, err) ||
                    !need_kir(ix, L + "mlp.up_proj.weight", up, err))
                    return false;
                if (gate->format != "NVFP4" || up->format != "NVFP4")
                    return fail(err, "layout identity mismatch: MLP tensors must stay NVFP4");
                float gate_in = 0, up_in = 0;
                if (!read_f32(ix, L + "mlp.gate_proj.input_scale", gate_in, err) ||
                    !read_f32(ix, L + "mlp.up_proj.input_scale", up_in, err))
                    return false;
                if (gate_in != up_in)
                    return fail(err, "layout identity mismatch: MLP gate and up input scales differ");
            }
            if (ix.recipes.count(b + "attn_qgkv.weight")) {
                const KirTensor* q = nullptr;
                if (!need_kir(ix, L + "self_attn.q_proj.weight", q, err)) return false;
                if (q->format != "W4A16_NVFP4")
                    return fail(err, "layout identity mismatch: attention tensors must stay W4A16_NVFP4");
            }
        }
        return true;
    };

    for (const std::string& name : ix.load_order) {
        if (!ix.kir.count(name)) return fail(err, "KIR tensor missing: " + name);
    }
    // Bind only after validating membership, so each gate/up scale pair
    // is read once even when many more tensors follow it.
    if (!bind_recipes()) return false;
    auto need_dest = [&](const std::string& name) {
        return ix.recipes.count(name) ? true
                                      : fail(err, "layout identity mismatch: load_order did not bind " + name);
    };
    if (!need_dest("token_embd.weight") || !need_dest("output.weight") || !need_dest("output_norm.weight"))
        return false;
    for (int l = 0; l < n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (!need_dest(b + "attn_norm.weight") || !need_dest(b + "attn_qgkv.weight") ||
            !need_dest(b + "attn_output.weight") || !need_dest(b + "post_attention_norm.weight") ||
            !need_dest(b + "ffn_norm.weight") || !need_dest(b + "ffn_gate.weight") ||
            !need_dest(b + "ffn_up.weight") || !need_dest(b + "ffn_down.weight") ||
            !need_dest(b + "ffn_gate.input_scale") || !need_dest(b + "ffn_up.input_scale") ||
            !need_dest(b + "ffn_down.input_scale") || !need_dest(b + "post_ffw_norm.weight"))
            return false;
    }
    if (!bind_vision_recipes(ix, err)) return false;
    return bind_dflash_recipes(ix, err);
}

bool realize(const NativeIndex& ix, const std::string& name, std::vector<std::uint8_t>& out,
             std::string& err) {
    auto it = ix.recipes.find(name);
    if (it == ix.recipes.end()) return fail(err, name + " is missing from the official Muse recipe");
    const Recipe& rec = it->second;
    auto kir = [&](const std::string& n) -> const KirTensor* {
        auto s = ix.kir.find(n);
        return s == ix.kir.end() ? nullptr : &s->second;
    };
    if (rec.kind == Recipe::Kind::Copy || rec.kind == Recipe::Kind::Scalar) {
        const KirTensor* t = kir(rec.srcs[0]);
        if (!t) return fail(err, "missing " + rec.srcs[0]);
        out.resize(t->size);
        return pread_all(tensor_file(ix, *t), t->offset, out.data(), t->size, err);
    }
    if (rec.kind == Recipe::Kind::Cat) {
        out.clear();
        for (const std::string& src : rec.srcs) {
            const KirTensor* t = kir(src);
            if (!t) return fail(err, "missing " + src);
            const size_t at = out.size();
            out.resize(at + t->size);
            if (!pread_all(tensor_file(ix, *t), t->offset, out.data() + at, t->size, err))
                return false;
        }
        if (out.size() != rec.bytes) return fail(err, name + " concat size mismatch");
        return true;
    }
    if (rec.kind == Recipe::Kind::Mxfp8Blocks) {
        const std::int64_t K = rec.cols;
        if (K <= 0 || K % 128) return fail(err, name + " MXFP8 K is not a multiple of 128");
        std::int64_t rows = 0;
        for (std::int64_t r : rec.rows) rows += r;
        out.assign((size_t)mx8_bytes(rows, K), 0);
        std::int64_t at = 0;
        std::vector<std::uint8_t> codes;
        std::vector<std::uint8_t> scales;
        for (size_t i = 0; i < rec.rows.size(); ++i) {
            const KirTensor* w = kir(rec.srcs[i * 2]);
            const KirTensor* sc = kir(rec.srcs[i * 2 + 1]);
            if (!w || !sc) return fail(err, "missing MXFP8 source for " + name);
            const std::int64_t part = rec.rows[i];
            const std::uint64_t code_bytes = (std::uint64_t)part * (std::uint64_t)K;
            const std::uint64_t scale_bytes = (std::uint64_t)part * (std::uint64_t)(K / 32);
            if (w->size != code_bytes)
                return fail(err, rec.srcs[i * 2] + " size does not match the MXFP8 codes");
            if (sc->size != scale_bytes)
                return fail(err, rec.srcs[i * 2 + 1] + " size does not match the MXFP8 scales");
            codes.resize((size_t)code_bytes);
            scales.resize((size_t)scale_bytes);
            if (!pread_all(tensor_file(ix, *w), w->offset, codes.data(), code_bytes, err) ||
                !pread_all(tensor_file(ix, *sc), sc->offset, scales.data(), scale_bytes, err))
                return false;
            for (std::int64_t r = 0; r < part; ++r) {
                const std::uint8_t* rc = codes.data() + (size_t)r * (size_t)K;
                const std::uint8_t* rs = scales.data() + (size_t)r * (size_t)(K / 32);
                std::uint8_t* ro = out.data() + (size_t)(at + r) * (size_t)(K / 128) * 132;
                for (std::int64_t g = 0; g < K / 128; ++g) {
                    std::uint8_t* blk = ro + g * 132;
                    for (int s = 0; s < 4; ++s) {
                        if (rs[g * 4 + s] == 0xFF)
                            return fail(err, rec.srcs[i * 2 + 1] + " has a NaN UE8M0 scale");
                        blk[s] = rs[g * 4 + s];
                    }
                    for (int c = 0; c < 128; ++c) {
                        if ((rc[g * 128 + c] & 0x7F) == 0x7F)
                            return fail(err, rec.srcs[i * 2] + " has a NaN E4M3 code");
                        blk[4 + c] = rc[g * 128 + c];
                    }
                }
            }
            at += part;
        }
        return true;
    }
    if (rec.kind != Recipe::Kind::Nvfp4Planes) return fail(err, "unknown native Muse recipe");
    std::int64_t rows = 0;
    for (std::int64_t r : rec.rows) rows += r;
    const std::int64_t padded = pad128(rows);
    const std::int64_t K = rec.cols;
    out.assign((size_t)planes_bytes(padded, K), 0);
    std::uint8_t* codes = out.data();
    std::vector<std::uint8_t> scales((size_t)padded * (size_t)(K / 16), 0);
    if (rec.slice >= 0) {
        const KirTensor* w = kir(rec.srcs[0]);
        const KirTensor* sc = kir(rec.srcs[1]);
        if (!w || !sc) return fail(err, "missing NVFP4 source for " + name);
        const std::int64_t full_k = rec.full_k;
        if (full_k <= 0 || rec.slices <= 0 || full_k != K * rec.slices)
            return fail(err, name + " fc slice geometry is invalid");
        const std::uint64_t full_code = (std::uint64_t)rows * (std::uint64_t)(full_k / 2);
        const std::uint64_t full_scale = (std::uint64_t)rows * (std::uint64_t)(full_k / 16);
        if (w->size != full_code)
            return fail(err, rec.srcs[0] + " size does not match the NVFP4 code plane");
        if (sc->size != full_scale)
            return fail(err, rec.srcs[1] + " size does not match the NVFP4 scale plane");
        std::vector<std::uint8_t> full_codes((size_t)full_code);
        std::vector<std::uint8_t> full_scales((size_t)full_scale);
        if (!pread_all(tensor_file(ix, *w), w->offset, full_codes.data(), full_code, err) ||
            !pread_all(tensor_file(ix, *sc), sc->offset, full_scales.data(), full_scale, err))
            return false;
        for (std::int64_t r = 0; r < rows; ++r) {
            std::memcpy(codes + r * (K / 2),
                        full_codes.data() + r * (full_k / 2) + rec.slice * (K / 2), (size_t)(K / 2));
            std::memcpy(scales.data() + r * (K / 16),
                        full_scales.data() + r * (full_k / 16) + rec.slice * (K / 16),
                        (size_t)(K / 16));
        }
        tile_scales(scales.data(), padded, K, out.data() + padded * K / 2);
        return true;
    }
    std::int64_t at = 0;
    for (size_t i = 0; i < rec.rows.size(); ++i) {
        const KirTensor* w = kir(rec.srcs[i * 2]);
        const KirTensor* sc = kir(rec.srcs[i * 2 + 1]);
        if (!w || !sc) return fail(err, "missing NVFP4 source for " + name);
        const std::int64_t part = rec.rows[i];
        const std::uint64_t code_bytes = (std::uint64_t)part * (std::uint64_t)(K / 2);
        const std::uint64_t scale_bytes = (std::uint64_t)part * (std::uint64_t)(K / 16);
        if (w->size != code_bytes)
            return fail(err, rec.srcs[i * 2] + " size does not match the NVFP4 code plane");
        if (sc->size != scale_bytes)
            return fail(err, rec.srcs[i * 2 + 1] + " size does not match the NVFP4 scale plane");
        if (!pread_all(tensor_file(ix, *w), w->offset, codes + at * (K / 2), code_bytes, err))
            return false;
        if (!pread_all(tensor_file(ix, *sc), sc->offset, scales.data() + at * (K / 16), scale_bytes, err))
            return false;
        at += part;
    }
    tile_scales(scales.data(), padded, K, out.data() + padded * K / 2);
    return true;
}

bool open_native_index(const fs::path& root, const fs::path& cache, NativeIndex& ix, std::string& err,
                       bool pin_official) {
    ix = NativeIndex{};
    if (!refuse_basalt(root, err)) return false;
    if (!is_official_dir(root)) return fail(err, "not an official Muse NVFP4 directory");
    const fs::path cache_dir = cache.empty() ? default_plan_cache() : cache;
    if (!verify_native_start(root, cache_dir, pin_official, err)) return false;
    const startup::Stage binding{"native_parse_bind"};
    if (!load_layout_mapping(root, cache_dir, ix.mapping, err)) return false;
    PlanDefaults defaults;
    if (!load_kplan_defaults(root, cache_dir, defaults, err)) return false;
    if (defaults.mapping != ix.mapping.name || defaults.rewrite != "none")
        return fail(err, "layout identity mismatch: kplan defaults do not match the recorded mapping");
    if (!select_kplan_kernel(defaults, ix.selected, err)) return false;
    if (ix.selected.family != "museglimmer")
        return fail(err, "unimplemented kernel default: " + ix.selected.kernel);
    if (ix.mapping.name != "official-muse-nvfp4-mixed")
        return fail(err, "layout identity mismatch: no native Muse mapping");
    ix.root = root.string();
    const bool plan_in_model = fs::is_regular_file(root / "model.lock") &&
                               fs::is_regular_file(root / "model.kir") &&
                               fs::is_regular_file(root / "execution.kplan");
    const bool plan_in_cache = !cache_dir.empty() && fs::is_regular_file(cache_dir / "model.lock") &&
                               fs::is_regular_file(cache_dir / "model.kir") &&
                               fs::is_regular_file(cache_dir / "execution.kplan");
    fs::path kir_path;
    if (plan_in_model) kir_path = root / "model.kir";
    else if (plan_in_cache) kir_path = cache_dir / "model.kir";
    else return fail(err, "missing model.lock, model.kir, or execution.kplan");
    std::ifstream kir_in(kir_path);
    if (!kir_in) return fail(err, "cannot read model.kir");
    std::string kir_raw((std::istreambuf_iterator<char>(kir_in)), std::istreambuf_iterator<char>());
    simdjson::dom::parser parser;
    simdjson::dom::element kir_json;
    if (parser.parse(kir_raw).get(kir_json) || !kir_json.is_object())
        return fail(err, "model.kir is not an object");
    auto content = kir_json["content_id"];
    if (content.error() || !content.value().is_string())
        return fail(err, "model.kir missing content_id");
    ix.content_id = std::string(content.value().get_string().value());
    if (ix.content_id.size() != 64) return fail(err, "model.kir content_id is not a SHA-256");
    if (!index_shards(root, ix.live, err)) return false;
    fs::path assistant_root;
    if (const char* assistant = std::getenv("KESTREL_ASSISTANT"); assistant && *assistant) {
        assistant_root = assistant;
    } else if (fs::is_directory(root / "assistant")) {
        assistant_root = root / "assistant";
    }
    if (!assistant_root.empty()) {
        if (!refuse_basalt(assistant_root, err)) return false;
        const fs::path weight_root = kestrel::is_converted_only_pack(root) ? root : assistant_root;
        if (!index_assistant_shard(weight_root, ix.live, err)) return false;
        ix.assistant_root = weight_root.string();
    }
    if (!load_kir_tensors(root, cache_dir, ix.kir, err)) return false;
    if (!match_kir(ix.live, ix.kir, err)) return false;
    if (kestrel::is_converted_only_pack(root)) {
        // Equal, ordered inventories. The KIR describes the original shards,
        // but realization must read the verified v2 images, including DFlash.
        auto live = ix.live.begin();
        for (auto& [_, rec] : ix.kir) {
            rec.shard = live->second.shard;
            rec.offset = live->second.offset;
            ++live;
        }
    }
    if (!follow_kir_load_order(root, ix.mapping, ix.kir, ix.load_order, err)) return false;
    if (!bind_text_recipes(ix, err)) return false;
    bool kir_has_assistant = false;
    for (const auto& [_, rec] : ix.kir) {
        if (rec.source == "assistant") {
            kir_has_assistant = true;
            break;
        }
    }
    if (kir_has_assistant && ix.assistant_root.empty())
        return fail(err, "plan records a drafter but the assistant directory is missing");
    if (!kir_has_assistant && !ix.assistant_root.empty())
        return fail(err, "target-only plan cannot silently upgrade to an assistant");
    if (kir_has_assistant && !ix.dflash)
        return fail(err, "assistant tensors did not bind to dflash recipes");
    binding.finish("muse");
    return true;
}

bool reuse_dense_index(std::istream& idx, const std::string& identity,
                       std::map<std::string, DenseSlot>& tensors, std::uint64_t expect,
                       std::string& err) {
    std::string tag, recorded;
    if (!(idx >> tag >> recorded) || tag != "identity" || recorded != identity)
        return fail(err, "native dense index identity mismatch");
    std::set<std::string> seen;
    std::string name;
    std::uint64_t off = 0, bytes = 0;
    while (idx >> name >> off >> bytes) {
        auto it = tensors.find(name);
        if (it == tensors.end() || it->second.bytes != bytes || off + bytes > expect)
            return fail(err, "native dense index does not match " + name);
        if (!seen.insert(name).second)
            return fail(err, "native dense index repeats " + name);
        it->second.offset = off;
    }
    if (seen.size() != tensors.size())
        return fail(err, "native dense index is short");
    std::uint64_t at = 0;
    for (const auto& [slot_name, slot] : tensors) {
        if (slot.offset != at)
            return fail(err, "native dense index layout mismatch: " + slot_name);
        at += slot.bytes;
    }
    if (at != expect) return fail(err, "native dense index does not cover the dense image");
    return true;
}

}  // namespace kestrel::muse
