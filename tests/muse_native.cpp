// CPU contract: official Muse NVFP4 native bind reads KIR records and realizes
// NVFP4_PLANES without a .basalt pack or load-time rewrite.
#include "muse_native.hpp"
#include "muse_tokenizer.hpp"
#include "plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "muse native contract: %s\n", what);
        std::exit(1);
    }
}

}  // namespace

int tokenizer_main(const fs::path& root) {
    std::map<std::string, std::vector<std::uint8_t>> tables;
    std::string err;
    if (!kestrel::muse::tokenizer_tables(root.string(), tables, err)) {
        std::fprintf(stderr, "muse tokenizer: %s\n", err.c_str());
        return 1;
    }
    const auto need = {"tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
                       "tokenizer/tokenizer.json"};
    for (const char* name : need) {
        if (!tables.count(name) || tables[name].empty()) {
            std::fprintf(stderr, "muse tokenizer: missing %s\n", name);
            return 1;
        }
    }
    const std::string cfg(tables["tokenizer/tokenizer.json"].begin(), tables["tokenizer/tokenizer.json"].end());
    if (cfg.find("\"pre\": \"museglimmer\"") == std::string::npos) {
        std::fprintf(stderr, "muse tokenizer: pack tokenizer.json does not name museglimmer\n");
        return 1;
    }
    // Pack / unmodified Basalt GENT tokenizes the given text as-is. BOS is a
    // control token when the prompt already contains it; the converter must not
    // ask the engine to prepend BOS.
    if (cfg.find("\"add_bos_token\": true") != std::string::npos ||
        cfg.find("\"add_bos_token\":true") != std::string::npos) {
        std::fprintf(stderr, "muse tokenizer: pack tokenizer.json must not prepend BOS\n");
        return 1;
    }
    const std::string vocab(tables["tokenizer/vocab.json"].begin(), tables["tokenizer/vocab.json"].end());
    const std::string types(tables["tokenizer/token_type.json"].begin(), tables["tokenizer/token_type.json"].end());
    const std::string bos_key = "\"<|begin_of_text|>\":";
    const auto bos_at = vocab.find(bos_key);
    if (bos_at == std::string::npos) {
        std::fprintf(stderr, "muse tokenizer: vocab is missing <|begin_of_text|>\n");
        return 1;
    }
    const int bos_id = std::atoi(vocab.c_str() + bos_at + bos_key.size());
    int index = 0;
    int kind = -1;
    for (size_t i = 0; i < types.size(); ++i) {
        if (types[i] < '0' || types[i] > '9') continue;
        int value = 0;
        while (i < types.size() && types[i] >= '0' && types[i] <= '9') {
            value = value * 10 + (types[i] - '0');
            ++i;
        }
        if (index == bos_id) {
            kind = value;
            break;
        }
        ++index;
        if (i < types.size() && types[i] != ',') --i;
    }
    if (kind != 3) {
        std::fprintf(stderr, "muse tokenizer: <|begin_of_text|> must be a control token\n");
        return 1;
    }
    std::printf("muse tokenizer tables vocab %zu merges %zu types %zu bos %d\n",
                tables["tokenizer/vocab.json"].size(), tables["tokenizer/merges.txt"].size(),
                tables["tokenizer/token_type.json"].size(), bos_id);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--tokenizer") return tokenizer_main(argv[2]);
    if (argc < 2) {
        std::fprintf(stderr, "usage: kestrel-muse-native-test MODEL_DIR [CACHE]\n"
                             "       kestrel-muse-native-test --tokenizer MODEL_DIR\n");
        return 2;
    }
    const fs::path root = argv[1];
    const fs::path cache = argc > 2 ? fs::path(argv[2]) : fs::path();
    std::string err;
    check(kestrel::muse::is_official_dir(root), "fixture is an official Muse directory");

    kestrel::muse::NativeIndex ix;
    if (!kestrel::muse::open_native_index(root, cache, ix, err, false)) {
        std::fprintf(stderr, "muse native contract: open failed: %s\n", err.c_str());
        return 1;
    }
    check(ix.mapping.name == "official-muse-nvfp4-mixed", "mapping comes from model.kir");
    check(ix.load_order == ix.mapping.load_order, "native bind follows KIR load_order");
    check(ix.selected.kernel == "kestrel-basalt/museglimmer/nvfp4-mixed",
          "kplan default selects the Muse NVFP4 kernel");
    check(ix.selected.kernels["mlp"] == "basalt.museglimmer.nvfp4",
          "kplan default selects the Muse MLP kernel");
    check(ix.recipes.count("token_embd.weight") == 1, "embed binds from KIR names");
    check(ix.recipes.count("blk.0.attn_qgkv.weight") == 1, "attention binds from KIR names");
    check(ix.recipes.count("blk.0.ffn_gate.weight") == 1, "MLP binds from KIR names");
    check(ix.kir.at("model.language_model.layers.0.mlp.gate_proj.weight").format == "NVFP4",
          "MLP format comes from KIR");
    check(ix.kir.at("model.language_model.layers.0.self_attn.q_proj.weight").format == "W4A16_NVFP4",
          "attention format comes from KIR");

    std::vector<std::uint8_t> planes;
    if (!kestrel::muse::realize(ix, "token_embd.weight", planes, err)) {
        std::fprintf(stderr, "muse native contract: realize failed: %s\n", err.c_str());
        return 1;
    }
    const auto& rec = ix.recipes.at("token_embd.weight");
    check(planes.size() == rec.bytes, "realized embed size matches the NVFP4_PLANES recipe");
    check(rec.bytes == kestrel::muse::planes_bytes(kestrel::muse::pad128(128), 256),
          "embed pads to 128-row NVFP4_PLANES tiles");
    if (ix.kir.count("model.vision_tower.patch_embedder.patch_embedding.weight")) {
        check(ix.recipes.count("v.patch_embd") == 1, "vision patch embedder binds from KIR names");
        check(ix.recipes.count("v.blk.0.attn_qkv.weight") == 1, "vision qkv binds as one MXFP8 matrix");
        check(ix.recipes.at("v.blk.0.attn_qkv.weight").type == kestrel::muse::kTypeMxfp8,
              "vision qkv stays MXFP8");
        std::vector<std::uint8_t> qkv;
        if (!kestrel::muse::realize(ix, "v.blk.0.attn_qkv.weight", qkv, err)) {
            std::fprintf(stderr, "muse native contract: vision realize failed: %s\n", err.c_str());
            return 1;
        }
        check(qkv.size() == kestrel::muse::mx8_bytes(384, 128),
              "stacked vision qkv uses type-46 MXFP8 blocks");
        check(ix.recipes.count("blk.0.attn_qgkv.weight") == 1, "text recipes stay bound beside vision");
    } else {
        check(ix.recipes.count("v.patch_embd") == 0, "partial vision tensors do not invent a tower");
    }
    if (const char* assistant = std::getenv("KESTREL_ASSISTANT"); assistant && *assistant) {
        check(ix.dflash, "verified assistant binds dflash recipes");
        check(ix.recipes.count("dflash.fc.0.weight") == 1, "fc splits into dflash.fc.0");
        check(ix.recipes.count("dflash.fc.4.weight") == 1, "official 5-tap fc splits into dflash.fc.4");
        check(ix.recipes.count("dflash.fc.5.weight") == 0, "5-tap fc does not invent dflash.fc.5");
        check(ix.recipes.count("dflash.blk.0.attn_q.weight") == 1, "assistant q_proj binds to dflash.blk.0.attn_q");
        check(ix.recipes.count("dflash.selector.pred") == 1, "selector codebook binds as BF16");
        check(ix.kir.at("fc.weight").source == "assistant", "KIR keeps official fc on the assistant source");
        std::vector<std::uint8_t> fc0, fc4, q, norm;
        if (!kestrel::muse::realize(ix, "dflash.fc.0.weight", fc0, err)) {
            std::fprintf(stderr, "muse native contract: dflash fc.0 realize failed: %s\n", err.c_str());
            return 1;
        }
        if (!kestrel::muse::realize(ix, "dflash.fc.4.weight", fc4, err)) {
            std::fprintf(stderr, "muse native contract: dflash fc.4 realize failed: %s\n", err.c_str());
            return 1;
        }
        for (int j = 1; j < 4; ++j) {
            std::vector<std::uint8_t> slice;
            const std::string name = "dflash.fc." + std::to_string(j) + ".weight";
            check(ix.recipes.count(name) == 1, "official 5-tap fc binds every dflash.fc slice");
            if (!kestrel::muse::realize(ix, name, slice, err)) {
                std::fprintf(stderr, "muse native contract: %s realize failed: %s\n", name.c_str(), err.c_str());
                return 1;
            }
            check(slice.size() == ix.recipes.at(name).bytes, "realized fc slice matches NVFP4_PLANES");
            check(!slice.empty() && slice[0] != 0, "fc slice realize copies official codes");
        }
        if (!kestrel::muse::realize(ix, "dflash.blk.0.attn_q.weight", q, err)) {
            std::fprintf(stderr, "muse native contract: dflash q realize failed: %s\n", err.c_str());
            return 1;
        }
        if (!kestrel::muse::realize(ix, "dflash.norm.weight", norm, err)) {
            std::fprintf(stderr, "muse native contract: dflash norm realize failed: %s\n", err.c_str());
            return 1;
        }
        check(fc0.size() == ix.recipes.at("dflash.fc.0.weight").bytes, "realized fc.0 slice matches NVFP4_PLANES");
        check(fc4.size() == ix.recipes.at("dflash.fc.4.weight").bytes, "realized fc.4 slice matches NVFP4_PLANES");
        check(q.size() == ix.recipes.at("dflash.blk.0.attn_q.weight").bytes, "realized assistant q matches NVFP4_PLANES");
        check(norm.size() == ix.kir.at("norm.weight").size, "selector/norm keep BF16 bytes");
        const auto& live_fc = ix.live.at("fc.weight");
        check(live_fc.source == "assistant", "live fc stays on the assistant shard");
        check(!fc0.empty() && fc0[0] == 1, "fc.0 realize copies official codes");
        check(fc4 != fc0, "fc.4 realize copies a later 64-value group slice");
        check(!q.empty() && q[0] == 1, "assistant projection realize copies official codes");
    } else {
        check(!ix.dflash, "target-only native load keeps DFlash unbound");
        check(ix.recipes.count("dflash.fc.0.weight") == 0, "target-only load does not invent dflash recipes");
        check(ix.recipes.count("dflash.fc.4.weight") == 0, "target-only load does not invent later fc slices");
    }
    check(!ix.content_id.empty(), "native index records model.kir content_id");
    const std::string content_id = ix.content_id;
    kestrel::muse::NativeIndex later;
    if (!kestrel::muse::open_native_index(root, cache, later, err, false)) {
        std::fprintf(stderr, "muse native contract: later open failed: %s\n", err.c_str());
        return 1;
    }
    check(later.content_id == content_id, "same process later open keeps the verified content_id");
    if (!cache.empty()) {
        std::ofstream(cache / "extra.basalt") << "pack";
        check(!kestrel::verify_startup_plan(root, cache, false, err),
              "later Muse verify must refuse a .basalt pack in the cache");
        check(err.find(".basalt") != std::string::npos, "cache .basalt refuse names .basalt");
        check(!kestrel::muse::open_native_index(root, cache, later, err, false),
              "later open must refuse a .basalt pack in the cache");
        check(err.find(".basalt") != std::string::npos, "later open refuse names .basalt");
        fs::remove(cache / "extra.basalt");
    }
    auto short_ix = ix;
    short_ix.kir["model.language_model.embed_tokens.weight"].size = 1;
    check(!kestrel::muse::realize(short_ix, "token_embd.weight", planes, err),
          "short NVFP4 tensor size fails realize");
    check(err.find("size does not match") != std::string::npos, "short tensor names the size mismatch");

    auto broken = ix.kir;
    broken["lm_head.weight"].size = 1;
    check(!kestrel::muse::match_kir(ix.live, broken, err), "KIR/shard size mismatch fails");
    check(err.find("KIR tensor mismatch") != std::string::npos, "mismatch names the KIR tensor");

    fs::path packed = root;
    packed += ".basalt-check";
    fs::create_directories(packed);
    std::ofstream(packed / "model.basalt") << "pack";
    check(!kestrel::muse::open_native_index(packed, cache, ix, err, false),
          "directory with .basalt fails before GPU");
    check(err.find(".basalt") != std::string::npos, "refuse message names .basalt");

    std::map<std::string, kestrel::muse::DenseSlot> slots{
        {"token_embd.weight", {16, 0}},
        {"output.weight", {16, 0}},
    };
    std::istringstream good("identity " + content_id + "\n"
                            "output.weight 0 16\n"
                            "token_embd.weight 16 16\n");
    check(kestrel::muse::reuse_dense_index(good, content_id, slots, 32, err),
          "complete unique dense index reuses");
    check(slots["token_embd.weight"].offset == 16, "dense index records the second tensor offset");

    std::istringstream dup("identity " + content_id + "\n"
                           "token_embd.weight 0 16\n"
                           "token_embd.weight 0 16\n");
    check(!kestrel::muse::reuse_dense_index(dup, content_id, slots, 32, err),
          "duplicate dense index names fail reuse");
    check(err.find("repeats") != std::string::npos, "duplicate dense index names the repeated tensor");

    slots["token_embd.weight"].offset = 0;
    slots["output.weight"].offset = 0;
    std::istringstream swapped("identity " + content_id + "\n"
                               "output.weight 16 16\n"
                               "token_embd.weight 0 16\n");
    check(!kestrel::muse::reuse_dense_index(swapped, content_id, slots, 32, err),
          "swapped equal-size dense offsets fail reuse");
    check(err.find("layout mismatch") != std::string::npos, "swapped offsets name the layout mismatch");

    std::printf("muse native cpu checks passed\n");
    return 0;
}
