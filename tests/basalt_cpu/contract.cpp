#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "models/mistral5/native_exl3.hpp"
#include "models/mistral5/native_pack.hpp"
#include "models/mistral5/places.hpp"
#include "models/museglimmer/native_pack.hpp"
#include "models/museglimmer/places.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nano = basalt::models::mistral5;
namespace muse = basalt::models::museglimmer;
namespace fs = std::filesystem;

static void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

static void projection(const fs::path& file) {
    // One invented row and one UE8M0-compatible scale. 1.0625 rounds to even (1.0).
    std::array<uint16_t, 32> row{};
    row[0] = 0x3f88;
    row[1] = 0xc000;
    auto write_row = [&](float scale) {
        std::ofstream out(file, std::ios::binary);
        out.write(reinterpret_cast<const char*>(row.data()), sizeof row);
        out.write(reinterpret_cast<const char*>(&scale), sizeof scale);
        require(bool(out), "writing synthetic row");
    };
    nano::Pack p;
    p.native_mode = true;
    auto& index = p.native;
    index.projections_kernel = index.gdp_kernel = index.output_kernel = "basalt.mistral5.bf16";
    index.experts_kernel = "basalt.mistral5.mxfp4";
    require(p.native_bf16_kernel(), "native Nano precision");
    index.output_kernel = "basalt.mistral5.mxfp8";
    require(!p.native_bf16_kernel(), "reject rewritten output");
    index.output_kernel = index.gdp_kernel;
    index.src["q.weight"] = {file.string(), "BF16", {1, 32}, 0, sizeof row, {}, {}};
    index.src["q.qscale_weight"] = {file.string(), "F32", {1, 1}, sizeof row, sizeof(float), {}, {}};
    index.recipes["q"] = {nano::NativeRecipe::Kind::Restore, {"q.weight"}, {1}, 32, 0, nano::kTypeBF16};
    std::string err;
    std::vector<uint8_t> bytes;
    write_row(2.f);
    require(nano::native_realize(p, "q", bytes, err), "restore BF16");
    row[0] = 0x3f80;
    require(bytes.size() == sizeof row && std::memcmp(bytes.data(), row.data(), sizeof row) == 0, "BF16 row bits");
    write_row(3.f);
    require(!nano::native_realize(p, "q", bytes, err), "reject non-power-of-two scale");
    index.src.erase("q.qscale_weight");
    require(!nano::native_realize(p, "q", bytes, err), "reject missing scale");
}

static void tokenizer() {
    basalt::core::ModelFile file;
    const std::string name = "tokenizer/vocab.json";
    std::string err;
    require(!file.hold(name, {}), "reject empty tokenizer");
    require(file.hold(name, {1, 2, 3}), "hold Muse tokenizer");
    const auto first = file.range(name);
    require(!first.file && first.held && !first.empty(), "native range without a pack descriptor");
    require(file.hold(name, {4, 5}), "replace table");
    std::vector<uint8_t> bytes;
    require(file.read(name, bytes, err) && bytes == std::vector<uint8_t>({4, 5}), "read current table");
    require(basalt::core::read_range(first, bytes, err) && bytes == std::vector<uint8_t>({1, 2, 3}),
            "existing ranges retain their table");
    require(!file.open("", err) && file.range(name).empty(), "reopen clears held sections");
}

static void adapters() {
    std::vector<basalt::adapter::Named> entries;
    std::string err;
    require(basalt::adapter::parse("fixture,scale=0.5,name=one", entries, err), "adapter options");
    require(basalt::adapter::parse("second,name=one", entries, err), "repeat adapter");
    require(entries.size() == 1 && entries.front().files.size() == 2 && entries.front().files[0].scale == 0.5f,
            "grouping and scaling");
    require(!basalt::adapter::parse("bad,scale=nan", entries, err), "invalid scale");
    require(!basalt::adapter::parse("bad,name=one,decode-only=1", entries, err), "mixed cache policy");
    nano::Geometry g;
    g.n_embd = 3072;
    g.n_head = 16;
    g.head_dim = 256;
    int moe = 0;
    require(nano::parse_pattern("ME*-", g.blocks, moe, err) && moe == 1 && g.blocks.size() == 3,
            "native pattern");
    require(g.blocks[1].layer == 2 && g.blocks[1].mixer == 1 && g.blocks[2].mixer == 1, "mixer numbering");
    const auto places = nano::adapter_places(g);
    require(places.list.at(nano::place_of(1, nano::At::Out)).in == 4096, "Nano output width");
    muse::Pack p;
    p.geo.n_layers = 1;
    p.geo.n_embd = 128;
    p.geo.n_head = 2;
    p.geo.hd = 128;
    const auto muse_places = muse::adapter_places(p.geo);
    require(muse_places.list.at(muse::place_of(0, muse::At::Q)).out == 256, "Muse Q width");
    static_assert(muse::kTypeNvfp4Planes == kestrel::muse::kTypeNvfp4Planes);
    static_assert(muse::kTypeBF16 == kestrel::muse::kTypeBF16);
    static_assert(muse::kTaps == 5 && muse::kTapLayers[0] == 1 && muse::kTapLayers[4] == 49);
    p.native_mode = true;
    const std::string meta = R"({"gguf_kv":{"vision":1}})";
    require(basalt::core::parse_json(meta.data(), meta.size(), p.native_kv, err) &&
            p.gguf_kv() && p.gguf_kv()->get("vision"), "native vision metadata");
    p.native_mode = false;
    require(!p.gguf_kv(), "no fallback to native metadata");
}

static void require_uniform_exl3_prompt_path(const nano::Pack& pack) {
    require(!pack.experts.empty(), "EXL3 pack has expert layers");
    require(pack.experts.front().has_per_expert(), "native EXL3 records per-expert blob sizes");
    require(!pack.geo.exl3_v8, "uniform 3.12 bpw EXL3 is not mixed-rate v8");
    require(!nano::prompt_exl3_v8(pack), "uniform EXL3 prompt must not take the v8 path");
    // Simulate a fully resident VRAM expert tier: every expert has a device blob.
    // begin() fills staged_blobs_ only for mixed-rate v8. A prompt longer than a
    // decode window (kRows=16) must read the VRAM-tier table, not an empty v8 table.
    const int layers = (int) pack.experts.size();
    const int experts = pack.geo.n_expert;
    std::vector<const void*> up((size_t) layers * (size_t) experts, reinterpret_cast<const void*>(0x1000));
    std::vector<const void*> staged;
    if (pack.geo.exl3_v8) staged = up;
    require(up.size() == (size_t) layers * (size_t) experts && up.front() != nullptr,
            "VRAM-tier expert table is populated");
    if (nano::prompt_exl3_v8(pack)) {
        require(staged.size() == up.size() && staged.front() != nullptr, "v8 prompt blob table");
    } else {
        require(staged.empty(), "uniform EXL3 prompt does not use the v8 blob table");
    }
    constexpr int kPrefillRows = 64;
    require(kPrefillRows > 16, "prefill regression uses a prompt longer than a decode window");
    require(nano::prompt_exl3_short_chunk(115), "a 115-token prompt stays on the fused EXL3 kernel");
    require(nano::prompt_exl3_short_chunk(256), "a 256-row chunk stays on the fused EXL3 kernel");
    require(!nano::prompt_exl3_short_chunk(257), "a 257-row chunk leaves the fused EXL3 kernel");
    require(!nano::prompt_exl3_short_chunk(258), "a 258-row chunk leaves the fused EXL3 kernel");
    require(!nano::prompt_exl3_short_chunk(32768), "a 32K prompt leaves the fused EXL3 kernel");
    require(!nano::prompt_exl3_expert_gemm(nano::kExl3PromptFusedRows), "24-row experts stay fused");
    require(nano::prompt_exl3_expert_gemm(nano::kExl3PromptFusedRows + 1), "25-row experts use the FP16 GEMM");
    // Prefill holds the last prompt token, so a 257-token request still runs 256
    // rows on the fused kernel. 258 tokens is the first 257-row long chunk.
    require(nano::prompt_exl3_short_chunk(257 - 1), "a 257-token request still prefills a short chunk");
    require(!nano::prompt_exl3_short_chunk(258 - 1), "a 258-token request prefills the long uniform path");
    const char* prefill_env = std::getenv("KESTREL_EXL3_PREFILL");
    require(!prefill_env || std::strcmp(prefill_env, "fused") != 0,
            "this contract run expects the default GEMM dispatch");
    require(!nano::prompt_exl3_use_fused_prefill(), "long uniform EXL3 chunks default to reconstruct-then-GEMM");
    // 32K tokens, top-10 of 512: about 640 rows per expert, well above the fused cutoff.
    std::vector<int32_t> bounds((size_t) pack.geo.n_expert + 1, 0);
    const int pairs = 32768 * pack.geo.n_used;
    for (int e = 0; e < pack.geo.n_expert; ++e)
        bounds[(size_t) e + 1] = (int32_t) ((int64_t) (e + 1) * pairs / pack.geo.n_expert);
    std::vector<int> fused, gemm;
    nano::prompt_exl3_split(bounds.data(), pack.geo.n_expert, fused, gemm);
    require(fused.empty(), "uniform 32K EXL3 GEMM A/B path still sends every expert through the FP16 GEMM");
    require((int) gemm.size() == pack.geo.n_expert, "every used expert is a GEMM expert at 32K on the A/B path");
    require(nano::prompt_exl3_long_chunk(32768), "a 32K prompt takes the long uniform prefill path");
    std::vector<nano::Exl3PrefillTileHost> tiles((size_t) nano::prompt_exl3_prefill_max_tiles(32768, pack.geo.n_used, pack.geo.n_expert));
    const int nt = nano::prompt_exl3_prefill_plan(bounds.data(), pack.geo.n_expert, tiles.data(), (int) tiles.size());
    require(nt > 0, "the fused prefill plan covers the 32K expert-major pairs");
    int covered = 0;
    for (int i = 0; i < nt; ++i) {
        require(tiles[(size_t) i].count > 0 && tiles[(size_t) i].count <= nano::kExl3PrefillTileRows,
                "prefill tiles stay within 64 rows");
        covered += tiles[(size_t) i].count;
    }
    require(covered == pairs, "the fused prefill plan covers every 32K pair");
    const size_t up_bytes =
        basalt::kernels::cpu::exl3_matrix_bytes(pack.geo.ex_gu_type, pack.geo.n_latent, pack.geo.n_ff_exp);
    const size_t vec = basalt::kernels::cpu::exl3_gateless_vec_bytes(pack.geo.n_latent, pack.geo.n_ff_exp);
    require(up_bytes > 0 && vec == (size_t) 4 * (size_t) (pack.geo.n_latent + pack.geo.n_ff_exp),
            "gateless EXL3 blob ends with four FP16 scale vectors");
    // The down GEMM writes n_latent floats per row into the same FP32 tile as the up GEMM.
    // The tile must be wide enough when the latent width exceeds the expert hidden width.
    const int wide = std::max(pack.geo.n_latent, pack.geo.n_ff_exp);
    const int tile = nano::kExl3PromptGemmTile;
    require(wide >= pack.geo.n_latent && wide >= pack.geo.n_ff_exp, "EXL3 prompt GEMM tile covers up and down widths");
    require((int64_t) tile * wide >= (int64_t) tile * pack.geo.n_latent, "down GEMM tile holds every latent row");
    nano::Geometry swapped = pack.geo;
    swapped.n_latent = pack.geo.n_ff_exp + 256;
    swapped.n_ff_exp = pack.geo.n_latent;
    require(std::max(swapped.n_latent, swapped.n_ff_exp) == swapped.n_latent,
            "a latent wider than the expert hidden still sizes the FP32 product tile");

    std::vector<const void*> host((size_t) layers * (size_t) experts, reinterpret_cast<const void*>(0x2000));
    require(nano::prompt_exl3_host_blob(host, 0, 0, experts) == reinterpret_cast<const void*>(0x2000),
            "long uniform prompt reads the host expert table");
    require(nano::prompt_exl3_host_blob(up, 0, 0, experts) != nano::prompt_exl3_host_blob(host, 0, 0, experts),
            "the device table and the host table are distinct copies");
    require(nano::prompt_exl3_host_blob(host, 0, experts, experts) == nullptr, "host blob lookup stays in range");

    auto even_bounds = [&](int rows) {
        std::vector<int32_t> plan((size_t) pack.geo.n_expert + 1, 0);
        const int chunk_pairs = rows * pack.geo.n_used;
        for (int e = 0; e < pack.geo.n_expert; ++e)
            plan[(size_t) e + 1] = (int32_t) ((int64_t) (e + 1) * chunk_pairs / pack.geo.n_expert);
        return plan;
    };
    auto concentrated_bounds = [&](int rows, int hot_rows) {
        std::vector<int32_t> plan((size_t) pack.geo.n_expert + 1, 0);
        const int chunk_pairs = rows * pack.geo.n_used;
        plan[1] = std::min(hot_rows, chunk_pairs);
        for (int e = 1; e < pack.geo.n_expert; ++e) {
            const int left = chunk_pairs - plan[(size_t) e];
            const int slots = pack.geo.n_expert - e;
            plan[(size_t) e + 1] = plan[(size_t) e] + (slots ? left / slots : 0);
        }
        plan[(size_t) pack.geo.n_expert] = chunk_pairs;
        return plan;
    };

    for (const int rows : {115, 256, 257, 258, 512, 4096, 16384}) {
        const char* why = nullptr;
        auto plan = even_bounds(rows);
        require(nano::prompt_exl3_uniform_fits(pack.geo, rows, plan.data(), why),
                why ? why : "uniform EXL3 prompt plan fits its buffers");
        const nano::PromptExl3UniformBufs bufs = nano::prompt_exl3_uniform_bufs(pack.geo, rows);
        require(bufs.buf_rows >= rows, "prompt buffers cover the chunk");
        require(bufs.host_pairs >= (int64_t) rows * pack.geo.n_used, "host tok/dst buffers cover every pair");
        require(bufs.scratch_entries >= nano::prompt_exl3_scratch_entries(bufs.buf_rows, pack.geo.n_used, pack.geo.n_expert),
                "scratch covers the fused remainder");
        require(bufs.gemm_tile == nano::kExl3PromptGemmTile, "GEMM tile matches the long-chunk tile");
        require(bufs.gemm_batch == nano::kExl3PromptDq, "long-chunk GEMM batches eight experts");
        require(nano::prompt_exl3_wave_rows(bufs.gemm_batch, bufs.gemm_tile) == bufs.gemm_batch * bufs.gemm_tile,
                "a grouped-GEMM wave holds one tile per batched expert");
        require(bufs.gemm_wide >= pack.geo.n_latent && bufs.gemm_wide >= pack.geo.n_ff_exp,
                "GEMM tile covers up and down widths");
        if (rows > nano::kExl3PromptShortRows) {
            std::vector<int> fused, gemm;
            nano::prompt_exl3_split(plan.data(), pack.geo.n_expert, fused, gemm);
            require(!fused.empty() || !gemm.empty(), "a long chunk routes at least one expert");
        }
    }
    {
        const char* why = nullptr;
        auto mixed = concentrated_bounds(258, nano::kExl3PromptFusedRows);
        require(nano::prompt_exl3_uniform_fits(pack.geo, 258, mixed.data(), why),
                why ? why : "258-row mixed fused/GEMM plan fits");
        std::vector<int> fused, gemm;
        nano::prompt_exl3_split(mixed.data(), pack.geo.n_expert, fused, gemm);
        require(!fused.empty(), "24-row experts stay on the fused remainder");
        auto hot = concentrated_bounds(4096, nano::kExl3PromptFusedRows + 1);
        require(nano::prompt_exl3_uniform_fits(pack.geo, 4096, hot.data(), why),
                why ? why : "4096-row plan with a GEMM expert fits");
        nano::prompt_exl3_split(hot.data(), pack.geo.n_expert, fused, gemm);
        require(!gemm.empty(), "25-row experts take the FP16 GEMM");
        require(nano::kExl3PromptDq == 8, "uniform prefill dequantizes eight experts per wave");
        require(nano::prompt_exl3_wave_rows(nano::kExl3PromptDq, nano::kExl3PromptGemmTile) >= 258,
                "a 258-row chunk fits in one grouped-GEMM wave");
        auto too_wide = even_bounds(257);
        too_wide.back() -= 1;
        require(!nano::prompt_exl3_uniform_fits(pack.geo, 257, too_wide.data(), why),
                "a truncated expert plan is rejected");
    }
}

static void bind_exl3_fixture(const fs::path& root) {
    nano::Pack pack;
    std::string err;
    require(nano::open_native(root.string(), pack, err), err.empty() ? "open synthetic EXL3" : err.c_str());
    auto recipe_src = [&](const std::string& dest) -> std::string {
        auto it = pack.native.recipes.find(dest);
        require(it != pack.native.recipes.end() && !it->second.srcs.empty(), dest.c_str());
        return it->second.srcs.front();
    };
    require(recipe_src("blk.1.ffn_up") == "model.language_model.layers.0.ffn.w1.trellis",
            "dense MLP sublayer 1 binds HF layer 0");
    require(recipe_src("blk.3.ffn_up") == "model.language_model.layers.1.ffn.w1.trellis",
            "dense MLP sublayer 3 binds HF layer 1");
    require(recipe_src("blk.4.moe_router") == "model.language_model.layers.2.ffn.gate.weight",
            "MoE router binds the HF mixer layer");
    require(recipe_src("blk.0.gdp_in.0") == "model.language_model.layers.0.mixer.q_proj.trellis",
            "GDP mixer binds the HF mixer layer");
    require(pack.native.recipes.at("blk.0.gdp_in.1").rows[0] == 3072, "GDP k_proj uses heads*n*128 rows");
    require(pack.native.recipes.at("blk.0.gdp_in.2").rows[0] == 1536, "GDP v_proj uses heads*n*64 rows");
    require(pack.native.recipes.at("blk.0.gdp_out").cols == 512, "GDP o_proj uses heads*64 cols");
    require(recipe_src("mtp.moe_router") == "mtp.layers.0.ffn.gate.weight", "MTP router binds the MTP block");
    const nano::NativeTensor* gate = nullptr;
    auto git = pack.native.src.find("model.language_model.layers.2.ffn.gate.weight");
    require(git != pack.native.src.end(), "synthetic F16 gate");
    gate = &git->second;
    require(gate->dtype == "F16", "gate stays F16 in the checkpoint");
    require(pack.native.recipes.at("blk.4.moe_router").type == nano::kTypeBF16, "router dest is BF16");
    std::vector<uint8_t> realized;
    require(nano::native_exl3_realize(pack, "blk.4.moe_router", realized, err),
            err.empty() ? "realize F16 gate" : err.c_str());
    require(realized.size() == 2 * 3072 * 2, "realized gate bytes");
    uint16_t bf = 0;
    std::memcpy(&bf, realized.data(), 2);
    require(bf == 0x3f80, "F16 1.0 converts to BF16 1.0");
    std::memcpy(&bf, realized.data() + 2, 2);
    require(bf == 0x3380, "F16 subnormal 2^-24 converts to BF16 2^-24");
    for (const auto& [name, rec] : pack.native.recipes) {
        if (rec.kind == nano::NativeRecipe::Kind::Copy || rec.kind == nano::NativeRecipe::Kind::PadCat) {
            for (const std::string& src : rec.srcs)
                require(pack.native.src.count(src) != 0, name.c_str());
        } else if (rec.kind == nano::NativeRecipe::Kind::Exl3Bf16 || rec.srcs.size() == 3) {
            for (const std::string& src : rec.srcs)
                require(pack.native.src.count(src) != 0, name.c_str());
        }
    }
    require(pack.experts.size() == 2, "one MoE layer plus MTP");
    require_uniform_exl3_prompt_path(pack);
}

static uint64_t shape_elems(const std::vector<uint64_t>& shape) {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    return n;
}

static void note(std::vector<std::string>& bad, const std::string& msg) { bad.push_back(msg); }

static void audit_exl3_shapes(const fs::path& root) {
    nano::Pack pack;
    std::string err;
    require(nano::open_native(root.string(), pack, err), err.empty() ? "open official EXL3 shapes" : err.c_str());
    std::vector<std::string> bad;
    auto src = [&](const std::string& name) -> const nano::NativeTensor* {
        auto it = pack.native.src.find(name);
        return it == pack.native.src.end() ? nullptr : &it->second;
    };
    auto check_matrix = [&](const std::string& dest, const std::string& prefix, int64_t rows, int64_t K, bool packed,
                            bool need_dest) {
        const nano::NativeTensor* tr = src(prefix + ".trellis");
        const nano::NativeTensor* suh = src(prefix + ".suh");
        const nano::NativeTensor* svh = src(prefix + ".svh");
        const nano::NativeTensor* mul1 = src(prefix + ".mul1");
        if (!tr || !suh || !svh || !mul1) {
            note(bad, dest + " missing trellis/suh/svh/mul1 for " + prefix);
            return;
        }
        if (tr->dtype != "I16" || tr->shape.size() != 3)
            note(bad, prefix + ".trellis dtype/rank");
        else {
            if ((int64_t) tr->shape[0] * 16 != K)
                note(bad, dest + " K " + std::to_string(K) + " != trellis " + prefix + " " +
                              std::to_string(tr->shape[0] * 16));
            if ((int64_t) tr->shape[1] * 16 != rows)
                note(bad, dest + " rows " + std::to_string(rows) + " != trellis " + prefix + " " +
                              std::to_string(tr->shape[1] * 16));
        }
        if (suh->dtype != "F16" || suh->shape.size() != 1 || (int64_t) suh->shape[0] != K)
            note(bad, dest + " suh length/dtype != K " + std::to_string(K) + " for " + prefix);
        if (svh->dtype != "F16" || svh->shape.size() != 1 || (int64_t) svh->shape[0] != rows)
            note(bad, dest + " svh length/dtype != rows " + std::to_string(rows) + " for " + prefix);
        if (mul1->dtype != "I32")
            note(bad, prefix + ".mul1 is not I32");
        if (!need_dest) return;
        auto dit = pack.tensors.find(dest);
        auto rit = pack.native.recipes.find(dest);
        if (dit == pack.tensors.end() || rit == pack.native.recipes.end()) {
            note(bad, dest + " dest missing");
            return;
        }
        if (rit->second.rows.empty() || rit->second.rows[0] != rows || rit->second.cols != K)
            note(bad, dest + " recipe rows/cols " +
                          std::to_string(rit->second.rows.empty() ? -1 : rit->second.rows[0]) + "x" +
                          std::to_string(rit->second.cols) + " != " + std::to_string(rows) + "x" + std::to_string(K));
        const uint64_t want = packed ? (tr->bytes + suh->bytes + svh->bytes) : (uint64_t) rows * (uint64_t) K * 2;
        if (dit->second.bytes != want)
            note(bad, dest + " bytes " + std::to_string(dit->second.bytes) + " != checkpoint " + std::to_string(want));
        if (dit->second.shape.size() != 2 || dit->second.shape[0] != (uint64_t) K || dit->second.shape[1] != (uint64_t) rows)
            note(bad, dest + " dest shape is not [" + std::to_string(K) + "," + std::to_string(rows) + "]");
    };

    const nano::Geometry& g = pack.geo;
    const int64_t E = g.n_embd;
    check_matrix("output", "lm_head", g.n_vocab, E, true, true);
    check_matrix("mtp.eh_proj", "mtp.fc", E, 2 * E, true, true);

    for (const auto& blk : g.blocks) {
        const std::string pref = "model.language_model.layers." + std::to_string(blk.mixer) + ".";
        const std::string b = "blk." + std::to_string(blk.layer) + ".";
        if (blk.kind == nano::Kind::Mlp) {
            check_matrix(b + "ffn_up", pref + "ffn.w1", g.n_ff, E, true, true);
            check_matrix(b + "ffn_down", pref + "ffn.w2", E, g.n_ff, true, true);
        } else if (blk.kind == nano::Kind::Gdp) {
            check_matrix(b + "gdp_in.0", pref + "mixer.q_proj", g.gdp.q_cols(), E, true, true);
            check_matrix(b + "gdp_in.1", pref + "mixer.k_proj", g.gdp.k_cols(), E, true, true);
            check_matrix(b + "gdp_in.2", pref + "mixer.v_proj", g.gdp.v_cols(), E, true, true);
            check_matrix(b + "gdp_in.3", pref + "mixer.o_gate_proj", g.gdp.out_cols(), E, true, true);
            check_matrix(b + "gdp_out", pref + "mixer.o_proj", E, g.gdp.out_cols(), true, true);
        } else {
            const int64_t q_rows = (int64_t) g.n_head * g.head_dim;
            check_matrix(b + "attn_qkv.0", pref + "mixer.q_proj", q_rows, E, true, true);
            check_matrix(b + "attn_qkv.1", pref + "mixer.k_proj", g.head_dim, E, true, true);
            check_matrix(b + "attn_qkv.2", pref + "mixer.v_proj", g.head_dim, E, true, true);
            check_matrix(b + "attn_out", pref + "mixer.o_proj", E, q_rows, true, true);
            if (src(pref + "mixer.indexer_wq_b.trellis"))
                check_matrix(b + "idx_q", pref + "mixer.indexer_wq_b", (int64_t) g.idx_heads * g.idx_dim, E, true, true);
            else if (src(pref + "mixer.indexer_wq_b.weight")) {
                const nano::NativeTensor* w = src(pref + "mixer.indexer_wq_b.weight");
                if (w->shape.size() != 2 || w->shape[0] != (uint64_t) g.idx_heads * (uint64_t) g.idx_dim ||
                    w->shape[1] != (uint64_t) E)
                    note(bad, b + "idx_q weight shape");
            }
        }
        if (blk.moe >= 0) {
            check_matrix(b + "moe_lat_down", pref + "ffn.routed_expert_down_proj", g.n_latent, E, false, true);
            check_matrix(b + "moe_lat_up", pref + "ffn.routed_expert_up_proj", E, g.n_latent, false, true);
            check_matrix(b + "shexp_up", pref + "ffn.shared_w1", g.n_ff_exp, E, true, true);
            check_matrix(b + "shexp_down", pref + "ffn.shared_w2", E, g.n_ff_exp, true, true);
            const nano::NativeTensor* gate = src(pref + "ffn.gate.weight");
            if (!gate || gate->dtype != "F16" || gate->shape.size() != 2 ||
                gate->shape[0] != (uint64_t) g.n_expert || gate->shape[1] != (uint64_t) E)
                note(bad, b + "moe_router gate is not F16 [" + std::to_string(g.n_expert) + "," + std::to_string(E) + "]");
            auto rit = pack.tensors.find(b + "moe_router");
            if (rit == pack.tensors.end() || rit->second.bytes != (uint64_t) g.n_expert * (uint64_t) E * 2)
                note(bad, b + "moe_router dest bytes");
            for (int e = 0; e < g.n_expert; ++e) {
                const std::string base = pref + "ffn.experts." + std::to_string(e) + ".";
                check_matrix(b + "expert." + std::to_string(e) + ".w1", base + "w1", g.n_ff_exp, g.n_latent, true, false);
                check_matrix(b + "expert." + std::to_string(e) + ".w2", base + "w2", g.n_latent, g.n_ff_exp, true, false);
            }
        }
    }
    if (g.mtp_layers > 0) {
        const int64_t q_rows = (int64_t) g.n_head * g.head_dim;
        check_matrix("mtp.attn_qkv.0", "mtp.layers.0.mixer.q_proj", q_rows, E, true, true);
        check_matrix("mtp.attn_qkv.1", "mtp.layers.0.mixer.k_proj", g.head_dim, E, true, true);
        check_matrix("mtp.attn_qkv.2", "mtp.layers.0.mixer.v_proj", g.head_dim, E, true, true);
        check_matrix("mtp.attn_out", "mtp.layers.0.mixer.o_proj", E, q_rows, true, true);
        check_matrix("mtp.moe_lat_down", "mtp.layers.0.ffn.routed_expert_down_proj", g.n_latent, E, false, true);
        check_matrix("mtp.moe_lat_up", "mtp.layers.0.ffn.routed_expert_up_proj", E, g.n_latent, false, true);
        check_matrix("mtp.shexp_up", "mtp.layers.0.ffn.shared_w1", g.n_ff_exp, E, true, true);
        check_matrix("mtp.shexp_down", "mtp.layers.0.ffn.shared_w2", E, g.n_ff_exp, true, true);
        for (int e = 0; e < g.n_expert; ++e) {
            const std::string base = "mtp.layers.0.ffn.experts." + std::to_string(e) + ".";
            check_matrix("mtp.expert." + std::to_string(e) + ".w1", base + "w1", g.n_ff_exp, g.n_latent, true, false);
            check_matrix("mtp.expert." + std::to_string(e) + ".w2", base + "w2", g.n_latent, g.n_ff_exp, true, false);
        }
    }
    if (g.vision) {
        const int64_t W = g.v_width, F = g.v_ff;
        check_matrix("v.adapter_in", "model.multi_modal_projector.w_in", E, W, false, true);
        check_matrix("v.adapter_out", "model.multi_modal_projector.w_out", E, E, false, true);
        for (int l = 0; l < g.v_layers; ++l) {
            const std::string pref = "model.vision_tower.layers." + std::to_string(l) + ".";
            const std::string b = "v.blk." + std::to_string(l) + ".";
            check_matrix(b + "attn_q", pref + "attention.q_proj", W, W, false, false);
            check_matrix(b + "attn_k", pref + "attention.k_proj", W, W, false, false);
            check_matrix(b + "attn_v", pref + "attention.v_proj", W, W, false, false);
            check_matrix(b + "attn_out", pref + "attention.o_proj", W, W, false, true);
            check_matrix(b + "ffn_gate", pref + "feed_forward.w1", F, W, false, false);
            check_matrix(b + "ffn_up", pref + "feed_forward.w3", F, W, false, false);
            check_matrix(b + "ffn_down", pref + "feed_forward.w2", W, F, false, true);
        }
        const nano::NativeTensor* patch = src("model.vision_tower.patch_conv.weight");
        if (!patch || (patch->dtype != "BF16" && patch->dtype != "F16") || patch->shape.size() != 4)
            note(bad, "v.patch_embd source dtype/shape");
        const nano::NativeTensor* merger = src("model.multi_modal_projector.patch_merger.weight");
        if (!merger || (merger->dtype != "BF16" && merger->dtype != "F16") || merger->shape.size() != 2 ||
            merger->shape[0] != (uint64_t) W || merger->shape[1] != (uint64_t) (W * g.v_merge * g.v_merge))
            note(bad, "v.merger source dtype/shape");
    }

    for (const auto& [name, rec] : pack.native.recipes) {
        auto dit = pack.tensors.find(name);
        if (dit == pack.tensors.end()) {
            note(bad, name + " recipe has no dest tensor");
            continue;
        }
        if (rec.kind == nano::NativeRecipe::Kind::Copy && rec.srcs.size() == 1) {
            const nano::NativeTensor* t = src(rec.srcs[0]);
            if (!t) {
                note(bad, name + " copy source missing");
                continue;
            }
            uint64_t want = t->bytes;
            if (rec.type == nano::kTypeF32 && t->dtype != "F32") want *= 2;
            if (dit->second.bytes != want)
                note(bad, name + " copy bytes " + std::to_string(dit->second.bytes) + " != " + std::to_string(want) +
                              " from " + rec.srcs[0] + " " + t->dtype);
            if (rec.type == nano::kTypeF32 && t->dtype != "F32" && t->dtype != "BF16" && t->dtype != "F16")
                note(bad, rec.srcs[0] + " cannot convert to F32");
            if (rec.type == nano::kTypeBF16 && t->dtype != "BF16" && t->dtype != "F16")
                note(bad, rec.srcs[0] + " cannot convert to BF16");
        } else if (rec.kind == nano::NativeRecipe::Kind::PadCat) {
            int64_t rows = 0;
            for (size_t i = 0; i < rec.srcs.size(); ++i) {
                const nano::NativeTensor* t = src(rec.srcs[i]);
                if (!t || t->shape.size() < 2) {
                    note(bad, name + " pad-cat source " + rec.srcs[i]);
                    continue;
                }
                if ((int64_t) t->shape[0] != rec.rows[i] || (int64_t) t->shape[1] != rec.cols)
                    note(bad, name + " pad-cat " + rec.srcs[i] + " shape [" + std::to_string(t->shape[0]) + "," +
                                  std::to_string(t->shape[1]) + "] != [" + std::to_string(rec.rows[i]) + "," +
                                  std::to_string(rec.cols) + "]");
                if (t->dtype != "BF16" && t->dtype != "F16")
                    note(bad, rec.srcs[i] + " pad-cat dtype " + t->dtype);
                rows += rec.rows[i];
            }
            if (rec.pad_to) rows = (rows + rec.pad_to - 1) / rec.pad_to * rec.pad_to;
            const uint64_t want = (uint64_t) rows * (uint64_t) rec.cols * 2;
            if (dit->second.bytes != want)
                note(bad, name + " pad-cat bytes " + std::to_string(dit->second.bytes) + " != " + std::to_string(want));
        } else if (rec.kind == nano::NativeRecipe::Kind::Cat) {
            uint64_t want = 0;
            for (const std::string& prefix : rec.srcs) {
                const nano::NativeTensor* tr = src(prefix + ".trellis");
                const nano::NativeTensor* suh = src(prefix + ".suh");
                const nano::NativeTensor* svh = src(prefix + ".svh");
                if (!tr || !suh || !svh || tr->shape.size() != 3) {
                    note(bad, name + " cat missing " + prefix);
                    continue;
                }
                const int64_t rows = (int64_t) tr->shape[1] * 16;
                const int64_t K = (int64_t) tr->shape[0] * 16;
                check_matrix(name + ":" + prefix, prefix, rows, K, false, false);
                want += (uint64_t) rows * (uint64_t) K * 2;
            }
            if (dit->second.bytes != want)
                note(bad, name + " cat bytes " + std::to_string(dit->second.bytes) + " != " + std::to_string(want));
        }
        (void) shape_elems;
    }

    const nano::NativeTensor* emb = src("model.language_model.embed_tokens.trellis");
    const nano::NativeTensor* signs = src("model.language_model.embed_tokens.signs");
    if (!emb || !signs || emb->dtype != "I16" || signs->dtype != "F16")
        note(bad, "token embedding trellis/signs dtype");
    auto eit = pack.tensors.find("token_embd");
    if (eit == pack.tensors.end() || eit->second.bytes != (uint64_t) E * (uint64_t) g.n_vocab * 2)
        note(bad, "token_embd dest bytes");

    auto need_dest = [&](const std::string& name) {
        if (pack.tensors.find(name) == pack.tensors.end() || pack.native.recipes.find(name) == pack.native.recipes.end())
            note(bad, name + " required dest missing");
    };
    auto need_mx8 = [&](const std::string& name) {
        if (pack.tensors.find(name) != pack.tensors.end() && pack.native.recipes.find(name) != pack.native.recipes.end())
            return;
        if (pack.tensors.find(name + ".0") != pack.tensors.end() && pack.native.recipes.find(name + ".0") != pack.native.recipes.end())
            return;
        note(bad, name + " required dest missing");
    };
    auto need_sdsa = [&](const std::string& dest) {
        need_dest(dest + "attn_norm");
        need_mx8(dest + "attn_qkv");
        need_dest(dest + "attn_out");
        need_dest(dest + "idx_q");
        need_dest(dest + "idx_kw");
        need_dest(dest + "idx_q_norm");
        need_dest(dest + "idx_q_norm_b");
        need_dest(dest + "idx_k_norm");
        need_dest(dest + "idx_k_norm_b");
    };
    auto need_moe = [&](const std::string& dest, bool wide) {
        need_dest(dest + "ffn_norm");
        if (wide) {
            need_dest(dest + "ffn_read");
            need_dest(dest + "ffn_write");
            need_dest(dest + "ffn_retain");
            need_dest(dest + "moe_read");
        }
        need_dest(dest + "moe_norm");
        need_dest(dest + "moe_router");
        need_dest(dest + "moe_router_bias");
        need_dest(dest + "moe_lat_down");
        need_dest(dest + "moe_lat_up");
        need_dest(dest + "moe_lat_norm");
        need_dest(dest + "shexp_up");
        need_dest(dest + "shexp_down");
    };

    need_dest("token_embd");
    need_dest("output");
    need_dest("output_norm");
    need_dest("readout");
    auto out = pack.tensors.find("output");
    if (out == pack.tensors.end() || !basalt::kernels::cpu::exl3_supported(out->second.type))
        note(bad, "output dest is not an EXL3 head");

    if (g.mtp_layers > 0) {
        need_dest("mtp.enorm");
        need_dest("mtp.hnorm");
        need_dest("mtp.norm");
        need_dest("mtp.eh_proj");
        need_sdsa("mtp.");
        need_moe("mtp.", false);
        if (pack.experts.size() < (size_t) g.n_moe + 1)
            note(bad, "MTP expert layer missing for spec>0");
    }
    if (g.vision) {
        need_dest("v.patch_embd");
        need_dest("v.ln_pre");
        need_dest("v.pre_proj_norm");
        need_dest("v.merger");
        need_dest("v.adapter_in");
        need_dest("v.adapter_out");
        for (int l = 0; l < g.v_layers; ++l) {
            const std::string b = "v.blk." + std::to_string(l) + ".";
            need_dest(b + "attn_norm");
            need_dest(b + "ffn_norm");
            need_dest(b + "attn_qkv");
            need_dest(b + "attn_out");
            need_dest(b + "ffn_gate_up");
            need_dest(b + "ffn_down");
        }
    }

    if (!bad.empty()) {
        std::fprintf(stderr, "EXL3 shape audit found %zu mismatches\n", bad.size());
        const size_t show = bad.size() < 80 ? bad.size() : 80;
        for (size_t i = 0; i < show; ++i) std::fprintf(stderr, "  %s\n", bad[i].c_str());
        if (bad.size() > show) std::fprintf(stderr, "  ... %zu more\n", bad.size() - show);
        throw std::runtime_error("EXL3 shape audit failed");
    }
    require_uniform_exl3_prompt_path(pack);
    std::printf("EXL3 shape audit: %zu tensors, %zu recipes, %zu expert layers\n",
                pack.native.src.size(), pack.native.recipes.size(), pack.experts.size());
}

static void dequant_exl3_prefixes(const fs::path& root, const fs::path& outdir, int argc, char** argv) {
    nano::Pack pack;
    std::string err;
    require(nano::open_native(root.string(), pack, err), err.empty() ? "open EXL3 for dequant" : err.c_str());
    fs::create_directories(outdir);
    for (int i = 4; i < argc; ++i) {
        std::vector<uint8_t> out;
        require(nano::native_exl3_dequant_bf16(pack, argv[i], out, err),
                err.empty() ? "dequant EXL3 matrix" : err.c_str());
        std::string name = argv[i];
        for (char& c : name)
            if (c == '/') c = '_';
        const fs::path dest = outdir / (name + ".bf16");
        std::ofstream fh(dest, std::ios::binary);
        fh.write(reinterpret_cast<const char*>(out.data()), (std::streamsize) out.size());
        require(bool(fh), "write dequantized BF16");
    }
}

static void durable_dense(const fs::path& dir) {
    const fs::path shard = dir / "copy.bin";
    const std::string payload(64, 'k');
    {
        std::ofstream out(shard, std::ios::binary);
        out.write(payload.data(), (std::streamsize) payload.size());
        require(bool(out), "write copy shard");
    }
    nano::Pack pack;
    pack.native_mode = true;
    pack.native.kernel = "kestrel-basalt/mistral5/exl3";
    pack.native.experts_kernel = "basalt.mistral5.exl3";
    pack.native.projections_kernel = "basalt.mistral5.exl3";
    pack.native.mapping = "kestrel-native-exl3-v1";
    pack.native.content_id = std::string(64, 'a');
    pack.native.src["norm.weight"] = {shard.string(), "F32", {16}, 0, payload.size(), {}, {}};
    pack.native.recipes["output_norm"] = {nano::NativeRecipe::Kind::Copy, {"norm.weight"}, {16}, 1, 0, 0};
    nano::TensorRef tensor;
    tensor.name = "output_norm";
    tensor.bytes = payload.size();
    pack.tensors["output_norm"] = tensor;
    std::string err;
    const std::string dest = (dir / "native-dense.bin").string();
    require(nano::native_materialize_dense(pack, dest, err),
            err.empty() ? "materialize tiny dense image" : err.c_str());
    require(fs::is_regular_file(dest) && fs::file_size(dest) == payload.size(), "dense image published");
    require(fs::is_regular_file(dest + ".idx") && fs::is_regular_file(dest + ".mapping"),
            "dense index and mapping published");
    require(!fs::exists(dest + ".tmp") && !fs::exists(dest + ".idx.tmp"), "dense temps removed");
    require(nano::native_fsync_path(dest, err), err.empty() ? "fsync published dense image" : err.c_str());
    pack.tensors["output_norm"].offset = 0;
    require(nano::native_materialize_dense(pack, dest, err),
            err.empty() ? "reuse durable dense image" : err.c_str());
    require(pack.tensors["output_norm"].offset == 0, "reuse restores tensor offset");
}

int main(int argc, char** argv) try {
    if (argc > 4 && std::string(argv[1]) == "dequant") {
        dequant_exl3_prefixes(argv[2], argv[3], argc, argv);
        return 0;
    }
    if (argc > 2 && std::string(argv[2]) == "audit") {
        audit_exl3_shapes(argv[1]);
        return 0;
    }
    if (argc > 1) {
        bind_exl3_fixture(argv[1]);
        return 0;
    }
    char dir[] = "synthetic-XXXXXX";
    require(::mkdtemp(dir) != nullptr, "test directory");
    const fs::path tmp(dir);
    projection(tmp / "row");
    std::string err;
    nano::Pack nano_pack;
    muse::Pack muse_pack;
    require(!nano::open_native(tmp, nano_pack, err), "reject incomplete Nano");
    require(!muse::open_native(tmp, muse_pack, err), "reject incomplete Muse");
    const fs::path exl3 = tmp / "exl3";
    fs::create_directory(exl3);
    {
        std::ofstream(exl3 / "config.json") << "{}";
        std::ofstream(exl3 / "quantization_config.json") << "{\"quant_method\":\"exl3\"}";
        std::ofstream(exl3 / "model.safetensors.index.json") << "{}";
        std::ofstream(exl3 / "tekken.json") << "{}";
    }
    require(nano::is_exl3_dir(exl3.string()), "EXL3 directory");
    require(nano::is_native_nano_dir(exl3.string()), "EXL3 is native Nano");
    require(!nano::is_official_dir(exl3.string()), "EXL3 is not official MXFP4");
    fs::remove_all(tmp);
    tokenizer();
    adapters();
    fs::create_directory(tmp);
    durable_dense(tmp);
    fs::remove_all(tmp);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
