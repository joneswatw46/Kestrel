#include "models/mistral5/native_pack.hpp"
#include "models/mistral5/places.hpp"
#include "models/museglimmer/native_pack.hpp"
#include "models/museglimmer/places.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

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

int main() try {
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
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
