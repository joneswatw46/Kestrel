// CPU contract: runtime tensor maps come from model.kir records.
#include "plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>

namespace fs = std::filesystem;

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "kir mapping: %s\n", what);
        std::exit(1);
    }
}

void write(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / "kestrel-kir-mapping-test";
    fs::remove_all(root);
    fs::create_directories(root);
    write(root / "model.lock", "{}");
    write(root / "execution.kplan", "{}");

    write(root / "model.kir",
          "{\"tensors\":{\"norm.weight\":{\"shard\":\"consolidated-00001-of-00004.safetensors\","
          "\"dtype\":\"F32\",\"shape\":[4],\"offset\":128,\"size\":16,\"encoding\":\"F32\",\"format\":\"F32\","
          "\"layout_path\":\"f32-native\"}}}");
    std::map<std::string, kestrel::KirTensor> tensors;
    std::string err;
    check(kestrel::load_kir_tensors(root, {}, tensors, err), "complete KIR records must load");
    check(tensors.size() == 1, "one tensor");
    check(tensors["norm.weight"].shard == "consolidated-00001-of-00004.safetensors", "shard");
    check(tensors["norm.weight"].offset == 128 && tensors["norm.weight"].size == 16, "offset and size");
    check(tensors["norm.weight"].shape == std::vector<std::uint64_t>{4}, "shape");

    write(root / "model.kir",
          "{\"tensors\":{\"norm.weight\":{\"dtype\":\"F32\",\"encoding\":\"F32\",\"format\":\"F32\"}}}");
    check(!kestrel::load_kir_tensors(root, {}, tensors, err), "missing shard/offset must fail");
    check(err.find("shard") != std::string::npos, "missing shard is named");

    write(root / "model.kir",
          "{\"tensors\":{\"norm.weight\":{\"shard\":\"consolidated-00001-of-00004.safetensors\","
          "\"dtype\":\"F32\",\"shape\":[4],\"offset\":128,\"size\":16,\"encoding\":\"MXFP8\",\"format\":\"MXFP8\","
          "\"layout_path\":\"mxfp8\"}}}");
    check(!kestrel::load_kir_tensors(root, {}, tensors, err), "unknown format must fail");
    check(err.find("unknown format") != std::string::npos, "unknown format is named");

    write(root / "model.kir", "{\"tensors\":{}}");
    check(!kestrel::load_kir_tensors(root, {}, tensors, err), "empty inventory must fail");

    fs::remove_all(root);
    return 0;
}
