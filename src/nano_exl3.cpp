#include "nano_exl3.hpp"
#include "kestrel_weights.hpp"

#include <fstream>
#include <system_error>

namespace kestrel {
namespace fs = std::filesystem;

bool is_nano_exl3_dir(const fs::path& root) {
    std::error_code ec;
    if (!fs::is_directory(root, ec)) return false;
    if (is_converted_only_pack(root))
        return kestrel_pack_family(root) == "nano-exl3" &&
               fs::is_regular_file(root / "config.json", ec) &&
               fs::is_regular_file(root / "quantization_config.json", ec) &&
               fs::is_regular_file(root / "tekken.json", ec);
    if (!fs::is_regular_file(root / "config.json", ec)) return false;
    if (!fs::is_regular_file(root / "quantization_config.json", ec)) return false;
    if (!fs::is_regular_file(root / "model.safetensors.index.json", ec)) return false;
    if (!fs::is_regular_file(root / "tekken.json", ec)) return false;
    if (fs::is_regular_file(root / "params.json", ec)) return false;
    std::ifstream in(root / "quantization_config.json");
    if (!in) return false;
    std::string head(256, '\0');
    in.read(head.data(), (std::streamsize) head.size());
    head.resize((size_t) in.gcount());
    return head.find("\"quant_method\"") != std::string::npos && head.find("exl3") != std::string::npos;
}

std::vector<std::string> nano_exl3_files(const fs::path& root) {
    std::vector<std::string> names = {
        "config.json", "quantization_config.json", "model.safetensors.index.json", "tekken.json"};
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("model-", 0) == 0 && name.size() > 12 &&
            name.compare(name.size() - 12, 12, ".safetensors") == 0)
            names.push_back(name);
    }
    return names;
}

bool require_nano_exl3_files(const fs::path& root, std::string& err) {
    err.clear();
    if (!is_nano_exl3_dir(root)) {
        err = "not a Nano EXL3 directory";
        return false;
    }
    std::error_code ec;
    bool shard = false;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
        const std::string name = entry.path().filename().string();
        if (name.size() >= 7 && name.compare(name.size() - 7, 7, ".basalt") == 0) {
            err = "refusing .basalt pack";
            return false;
        }
        if (name.rfind("model-", 0) == 0 && name.size() > 12 &&
            name.compare(name.size() - 12, 12, ".safetensors") == 0)
            shard = true;
    }
    if (is_converted_only_pack(root)) {
        if (!fs::is_regular_file(root / "native-dense.bin", ec) ||
            !fs::is_regular_file(root / "native-experts.bin", ec)) {
            err = "incomplete .kestrel pack: missing converted EXL3 weights";
            return false;
        }
        return true;
    }
    if (!shard) {
        err = "missing Nano EXL3 safetensors shard";
        return false;
    }
    return true;
}

}  // namespace kestrel
