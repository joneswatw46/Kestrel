#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

static constexpr const char* kOfficial[] = {
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors",
    "consolidated.safetensors.index.json",
    "params.json",
    "tekken.json",
};

static bool ends_with(std::string_view value, std::string_view suffix) {
    return value.size() >= suffix.size() &&
           value.substr(value.size() - suffix.size()) == suffix;
}

static void refuse(const std::string& message) {
    throw std::runtime_error(message);
}

static void check_token(std::string_view token) {
    if (ends_with(token, ".basalt") || token.find(".basalt/") != std::string_view::npos)
        refuse("refusing .basalt pack");
    if (token == "--mxfp8" || token == "--convert" || token == "--convert-mxfp8" ||
        token == "serve" || token == "--serve")
        refuse("refusing converted-pack or load-time MXFP8 startup");
}

int main(int argc, char** argv) try {
    std::string model_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        check_token(arg);
        if (arg == "--model-dir") {
            if (i + 1 >= argc) refuse("missing --model-dir");
            model_dir = argv[++i];
            check_token(model_dir);
            continue;
        }
        if (arg == "--help") {
            std::cout << "kestrel --model-dir DIR\n";
            return 0;
        }
        refuse(std::string("unknown argument: ") + std::string(arg));
    }
    if (model_dir.empty()) refuse("need --model-dir DIR");
    const fs::path root = model_dir;
    if (!fs::is_directory(root)) refuse("model directory missing");
    if (fs::exists(root / "model.basalt") || ends_with(root.filename().string(), ".basalt"))
        refuse("refusing .basalt pack");
    for (const char* name : kOfficial) {
        if (!fs::is_regular_file(root / name))
            refuse(std::string("missing official file: ") + name);
    }
    for (const auto& entry : fs::directory_iterator(root)) {
        if (ends_with(entry.path().filename().string(), ".basalt"))
            refuse("refusing .basalt pack");
    }
    std::cout << "accepted official directory; generation closed until Phase 3\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "kestrel: " << error.what() << '\n';
    return 2;
}
