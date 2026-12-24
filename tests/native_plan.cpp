// CPU contract: product GPU load requires model.lock, model.kir, and execution.kplan.
#include "plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "native plan contract: %s\n", what);
        std::exit(1);
    }
}

void write(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / "kestrel-native-plan-test";
    fs::remove_all(root);
    fs::create_directories(root);
    const char* official[] = {
        "consolidated-00001-of-00004.safetensors",
        "consolidated-00002-of-00004.safetensors",
        "consolidated-00003-of-00004.safetensors",
        "consolidated-00004-of-00004.safetensors",
        "consolidated.safetensors.index.json",
        "params.json",
        "tekken.json",
    };
    for (const char* name : official) write(root / name, "x");

    std::string err;
    check(!kestrel::verify_startup_plan(root, {}, false, err), "missing plan files must fail");
    check(err.find("missing model.lock") != std::string::npos, "missing lock is named");
    check(!kestrel::ensure_startup_plan(root, {}, false, err), "dummy checkpoint must not auto-create a plan");
    check(!fs::exists(root / "model.lock") && !fs::exists(root / "model.kir") &&
              !fs::exists(root / "execution.kplan"),
          "failed first load must not write a passing plan");

    write(root / "model.lock", "{}");
    write(root / "model.kir", "{}");
    write(root / "execution.kplan", "{}");
    check(!kestrel::verify_startup_plan(root, {}, false, err), "empty plan objects must fail");

    fs::remove_all(root);
    return 0;
}
