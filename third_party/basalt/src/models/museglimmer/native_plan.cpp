#include "models/museglimmer/native_plan.hpp"

#include "plan.hpp"

#include <cstdlib>
#include <filesystem>

namespace basalt::models::museglimmer {

bool verify_native_plan(const std::string& path, std::string& err) {
    std::filesystem::path cache;
    if (const char* env = std::getenv("KESTREL_CACHE"); env && *env) cache = env;
    const bool pin_official = !kestrel::unpinned_weights_env();
    if (!kestrel::ensure_startup_plan(path, cache, pin_official, err)) return false;
    return kestrel::verify_startup_plan(path, cache, pin_official, err);
}

}  // namespace basalt::models::museglimmer
