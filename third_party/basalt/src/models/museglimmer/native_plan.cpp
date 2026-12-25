#include "models/museglimmer/native_plan.hpp"

#include "plan.hpp"

#include <cstdlib>
#include <filesystem>

namespace basalt::models::museglimmer {

bool verify_native_plan(const std::string& path, std::string& err) {
    std::filesystem::path cache;
    if (const char* env = std::getenv("KESTREL_CACHE"); env && *env) cache = env;
    if (!kestrel::ensure_startup_plan(path, cache, true, err)) return false;
    return kestrel::verify_startup_plan(path, cache, true, err);
}

}  // namespace basalt::models::museglimmer
