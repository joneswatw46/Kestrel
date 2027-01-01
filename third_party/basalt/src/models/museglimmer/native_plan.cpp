#include "models/museglimmer/native_plan.hpp"

#include "plan.hpp"

namespace basalt::models::museglimmer {

bool verify_native_plan(const std::string& path, std::string& err) {
    return kestrel::verify_native_start(path, kestrel::default_plan_cache(), !kestrel::unpinned_weights_env(), err);
}

}  // namespace basalt::models::museglimmer
