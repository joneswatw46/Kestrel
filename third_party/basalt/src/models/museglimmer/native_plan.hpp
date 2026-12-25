// Product gate: official Muse native load requires model.lock, model.kir, and execution.kplan.
#pragma once

#include <string>

namespace basalt::models::museglimmer {

bool verify_native_plan(const std::string& path, std::string& err);

}  // namespace basalt::models::museglimmer
