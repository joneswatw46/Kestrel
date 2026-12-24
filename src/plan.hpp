#pragma once

#include <filesystem>
#include <string>

namespace kestrel {

// Product gate for model.lock / model.kir / execution.kplan.
// pin_official requires the seven files to match tests/sm120.sha256.
// Mock / CPU fixture checks may set pin_official false and still require
// the three files, revision, lock hashes, SM120, rank 0, and kernel names.
bool verify_startup_plan(const std::filesystem::path& model_dir,
                         const std::filesystem::path& cache_dir,
                         bool pin_official,
                         std::string& err);

std::filesystem::path default_plan_cache();

}  // namespace kestrel
