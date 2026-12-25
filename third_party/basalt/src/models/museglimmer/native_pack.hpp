// Official Muse NVFP4 directory loader: native files, no .basalt pack and no load-time rewrite.
#pragma once

#include "models/museglimmer/pack.hpp"

#include <string>
#include <vector>

namespace basalt::models::museglimmer {

bool is_official_dir(const std::string& path);
bool verify_native_plan(const std::string& path, std::string& err);
bool open_native(const std::string& path, Pack& p, std::string& err);
bool native_realize(const Pack& p, const std::string& name, std::vector<uint8_t>& out, std::string& err);
bool native_materialize_dense(Pack& p, const std::string& dest, std::string& err);

}  // namespace basalt::models::museglimmer
