// Official Nano directory loader: seven native files, no .basalt pack and no MXFP8 rewrite.
#pragma once

#include "models/mistral5/pack.hpp"

#include <string>
#include <vector>

namespace basalt::core { class DownImage; }

namespace basalt::models::mistral5 {

bool is_official_dir(const std::string& path);
bool is_exl3_dir(const std::string& path);
inline bool is_native_nano_dir(const std::string& path) {
    return is_official_dir(path) || is_exl3_dir(path);
}
bool verify_native_plan(const std::string& path, std::string& err);
bool open_native(const std::string& path, Pack& p, std::string& err);
bool native_realize(const Pack& p, const std::string& name, std::vector<uint8_t>& out, std::string& err);
bool native_materialize_dense(Pack& p, const std::string& dest, std::string& err);
std::shared_ptr<core::DownImage> native_expert_image(const Pack& p, const std::string& dest, std::string& err);
std::string native_engine_cache_root(const std::string& path);
bool native_write_experts(const Pack& p, const std::string& dest, std::string& err);
bool native_fsync_path(const std::string& path, std::string& err);
void native_fsync_dir(const std::string& dir);

}  // namespace basalt::models::mistral5
