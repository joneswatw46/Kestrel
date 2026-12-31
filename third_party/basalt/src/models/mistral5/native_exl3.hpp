#pragma once

#include "models/mistral5/pack.hpp"

#include <string>
#include <vector>

namespace basalt::models::mistral5 {

bool is_exl3_dir(const std::string& path);
bool open_exl3(const std::string& path, Pack& p, std::string& err);
bool native_exl3_realize(const Pack& p, const std::string& name, std::vector<uint8_t>& out, std::string& err);
bool native_exl3_dequant_bf16(const Pack& p, const std::string& prefix, std::vector<uint8_t>& out, std::string& err);
bool native_exl3_materialize_dense(Pack& p, const std::string& dest, std::string& err);
bool native_exl3_write_experts(const Pack& p, const std::string& dest, std::string& err);

}  // namespace basalt::models::mistral5
