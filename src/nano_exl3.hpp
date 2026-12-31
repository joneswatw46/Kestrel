#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace kestrel {

inline constexpr const char* kNanoExl3Kernel = "kestrel-basalt/mistral5/exl3-mixed";
inline constexpr const char* kNanoExl3KernelUniform = "kestrel-basalt/mistral5/exl3";
inline constexpr const char* kNanoExl3Mapping = "nano-exl3-mul1";
inline constexpr const char* kNanoExl3Repo = "turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3";

bool is_nano_exl3_dir(const std::filesystem::path& root);
bool require_nano_exl3_files(const std::filesystem::path& root, std::string& err);
std::vector<std::string> nano_exl3_files(const std::filesystem::path& root);

}  // namespace kestrel
