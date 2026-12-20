#pragma once

#include <filesystem>
#include <span>
#include <vector>

namespace bench {
// Independent UTF-8 requests. Both modes include BOS, neither appends EOS.
std::vector<std::vector<int>> encode_prompts(const std::filesystem::path& root,
                                             std::span<char*> prompts, bool chat);
} // namespace bench
