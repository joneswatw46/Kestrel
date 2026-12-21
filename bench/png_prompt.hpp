#pragma once

#include "image_png.hpp"
#include "image_prompt.hpp"

namespace bench {
using PngContent = std::variant<std::string_view, kestrel::PngBytes, AssistantReply>;

ImagePrompt encode_png_prompt(const std::filesystem::path& root, std::span<const PngContent> chunks,
                              ImageLimits limits, std::size_t encoded_bytes);
} // namespace bench
