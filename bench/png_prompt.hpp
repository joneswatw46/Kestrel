#pragma once

#include "image_png.hpp"
#include "image_prompt.hpp"

#include <iosfwd>

namespace bench {
using PngContent = std::variant<std::string_view, kestrel::PngBytes, AssistantReply>;

ImagePrompt encode_png_prompt(const std::filesystem::path& root, std::span<const PngContent> chunks,
                              ImageLimits limits, std::size_t encoded_bytes);
#ifdef KESTREL_IMAGE_CHAT
// Empty for the normal resident ID protocol. Image frames leave stdin
// positioned at the first step command.
std::vector<ImagePrompt> resident_image_prompts(std::istream& input, int argc, const char* const* argv);
#endif
} // namespace bench
