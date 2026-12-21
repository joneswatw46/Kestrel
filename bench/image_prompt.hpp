#pragma once

#include "image_pixels.hpp"

#include <filesystem>
#include <string>
#include <string_view>
#include <variant>

namespace bench {
inline constexpr int image_eos = 2;  // Pinned Tekken v15.

struct DecodedImage {
    int width, height, channels;
    std::span<const std::uint8_t> bytes;
};
// A supplied assistant message separates two user turns.
struct AssistantReply { std::string_view text; };
using Content = std::variant<std::string_view, DecodedImage, AssistantReply>;

struct ImageLimits {
    std::size_t images, source_bytes, chw_bytes, tokens;  // Per request, including all images.
};

struct PatchPosition {
    int row, column;     // Image-local 14 x 14 grid, before merging.
    std::size_t token;   // Absolute ID 10 position, shared by a 2 x 2 cell.
};

struct PromptImage {
    std::size_t source, begin;  // Input chunk number and first marker in the expanded prompt.
    int width, height, channels;  // Original shape is part of the source identity.
    std::string sha256;
    std::vector<std::size_t> positions;  // Absolute ID 10 positions, excluding row/end controls.
    kestrel::ImagePixels pixels;
    std::vector<PatchPosition> patches;  // Row-major, no padding or control tokens.
};

struct ImagePrompt {
    std::vector<int> tokens;
    std::vector<PromptImage> images;
};

// Pinned v15, at least one image in the history. No device submission.
ImagePrompt encode_image_prompt(const std::filesystem::path& root, std::span<const Content> chunks,
                                ImageLimits limits);
void validate_image_prompt(const ImagePrompt& prompt, std::span<const Content> chunks);
} // namespace bench
