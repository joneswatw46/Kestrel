#include "png_prompt.hpp"

#include <stdexcept>

namespace bench {
ImagePrompt encode_png_prompt(const std::filesystem::path& root, std::span<const PngContent> chunks,
                              ImageLimits limits, std::size_t encoded_bytes) {
    std::vector<kestrel::PngBytes> files;
    for (const auto& chunk : chunks) {
        if (const auto* file = std::get_if<kestrel::PngBytes>(&chunk)) {
            if (files.size() >= limits.images) throw std::length_error("image count exceeded");
            files.push_back(*file);
        }
    }
    const auto images = kestrel::decode_png_batch(files, {
        limits.images, encoded_bytes, limits.source_bytes, limits.chw_bytes});
    std::vector<Content> decoded;
    std::size_t next = 0;
    for (const auto& chunk : chunks) {
        if (const auto* text = std::get_if<std::string_view>(&chunk)) {
            decoded.emplace_back(*text);
        } else if (const auto* reply = std::get_if<AssistantReply>(&chunk)) {
            decoded.emplace_back(*reply);
        } else {
            const auto& image = images[next++];
            decoded.emplace_back(DecodedImage{image.width, image.height, image.channels, image.pixels});
        }
    }
    return encode_image_prompt(root, decoded, limits);
}
} // namespace bench
