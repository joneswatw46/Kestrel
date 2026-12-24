#include "png_prompt.hpp"
#ifdef KESTREL_IMAGE_CHAT
#include "chat_encode.hpp"
#include "dsa_select.hpp"
#include "resident_options.hpp"
#endif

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

#ifdef KESTREL_IMAGE_CHAT
std::vector<ImagePrompt> resident_image_prompts(std::istream& input, int argc, const char* const* argv) {
    unsigned reserve_mib;
    const int root = resident_root(argc, argv, reserve_mib);
    if (std::string_view(argv[root + 1]) != "--stdin-image") return {};
    if (std::string_view(argv[1]) != "--resident-step" || argc != root + 3)
        throw std::invalid_argument("--stdin-image requires resident step and a single byte count");
    constexpr auto context = kestrel::kDsaTopK;
    constexpr std::size_t max_bytes = 1U << 20;
    // Match the launcher's canonical count and leave room for a prompt
    // before reading any bytes from the shared command pipe.
    const std::string_view steps(argv[2]);
    const auto count = token_id(steps, context);
    if (!count || steps.front() == '0') throw std::invalid_argument("invalid generation length");
    const std::string_view length(argv[root + 2]);
    std::size_t bytes{};
    const auto end = length.data() + length.size();
    const auto result = std::from_chars(length.data(), end, bytes);
    if (result.ec != std::errc{} || result.ptr != end || !bytes || bytes > max_bytes || length.front() == '0')
        throw std::invalid_argument("invalid image request length");

    // No line terminator or EOF check here: next/cancel shares this pipe.
    std::string body(bytes, '\0');
    if (!input.read(body.data(), bytes))
        throw std::invalid_argument("incomplete image request");
    const auto request = kestrel::parse_chat_request(body, context);
    if (request.model != "Nano" || request.max_tokens != static_cast<unsigned>(count))
        throw std::invalid_argument("image request model or output limit mismatch");
    std::vector<ImagePrompt> prompts;
    prompts.push_back(encode_image_chat(argv[root], request, {8, 64U << 20, 64U << 20, context}, max_bytes));
    return prompts;
}
#endif
} // namespace bench
