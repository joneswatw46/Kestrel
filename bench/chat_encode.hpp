#pragma once

#include "chat_delivery.hpp"
#include "chat_request.hpp"
#ifdef KESTREL_IMAGE_CHAT
#include "png_prompt.hpp"
#endif

#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace bench {

inline std::string_view user_text(const kestrel::ChatMessage& message) {
    if (message.role != "user" || !message.content || !message.parts.empty() || !message.tool_calls.empty() ||
        !message.tool_call_id.empty())
        throw std::invalid_argument("expected a user text message");
    return *message.content;
}

// The plain single-turn template must not discard history or declarations.
inline std::string_view single_user_content(const kestrel::ChatRequest& request) {
    if (request.messages.size() != 1 || !request.tools.empty())
        throw std::invalid_argument("expected one chat message without tools");
    return user_text(request.messages.front());
}

#ifdef KESTREL_IMAGE_CHAT
// Preserve both the tokens and the pixel mappings. The text-only resident
// protocol cannot transport image embeddings and must never receive just IDs.
inline ImagePrompt encode_image_chat(const std::filesystem::path& root,
                                     const kestrel::ChatRequest& request,
                                     ImageLimits limits, std::size_t encoded_bytes) {
    if (!request.tools.empty() || request.messages.size() % 2 != 1)
        throw std::invalid_argument("expected alternating image chat ending with a user");
    if (!request.max_tokens || request.max_tokens >= limits.tokens)
        throw std::length_error("no room for image chat prompt");
    limits.tokens -= request.max_tokens;
    std::vector<PngContent> chunks;
    bool user = true;
    for (const auto& message : request.messages) {
        if (!message.tool_calls.empty() || !message.tool_call_id.empty() ||
            message.role != (user ? "user" : "assistant") ||
            message.content.has_value() != message.parts.empty())
            throw std::invalid_argument("unsupported image chat message");
        if (!user) {
            if (!message.content) throw std::invalid_argument("expected text reply");
            chunks.emplace_back(AssistantReply{*message.content});
        } else if (message.content) {
            chunks.emplace_back(std::string_view(*message.content));
        } else {
            for (const auto& part : message.parts) {
                if (const auto* text = std::get_if<std::string>(&part))
                    chunks.emplace_back(std::string_view(*text));
                else
                    chunks.emplace_back(kestrel::PngBytes(std::get<kestrel::ChatMessage::Png>(part)));
            }
        }
        user = !user;
    }
    return encode_png_prompt(root, chunks, limits, encoded_bytes);
}
#endif

struct ChatCodec {
    std::function<std::vector<int>(const kestrel::ChatRequest&)> encode;
    // The lookup owns the backing vocabulary. Its input is an ordinary BPE rank.
    std::function<std::string_view(unsigned)> piece;

    // Bind a fresh decoder to each request before ResidentChatStep::generate.
    std::function<bool(unsigned)> decoder(kestrel::ChatDelivery& slot,
                                          const kestrel::ChatRequest* request = nullptr) const;
};

// Create once per pinned checkpoint. Callback copies share the immutable vocabulary.
ChatCodec make_chat_codec(const std::filesystem::path& root);
std::function<std::vector<int>(const kestrel::ChatRequest&)>
make_chat_encoder(const std::filesystem::path& root);

} // namespace bench
