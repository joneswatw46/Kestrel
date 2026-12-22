#pragma once

#include "chat_delivery.hpp"
#include "chat_request.hpp"

#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace bench {

inline std::string_view user_text(const kestrel::ChatMessage& message) {
    if (message.role != "user" || !message.content || !message.tool_calls.empty() ||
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
