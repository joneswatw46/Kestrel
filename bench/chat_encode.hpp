#pragma once

#include "chat_request.hpp"

#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace bench {

// The pinned single-turn template has no representation for system messages,
// supplied history or tools. Never discard them to make a prompt fit.
inline std::string_view single_user_content(const kestrel::ChatRequest& request) {
    if (request.messages.size() != 1 || !request.tools.empty())
        throw std::invalid_argument("expected one chat message without tools");
    const auto& message = request.messages.front();
    if (message.role != "user" || !message.content || !message.tool_calls.empty() ||
        !message.tool_call_id.empty())
        throw std::invalid_argument("expected a user text message");
    return *message.content;
}

// Create once per pinned checkpoint. ChatEndpoint copies the callback per
// request, but all copies share the validated, immutable Tekken vocabulary.
std::function<std::vector<int>(const kestrel::ChatRequest&)>
make_chat_encoder(const std::filesystem::path& root);

} // namespace bench
