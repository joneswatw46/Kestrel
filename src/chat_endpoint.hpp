#pragma once

#include "chat_delivery.hpp"
#include "chat_request.hpp"
#include "kv_page.hpp"

namespace kestrel {

// HTTP transport supplies a bounded, fully received request. Tokenization
// includes the rendered template, images and tools before slot admission.
struct ChatEndpoint {
    std::string model;
    std::size_t context, output_limit, body_limit;

    template<class Encode, class Open, class Generate>
    void serve(std::string_view method, std::string_view path, const std::string& body,
               std::string_view id, std::int64_t created, ChatDelivery& slot,
               Encode encode, Open open, Generate generate) const {
        if (method != "POST" || path != "/v1/chat/completions")
            throw std::invalid_argument("unsupported chat route");
        if (body.size() > body_limit || !context || context > kMaxTokens ||
            !output_limit || output_limit > context)
            throw std::invalid_argument("invalid chat limits");
        if (!slot.ready()) throw std::logic_error("chat slot unavailable");
        const auto request = parse_chat_request(body, output_limit);
        if (request.model != model || id.empty() || created < 0)
            throw std::invalid_argument("invalid chat metadata");
        const auto prompt = encode(request);
        if (prompt.empty() || prompt.size() > context - request.max_tokens)
            throw std::invalid_argument("chat context exceeded");
        // A successful open returns a short-write-aware body sink. The
        // generator pushes complete UTF-8 events and reports length stops.
        auto sink = open(request.stream ? "text/event-stream" : "application/json");
        slot.start(std::move(sink), id, model, created, request.stream);
        try {
            const bool truncated = generate(prompt, request.max_tokens, slot);
            slot.finish(truncated);
        } catch (...) {
            // A failed write has already requested a drain. Never issue a
            // second cancel or reuse a slot with unconfirmed completion.
            if (slot.active()) slot.cancel();
            throw;
        }
    }
};
} // namespace kestrel
