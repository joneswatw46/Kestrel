#pragma once

#include "chat_encode.hpp"
#include "chat_endpoint.hpp"
#include "dsa_select.hpp"
#include <algorithm>
#if defined(__unix__) || defined(__APPLE__)
#include "chat_http.hpp"
#endif

namespace bench {

// Share the same request-local decoder and launch protocol between the
// buffered CLI and the synchronous connection handler. The callbacks
// must finish before returning so no decoder state survives a request.
template<class Serve>
void with_resident_codec(kestrel::ResidentChatStep& worker, const ChatCodec& codec, Serve serve,
                         const std::filesystem::path& root = {}) {
    std::function<bool(unsigned)> emit;
    std::string image_body;
    serve([&](const kestrel::ChatRequest& request, const std::string& body = {}) {
              image_body.clear();
              std::vector<int> prompt;
              if (std::any_of(request.messages.begin(), request.messages.end(),
                              [](const auto& message) { return !message.parts.empty(); })) {
#ifdef KESTREL_IMAGE_CHAT
                  if (root.empty()) throw std::invalid_argument("expected image checkpoint");
                  // The image worker receives the exact JSON, without the
                  // endpoint's model name or local default generation cap.
                  if (request.model != "Nano" || !request.explicit_max_tokens)
                      throw std::invalid_argument("expected Nano with explicit image output limit");
                  worker.check_image_request(body, request.max_tokens);
                  prompt = encode_image_chat(root, request,
                      {8, 64U << 20, 64U << 20, kestrel::kDsaTopK}, 1U << 20).tokens;
                  image_body = body;
#else
                  throw std::invalid_argument("resident image support disabled");
#endif
              } else {
                  prompt = codec.encode(request);
              }
              worker.check_prompt(prompt, request.max_tokens, !image_body.empty());
              emit = codec.decoder(worker.slot, &request);
              return prompt;
          },
          [&](const auto& ids, auto count, kestrel::ChatDelivery&) {
              return worker.generate_prompt(ids, count, std::move(emit), image_body);
          });
}

#if defined(__unix__) || defined(__APPLE__)
// The caller supplies one connected descriptor and a launcher channel.
// Emit SSE deltas as tokens arrive. The final event still requires reset.
inline void serve_resident_http(int fd, const kestrel::ChatEndpoint& endpoint,
                                std::string_view id, std::int64_t created,
                                kestrel::ResidentChatStep& worker, const ChatCodec& codec,
                                const std::filesystem::path& root = {}) {
    with_resident_codec(worker, codec, [&](auto encode, auto generate) {
        kestrel::serve_chat_http(fd, endpoint, id, created, worker, encode, generate);
    }, root);
}
#endif

// The launcher consumes either a text ID line or a length-prefixed image
// request. The next byte starts the normal next/cancel protocol.
inline std::string resident_chat(const ChatCodec& codec, const std::string& body,
                                 std::istream& replies, std::ostream& commands,
                                 const std::filesystem::path& root = {},
                                 kestrel::ResidentChatStep::TextContext context =
                                     kestrel::ResidentChatStep::TextContext::standard) {
    kestrel::ResidentChatStep worker(replies, commands, context);
    const kestrel::ChatEndpoint endpoint{"Nano", worker.text_context(), kestrel::kDsaTopK, 1 << 20};
    std::string result;
    with_resident_codec(worker, codec, [&](auto encode, auto generate) {
        endpoint.serve("POST", "/v1/chat/completions", body, "id", 1, worker, encode,
            [&](std::string_view) {
                return [&](std::string_view bytes) {
                    result += bytes;
                    return bytes.size();
                };
            }, generate);
    }, root);
    return result;
}
} // namespace bench
