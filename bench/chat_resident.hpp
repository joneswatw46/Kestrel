#pragma once

#include "chat_encode.hpp"
#include "chat_endpoint.hpp"
#include "dsa_select.hpp"
#if defined(__unix__) || defined(__APPLE__)
#include "chat_http.hpp"
#endif

namespace bench {

// Share the same request-local decoder and launch protocol between the
// buffered CLI and the synchronous connection handler. The callbacks
// must finish before returning so no decoder state survives a request.
template<class Serve>
void with_resident_codec(kestrel::ResidentChatStep& worker, const ChatCodec& codec, Serve serve) {
    std::function<bool(unsigned)> emit;
    serve([&](const kestrel::ChatRequest& request) {
              auto prompt = codec.encode(request);
              worker.check_prompt(prompt, request.max_tokens);
              emit = codec.decoder(worker.slot, &request);
              return prompt;
          },
          [&](const auto& ids, auto count, kestrel::ChatDelivery&) {
              return worker.generate_prompt(ids, count, std::move(emit));
          });
}

#if defined(__unix__) || defined(__APPLE__)
// The caller supplies one connected descriptor and a launcher channel.
// Emit SSE deltas as tokens arrive. The final event still requires reset.
inline void serve_resident_http(int fd, const kestrel::ChatEndpoint& endpoint,
                                std::string_view id, std::int64_t created,
                                kestrel::ResidentChatStep& worker, const ChatCodec& codec) {
    with_resident_codec(worker, codec, [&](auto encode, auto generate) {
        kestrel::serve_chat_http(fd, endpoint, id, created, worker, encode, generate);
    });
}
#endif

// One short, single-user request. The launcher consumes the first line as
// N and prompt IDs for --resident-step N CHECKPOINT ID ... . Subsequent
// lines are the worker's normal next/cancel protocol, never prompt text.
inline std::string resident_chat(const ChatCodec& codec, const std::string& body,
                                 std::istream& replies, std::ostream& commands) {
    constexpr auto context = kestrel::kDsaTopK;
    const kestrel::ChatEndpoint endpoint{"Nano", context, context, 1 << 20};
    kestrel::ResidentChatStep worker(replies, commands);
    std::string result;
    with_resident_codec(worker, codec, [&](auto encode, auto generate) {
        endpoint.serve("POST", "/v1/chat/completions", body, "id", 1, worker, encode,
            [&](std::string_view) {
                return [&](std::string_view bytes) {
                    result += bytes;
                    return bytes.size();
                };
            }, generate);
    });
    return result;
}
} // namespace bench
