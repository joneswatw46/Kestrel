#pragma once

#include "chat_encode.hpp"
#include "chat_endpoint.hpp"
#include "dsa_select.hpp"

namespace bench {

// One short, single-user request. The launcher consumes the first line as
// N and prompt IDs for --resident-step N CHECKPOINT ID ... . Subsequent
// lines are the worker's normal next/cancel protocol, never prompt text.
inline std::string resident_chat(const ChatCodec& codec, const std::string& body,
                                 std::istream& replies, std::ostream& commands) {
    constexpr auto context = kestrel::kDsaTopK;
    const kestrel::ChatEndpoint endpoint{"Nano", context, context, 1 << 20};
    kestrel::ResidentChatStep worker(replies, commands);
    std::string result;
    std::function<bool(unsigned)> emit;
    endpoint.serve("POST", "/v1/chat/completions", body, "id", 1, worker,
        [&](const kestrel::ChatRequest& request) {
            auto prompt = codec.encode(request);
            emit = codec.decoder(worker.slot, &request);
            return prompt;
        },
        [&](std::string_view) {
            return [&](std::string_view bytes) {
                result += bytes;
                return bytes.size();
            };
        },
        [&](const auto& ids, auto count, kestrel::ChatDelivery&) {
            commands << count;
            for (int id : ids) commands << ' ' << id;
            if (!(commands << '\n' << std::flush))
                throw std::runtime_error("resident prompt submission failed");
            return worker.generate(count, std::move(emit));
        });
    return result;
}
} // namespace bench
