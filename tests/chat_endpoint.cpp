#include "chat_endpoint.hpp"

#include <vector>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("chat endpoint contract");
}
}

int main() {
    using namespace kestrel;
    const ChatEndpoint api{"Nano", 32768, 16, 4096};
    int cancelled = 0, finished = 0, opened = 0;
    bool drain = true, disconnect = false;
    ChatDelivery slot([&](bool cancel) {
        ++(cancel ? cancelled : finished);
        return drain;
    });
    std::string kind, output;
    std::size_t count = 32752;
    auto encode = [&](const ChatRequest& req) {
        check(req.messages.size() == 1);
        return std::vector<int>(count, 1);
    };
    auto open = [&](std::string type) {
        kind = type;
        ++opened;
        output.clear();
        return [&](std::string_view data) -> std::size_t {
            if (disconnect && output.size() >= 4) return 0;
            const auto n = std::min<std::size_t>(data.size(), 4);
            output.append(data.substr(0, n));
            return n;
        };
    };
    const std::string base = R"({"model":"Nano","messages":[{"role":"user","content":"code"}])";
    auto serve = [&](bool stream, bool fail = false) {
        api.serve("POST", "/v1/chat/completions",
                  base + (stream ? R"(,"stream":true})" : "}"),
                  "id", 1, slot, encode, open,
                  [&](const auto& prompt, auto limit, ChatDelivery& events) {
                      check(prompt.size() == count && limit == 16);
                      if (fail) throw std::runtime_error("generator failure");
                      events.text("中文");
                      events.tool("n", "read");
                      events.arguments(0, "{}");
                      return false;
                  });
    };
    ++count;
    try { serve(true); return 1; } catch (const std::invalid_argument&) {}
    check(!opened && slot.ready());
    --count;
    serve(true);
    check(kind == "text/event-stream" && output.ends_with("data: [DONE]\n\n"));
    check(output.find("tool_calls") != output.npos && finished == 1);
    disconnect = true;
    try { serve(true); return 1; } catch (const std::runtime_error&) {}
    check(cancelled == 1 && slot.ready());
    disconnect = false;
    try { serve(false, true); return 1; } catch (const std::runtime_error&) {}
    check(cancelled == 2 && slot.ready());
    serve(false);
    check(kind == "application/json" && finished == 2 && output.starts_with("{"));
    check(output.find("中文") != output.npos && output.find("[DONE]") == output.npos);
    drain = false;
    try { serve(false, true); return 1; } catch (const std::runtime_error&) {}
    check(cancelled == 3 && !slot.ready() && !slot.active());
    try { serve(true); return 1; } catch (const std::logic_error&) {}
    check(opened == 5);
}
