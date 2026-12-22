#include "chat_endpoint.hpp"

#include <sstream>
#include <vector>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("chat endpoint contract");
}

void resident_replay(std::string replies, unsigned disconnect, bool confirmed,
                     std::string expected_actions, unsigned eos = 0) {
    using namespace kestrel;
    const ChatEndpoint api{"Nano", 32768, 4, 4096};
    std::istringstream ids(replies + (confirmed ? "13125\n1046\n3339\n1460\ndone\n" : ""));
    std::ostringstream actions;
    ResidentChatStep engine(ids, actions);
    int opened = 0;
    std::string output;
    auto run = [&] {
        api.serve("POST", "/v1/chat/completions",
                  R"({"model":"Nano","messages":[{"role":"user","content":"code"}],"stream":true})",
                  "id", 1, engine.slot,
                  [](const auto&) { return std::vector<int>{1, 17, 42}; },
                  [&](std::string_view type) {
                      check(type == "text/event-stream");
                      ++opened;
                      output.clear();
                      return [&](std::string_view data) -> std::size_t {
                          if (disconnect && data.find(std::to_string(disconnect)) != data.npos)
                              return 0;
                          output += data;
                          return data.size();
                      };
                  },
                  [&](const auto&, auto limit, ChatDelivery& events) {
                      return engine.generate(limit, [&](unsigned id) {
                          if (id == eos) return true;
                          events.text(std::to_string(id));
                          return false;
                      });
                  });
    };
    bool failed = false;
    try { run(); } catch (const std::runtime_error&) { failed = true; }
    check(failed == (disconnect != 0 || !confirmed));
    check(actions.str() == expected_actions && engine.slot.ready() == confirmed);
    check(!engine.slot.active() && (output.find("[DONE]") == output.npos) == failed);
    if (!confirmed) {
        try { run(); throw std::runtime_error("reused unconfirmed slot"); }
        catch (const std::logic_error&) {}
        check(opened == 1 && actions.str() == expected_actions);
        return;
    }
    disconnect = eos = 0;
    run();
    check(actions.str() == expected_actions + "next\nnext\nnext\n");
    ChatResponse ref("id", "Nano", 1, true);
    auto expected = ref.start();
    for (auto value : {"13125", "1046", "3339", "1460"}) expected += ref.text(value);
    expected += ref.finish(true);
    check(opened == 2 && output == expected && engine.slot.ready());
}
}

int main() {
    using namespace kestrel;
    // First case follows the resident-step fixture in tests/resident.py.
    resident_replay("13125\ncancelled\n", 13125, true, "cancel\n");
    resident_replay("13125\n1046\ncancelled\n", 1046, true, "next\ncancel\n");
    resident_replay("13125\n1046\n3339\n1460\ndone\n", 1460, true, "next\nnext\nnext\n");
    resident_replay("13125\n1046\ncancelled\n", 0, true, "next\ncancel\n", 1046);
    resident_replay("13125\ndone\n", 13125, false, "cancel\n");
    resident_replay("13125\n1046\n3339\n1460\ncancelled\n", 0, false, "next\nnext\nnext\n");
    resident_replay("13125\ncancelled", 13125, false, "cancel\n");
    resident_replay("13125\ncancelledX\n", 13125, false, "cancel\n");
    resident_replay(std::string("12\0\n", 4), 0, false, "");
    resident_replay("262144\n", 0, false, "");
    resident_replay("12x\n", 0, false, "");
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
