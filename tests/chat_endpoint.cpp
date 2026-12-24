#include "chat_endpoint.hpp"

#include <iterator>
#include <sstream>
#include <vector>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("chat endpoint contract");
}

void launch_prompt() {
    using namespace kestrel;
    std::istringstream replies("11\n2\ncancelled\n21\n22\ndone\n");
    std::ostringstream commands;
    commands << std::hex; // The launcher protocol is always decimal.
    ResidentChatStep worker(replies, commands);
    const std::vector<int> prompt{1, 3, 1097, 1419, 4};
    auto invoke = [&](const std::vector<int>& ids, std::size_t count) {
        worker.slot.start([](std::string_view s) { return s.size(); }, "id", "Nano", 1, true);
        auto limited = worker.generate_prompt(ids, count, [&](unsigned id) {
            if (id == 2) return true;
            worker.slot.text(std::to_string(id));
            return false;
        });
        worker.slot.finish(limited);
        return limited;
    };
    for (auto ids : std::vector<std::vector<int>>{{}, {1, -1}, {1, 262144},
                                                  std::vector<int>(kDsaTopK - 2, 1)}) {
        try { invoke(ids, 3); throw std::runtime_error("bad prompt accepted"); }
        catch (const std::invalid_argument&) { worker.slot.cancel(); }
        check(commands.str().empty() && worker.slot.ready() && replies.peek() == '1');
    }
    check(!invoke(prompt, 3));
    check(commands.str() == "3 1 3 1097 1419 4\nnext\ncancel\n" && worker.slot.ready());
    check(invoke({0, 262143}, 2));
    check(commands.str() == "3 1 3 1097 1419 4\nnext\ncancel\n2 0 262143\nnext\n");
    check(worker.slot.ready() && replies.peek() == std::char_traits<char>::eof());
}

void failed_launch(bool short_write, bool exceptions) {
    using namespace kestrel;
    struct Broken : std::stringbuf {
        bool partial = false;
        std::streamsize xsputn(const char* s, std::streamsize n) override {
            return std::stringbuf::xsputn(s, partial && n ? n - 1 : n);
        }
        int sync() override { return -1; }
    } pipe;
    pipe.partial = short_write;
    std::ostream commands(&pipe);
    if (exceptions) commands.exceptions(std::ios::badbit | std::ios::failbit);
    std::istringstream replies("11\ndone\n");
    ResidentChatStep worker(replies, commands);
    const ChatEndpoint endpoint{"Nano", 32, 1, 1024};
    std::string output;
    unsigned opened = 0;
    auto run = [&] {
        endpoint.serve("POST", "/v1/chat/completions",
            R"({"model":"Nano","messages":[{"role":"user","content":"code"}],"stream":true})",
            "id", 1, worker, [](const auto&) { return std::vector<int>{1, 3, 4}; },
            [&](std::string_view) {
                ++opened;
                return [&](std::string_view s) { output += s; return s.size(); };
            },
            [&](const auto& ids, auto count, ChatDelivery&) {
                return worker.generate_prompt(ids, count, [](unsigned) { return false; });
            });
    };
    bool failed = false;
    try { run(); } catch (const std::runtime_error&) { failed = true; }
    check(failed && !worker.slot.ready() && !worker.slot.active());
    check(pipe.str() == (short_write ? "1 1 3 4" : "1 1 3 4\n"));
    check(output.find("[DONE]") == output.npos && replies.tellg() == 0);
    commands.clear();
    try { run(); throw std::runtime_error("reused failed launcher"); }
    catch (const std::logic_error&) {}
    check(opened == 1 && replies.tellg() == 0);
}

void fixed_worker_limits() {
    using namespace kestrel;
    // Refuse to produce a reply before its command arrives. A premature
    // wait for "done" at the request cap fails here instead of hanging.
    struct Worker : std::streambuf {
        std::ostringstream actions;
        std::size_t index = 0;
        std::string reply;
        int_type underflow() override {
            struct Step { std::string_view expected, reply; };
            static constexpr Step script[] = {
                {"", "11\n"}, {"next\n", "12\n"}, {"next\ncancel\n", "cancelled\n"},
                {"next\ncancel\n", "21\n"}, {"next\ncancel\nnext\n", "22\n"},
                {"next\ncancel\nnext\nnext\n", "23\n"}, {"next\ncancel\nnext\nnext\n", "done\n"}};
            if (index == std::size(script) || actions.str() != script[index].expected)
                return traits_type::eof();
            reply = script[index++].reply;
            setg(reply.data(), reply.data(), reply.data() + reply.size());
            return traits_type::to_int_type(*gptr());
        }
    } worker;
    std::istream ids(&worker);
    ResidentChatStep engine(ids, worker.actions, 3);
    const ChatEndpoint api{"Nano", 32768, 4, 4096};
    unsigned encoded = 0, opened = 0, submitted = 0;
    std::string output;
    auto run = [&](unsigned limit) {
        api.serve("POST", "/v1/chat/completions",
                  R"({"model":"Nano","messages":[{"role":"user","content":"code"}],"stream":true,"max_tokens":)" +
                      std::to_string(limit) + "}",
                  "id", 1, engine,
                  [&](const auto&) { ++encoded; return std::vector<int>{1}; },
                  [&](std::string_view) {
                      ++opened;
                      output.clear();
                      return [&](std::string_view data) { output += data; return data.size(); };
                  },
                  [&](const auto&, auto cap, ChatDelivery& events) {
                      ++submitted;
                      return engine.generate(cap, [&](unsigned id) {
                          events.text(std::to_string(id));
                          return false;
                      });
                  });
    };
    try { run(4); throw std::runtime_error("oversize request admitted"); }
    catch (const std::invalid_argument&) {}
    check(!encoded && !opened && !submitted && !worker.index && worker.actions.str().empty());
    run(2);
    check(worker.index == 3 && engine.slot.ready() && output.find(R"("finish_reason":"length")") != output.npos);
    check(output.ends_with("data: [DONE]\n\n"));
    run(3);
    check(worker.index == 7 && worker.actions.str() == "next\ncancel\nnext\nnext\n");
    check(engine.slot.ready() && output.find(R"("content":"23")") != output.npos);
    check(output.find(R"("finish_reason":"length")") != output.npos && output.ends_with("data: [DONE]\n\n"));
}

void tool_argument_retry(bool stream, bool confirmed, bool final_token, bool embedded_nul = false) {
    using namespace kestrel;
    // The transport is length-delimited. A C-string comparison would
    // accept a complete "done" followed by an embedded NUL and suffix.
    const std::string ack = embedded_nul ? (final_token ? std::string("done\0x\n", 7)
                                                        : std::string("cancel\0ed\n", 10))
                                         : (final_token == confirmed ? "done\n" : "cancelled\n");
    const std::string first_actions = final_token ? "next\n" : "next\ncancel\n";
    std::istringstream replies("1\n2\n" + ack + "1\n2\ndone\n");
    std::ostringstream actions;
    ResidentChatStep engine(replies, actions);
    const ChatEndpoint api{"Nano", 32, 3, 4096};
    std::string output;
    auto run = [&](unsigned limit, std::string_view tail) {
        api.serve("POST", "/v1/chat/completions",
            R"({"model":"Nano","messages":[{"role":"user","content":"code"}],"max_tokens":)" +
                std::to_string(limit) + R"(,"stream":)" + (stream ? "true}" : "false}"),
            "id", 1, engine, [](const auto&) { return std::vector<int>{1}; },
            [&](std::string_view) {
                output.clear();
                return [&](std::string_view bytes) { output += bytes; return bytes.size(); };
            },
            [&](const auto&, auto cap, ChatDelivery& events) {
                return engine.generate(cap, [&](unsigned id) {
                    if (id == 1) {
                        events.tool("t", "read");
                        events.arguments(0, R"({"files":[{"path":"a")");
                    } else {
                        events.arguments(0, tail);
                    }
                    return id == 2;
                });
            });
    };
    try { run(final_token ? 2 : 3, R"(,"path":"b"}]})"); throw std::runtime_error("duplicate path accepted"); }
    catch (const std::invalid_argument& e) {
        check(confirmed && std::string_view(e.what()) == "duplicate chat field");
    } catch (const std::runtime_error& e) {
        check(!confirmed && std::string_view(e.what()) == "resident reset unconfirmed; cancellation unconfirmed");
    }
    check(engine.slot.ready() == confirmed && actions.str() == first_actions && replies.peek() == '1');
    check(output.empty() == !stream && output.find("[DONE]") == output.npos &&
          output.find(R"("finish_reason":"tool_calls")") == output.npos);
    if (!confirmed) {
        // A bad reset takes precedence over the arguments. The next turn
        // must not open a sink or consume a single queued token.
        const auto prefix = output;
        try { run(2, R"(},{"path":"c"}]})"); throw std::runtime_error("blocked retry accepted"); }
        catch (const std::logic_error& e) { check(std::string_view(e.what()) == "chat slot unavailable"); }
        check(output == prefix && actions.str() == first_actions && replies.peek() == '1');
        return;
    }
    // The same key in two distinct objects is valid. Reuse the same ID
    // and finish at the final token without another cancellation.
    run(2, R"(},{"path":"c"}]})");
    check(engine.slot.ready() && actions.str() == first_actions + "next\n" &&
          replies.peek() == std::char_traits<char>::eof());
    check(output.find(R"("finish_reason":"tool_calls")") != output.npos &&
          output.ends_with("data: [DONE]\n\n") == stream);
}

// A transport error after a valid worker reset cannot require a second
// cancellation. The next turn must not see a fragment of the old call.
enum class ToolStop { early, final, length };
void interrupted_terminal(bool stream, ToolStop stop, bool retry_stream) {
    using namespace kestrel;
    const bool final_token = stop != ToolStop::early;
    const auto terminal = stop == ToolStop::length ? R"("finish_reason":"length")"
                                                   : R"("finish_reason":"tool_calls")";
    std::istringstream ids(final_token ? "1\ndone\n2\ndone\n" : "1\ncancelled\n2\ndone\n");
    std::ostringstream sent;
    ResidentChatStep worker(ids, sent);
    const ChatEndpoint api{"Nano", 32, 2, 4096};
    std::string bytes;
    bool partial = false;
    auto run = [&](bool first) {
        const auto limit = first && !final_token ? 2 : 1;
        const bool sse = first ? stream : retry_stream;
        api.serve("POST", "/v1/chat/completions",
            R"({"model":"Nano","messages":[{"role":"user","content":"read"}],"max_tokens":)" +
                std::to_string(limit) + R"(,"stream":)" + (sse ? "true}" : "false}"),
            "id", 1, worker, [](const auto&) { return std::vector<int>{1}; },
            [&](std::string_view type) {
                check(type == (sse ? "text/event-stream" : "application/json"));
                bytes.clear();
                return [&, first](std::string_view part) -> std::size_t {
                    if (first && partial) return 0;
                    if (first && part.find(terminal) != part.npos) {
                        partial = true;
                        part = part.substr(0, 1);
                    }
                    bytes += part;
                    return part.size();
                };
            },
            [&](const auto&, auto count, ChatDelivery& events) {
                return worker.generate(count, [&](unsigned id) {
                    if (id == 1) {
                        events.tool("t", "read");
                        events.arguments(0, stop == ToolStop::length ? "{" : "{}");
                        return stop != ToolStop::length;
                    } else {
                        events.text("fresh");
                    }
                    return true;
                });
            });
    };
    try { run(true); throw std::runtime_error("missing write failure"); }
    catch (const std::runtime_error& e) { check(std::string_view(e.what()) == "invalid write progress"); }
    const std::string actions = final_token ? "" : "cancel\n";
    check(partial && worker.slot.ready() && !worker.slot.active() && ids.peek() == '2');
    check(sent.str() == actions && bytes.find("[DONE]") == bytes.npos);
    run(false);
    ChatResponse ref("id", "Nano", 1, retry_stream);
    auto expected = ref.start();
    expected += ref.text("fresh");
    expected += ref.finish();
    check(bytes == expected && worker.slot.ready() && sent.str() == actions &&
          ids.peek() == std::char_traits<char>::eof());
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
    launch_prompt();
    for (bool partial : {false, true})
        for (bool exceptions : {false, true})
            failed_launch(partial, exceptions);
    fixed_worker_limits();
    for (bool stream : {false, true})
        for (bool confirmed : {false, true})
            for (bool final_token : {false, true})
                tool_argument_retry(stream, confirmed, final_token);
    for (bool stream : {false, true})
        for (bool final_token : {false, true})
            tool_argument_retry(stream, false, final_token, true);
    for (bool stream : {false, true})
        for (auto stop : {ToolStop::early, ToolStop::final, ToolStop::length})
            for (bool retry_stream : {false, true})
                interrupted_terminal(stream, stop, retry_stream);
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
    resident_replay("00\n", 0, false, "");
    resident_replay("0\n000002\ncancelled\n", 0, false, "next\n", 2);
    resident_replay("262143\n0\n2\ncancelled\n", 0, true, "next\nnext\ncancel\n", 2);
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
