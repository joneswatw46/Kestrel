#include "chat_response.hpp"

#include <array>
#include <iostream>

namespace {

using kestrel::ChatResponse;
using namespace std::string_view_literals;

void check(bool ok) {
    if (!ok) throw std::runtime_error("chat response mismatch");
}

template<class F>
void rejects(F fn) {
    try {
        fn();
    } catch (const std::logic_error&) {
        return;
    }
    throw std::runtime_error("invalid chat event accepted");
}

std::string fixture(bool stream) {
    ChatResponse r("chatcmpl-test", "Nano", 123, stream);
    auto bytes = r.start();
    bytes += r.text("我會查詢");
    bytes += r.text("\"\\\r\ndata: [DONE]\n\n\0"sv);
    bytes += r.tool("call_1", "weather");
    bytes += r.arguments(0, R"({"city":")");
    bytes += r.tool("call_2", "time");
    bytes += r.arguments(1, R"({"utc":)");
    bytes += r.arguments(0, R"(台北"})");
    bytes += r.arguments(1, "true}");
    check(stream || bytes.empty());
    bytes += r.finish();
    rejects([&]{ r.finish(); });
    rejects([&]{ r.cancel(); });
    rejects([&]{ r.text("extra"); });
    return bytes;
}

void reassemble() {
    simdjson::dom::parser parser;
    std::string text, reason;
    struct Tool { std::string id, name, args; };
    std::array<Tool, 2> tools;
    auto bytes = fixture(true);
    std::string_view rest(bytes);
    unsigned frames = 0;
    while (rest != "data: [DONE]\n\n") {
        check(rest.starts_with("data: ") && reason.empty());
        rest.remove_prefix(6);
        const auto end = rest.find("\n\n");
        check(end != rest.npos && rest.find_first_of("\r\n") == end);
        auto frame = parser.parse(std::string(rest.substr(0, end))).value();
        rest.remove_prefix(end + 2);
        check(frame["object"].get_string().value() == "chat.completion.chunk");
        check(frame["id"].get_string().value() == "chatcmpl-test");
        auto first = frame["choices"].at(0).value();
        auto delta = first["delta"].value();
        if (frames++ == 0) check(delta["role"].get_string().value() == "assistant");
        if (!first["finish_reason"].is_null()) {
            reason = first["finish_reason"].get_string().value();
            check(delta.get_object().value().size() == 0);
        }
        if (auto part = delta["content"]; !part.error()) text += part.get_string().value();
        if (auto calls = delta["tool_calls"]; !calls.error()) {
            auto call = calls.at(0).value();
            auto& tool = tools.at(call["index"].get_uint64().value());
            if (auto id = call["id"]; !id.error()) {
                check(call["type"].get_string().value() == "function");
                tool.id += id.get_string().value();
                tool.name += call["function"]["name"].get_string().value();
            }
            tool.args += call["function"]["arguments"].get_string().value();
        }
    }
    auto whole = parser.parse(fixture(false)).value();
    check(whole["object"].get_string().value() == "chat.completion");
    auto choice = whole["choices"].at(0).value();
    check(reason == "tool_calls" && choice["finish_reason"].get_string().value() == reason);
    auto msg = choice["message"].value();
    check(msg["role"].get_string().value() == "assistant");
    check(msg["content"].get_string().value() == text && text == "我會查詢\"\\\r\ndata: [DONE]\n\n\0"sv);
    check(tools[0].args == R"({"city":"台北"})" && tools[1].args == R"({"utc":true})");
    check(tools[0].name == "weather" && tools[1].name == "time");
    check(tools[0].id == "call_1" && tools[1].id == "call_2");
    for (std::size_t i = 0; i < tools.size(); ++i) {
        auto call = msg["tool_calls"].at(i).value();
        check(call["id"].get_string().value() == tools[i].id);
        check(call["function"]["name"].get_string().value() == tools[i].name);
        check(call["function"]["arguments"].get_string().value() == tools[i].args);
    }
}

void boundaries(bool stream) {
    ChatResponse r("id", "model", 0, stream);
    rejects([&]{ r.text("early"); });
    rejects([&]{ r.finish(); });
    r.start();
    rejects([&]{ r.start(); });
    rejects([&]{ r.text("\xf0\x80\x80\x80"); });
    rejects([&]{ r.arguments(0, "{}"); });
    rejects([&]{ r.tool("", "fn"); });
    r.tool("call", "fn");
    rejects([&]{ r.tool("call", "fn"); });
    rejects([&]{ r.text("late"); });
    rejects([&]{ r.arguments(1, "{}"); });
    r.arguments(0, "{");
    rejects([&]{ r.finish(); });
    r.cancel();
    rejects([&]{ r.finish(); });
    rejects([&]{ r.arguments(0, "}"); });

    ChatResponse next("new", "model", 1, stream);
    auto bytes = next.start();
    bytes += next.text("🙂");
    bytes += next.finish();
    check(bytes.find("call") == bytes.npos && bytes.find("🙂") != bytes.npos);
    check(bytes.find(R"("finish_reason":"stop")") != bytes.npos);
    check(bytes.ends_with("data: [DONE]\n\n") == stream);

    ChatResponse short_call("short", "model", 2, stream);
    short_call.start();
    short_call.tool("fn1", "fn");
    short_call.arguments(0, "[");
    check(short_call.finish(true).find(R"("finish_reason":"length")") != std::string::npos);

    // The second call must also be valid when played back in the next turn.
    for (auto args : {R"({"x":1,"x":2})", R"({"items":[{"x":1,"\u0078":2}]})"}) {
        ChatResponse ambiguous("dup", "model", 3, stream);
        ambiguous.start();
        ambiguous.tool("fn1", "fn");
        ambiguous.arguments(0, R"({"x":1})");
        ambiguous.tool("fn2", "fn");
        ambiguous.arguments(1, args);
        rejects([&]{ ambiguous.finish(); });
        ambiguous.cancel();
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        std::string_view mode(argv[1]);
        if (mode != "--json" && mode != "--sse") return 2;
        std::cout << fixture(mode == "--sse");
        return 0;
    }
    reassemble();
    boundaries(true);
    boundaries(false);
    ChatResponse only("id", "model", 1, false);
    only.start();
    only.tool("call", "fn");
    only.arguments(0, "{}");
    check(only.finish().find(R"("content":null)") != std::string::npos);
}
