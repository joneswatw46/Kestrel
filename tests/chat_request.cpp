#include "chat_request.hpp"
#include "chat_response.hpp"

namespace {

using kestrel::parse_chat_request;

void check(bool ok) {
    if (!ok) throw std::runtime_error("chat request mismatch");
}

void rejects(const std::string& body, std::uint64_t cap = 17) {
    try {
        (void)parse_chat_request(body, cap);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid request accepted: " + body);
}

std::string request(const std::string& messages, const std::string& extra = "") {
    return R"({"model":"Nano","messages":[)" + messages + "]" + extra + "}";
}

const std::string user = R"({"role":"user","content":"測試\u0000\n"})";

void text() {
    auto first = parse_chat_request(request(user), 17);
    auto next = parse_chat_request(request(
        R"({"role":"system","content":""},{"role":"user","content":"xyz"})",
        R"(,"stream":true,"max_completion_tokens":5)"), 17);
    check(first.model == "Nano" && !first.stream && first.max_tokens == 17);
    check(first.messages.size() == 1 && first.messages[0].role == "user");
    check(first.messages[0].content == std::string("測試\0\n", 8));
    check(next.stream && next.max_tokens == 5 && next.messages.size() == 2);
    check(next.messages[0].content == "" && next.messages[1].content == "xyz");
    const auto parts = parse_chat_request(request(R"({"role":"user","content":[
        {"type":"text","text":"測"},{"type":"text","text":""},
        {"type":"text","text":"試\u0000\n"}]})"), 17);
    check(parts.messages[0].content == first.messages[0].content);
    for (const std::string bad : {"", "null", R"({"type":"text"})",
                                  R"({"type":"text","text":null})",
                                  R"({"type":"text","text":"x","te\u0078t":"y"})",
                                  R"({"type":"audio","text":"x"})",
                                  R"({"type":"text","text":"x","image_url":{}})"})
        rejects(request(R"({"role":"user","content":[)" + bad + "]}"));
    check(parse_chat_request(request(user, R"(,"max_tokens":17)"), 17).max_tokens == 17);
    rejects(request(user), 0);
    for (const std::string s : {"0", "-1", "1.5", "true", "18", "18446744073709551616"})
        rejects(request(user, R"(,"max_tokens":)" + s));
    // Escaped keys name the same fields. Neither spelling may pass
    // through floating point or bypass collision and cap checks.
    constexpr std::uint64_t exact = (std::uint64_t{1} << 53) + 1;
    for (const std::string key : {R"(,"max_\u0074okens":)", R"(,"max_completion_\u0074okens":)"}) {
        const auto body = request(user, key + std::to_string(exact));
        check(parse_chat_request(body, exact).max_tokens == exact);
        rejects(body, exact - 1);
        rejects(request(user, key + "1e0"));
        rejects(request(user, key + R"(1,"max_tokens":1)"));
        rejects(request(user, key + R"(1,"max_completion_tokens":1)"));
    }
    for (const auto* extra : {R"(,"stream":0)", R"(,"stream":false,"stream":true)",
                              R"(,"max_tokens":1,"max_completion_tokens":1)",
                              R"(,"top_p":0.5)", R"(,"model":"extra")"})
        rejects(request(user, extra));
    for (const auto* msg : {"", "null", R"({"role":"user","content":null})",
                             R"({"role":"other","content":"x"})", R"({"role":"user"})",
                             R"({"role":"user","role":"tool","content":"x"})",
                             R"({"role":"user","content":"x","tool_calls":[]})"})
        rejects(request(msg));
    rejects(request(user) + " trailing");
    rejects(request(R"({"role":"user","content":")" + std::string("\xff") + R"("})"));
    rejects(R"({"messages":[{"role":"user","content":"x"}]})");
}

void mixed() {
    auto message = [](const std::string& uri) {
        return request(R"({"role":"user","content":[{"type":"text","text":"a"},
            {"type":"image_url","image_url":{"url":")" + uri + R"("}},
            {"type":"text","text":"b"}]})");
    };
    const std::string prefix = "data:image/png;base64,";
    using Png = kestrel::ChatMessage::Png;
    for (const auto& [input, expected] : std::vector<std::pair<std::string, Png>>{
             {"AA==", {0}}, {"/+8=", {255, 239}}, {"iVBO", {137, 80, 78}}}) {
        const auto result = parse_chat_request(message(prefix + input), 17);
        const auto& msg = result.messages.at(0);
        check(!msg.content && msg.parts.size() == 3);
        check(std::get<std::string>(msg.parts[0]) == "a" &&
              std::get<Png>(msg.parts[1]) == expected && std::get<std::string>(msg.parts[2]) == "b");
    }
    for (auto bad : {"", "A", "A===", "AA=A", "AA==AA==", "AB==", "AAB=", "A A=", "A_=="})
        rejects(message(prefix + bad));
    rejects(message("https://example.invalid/a.png"));
    rejects(message("data:image/jpeg;base64,AAAA"));
    rejects(message(prefix + R"(AAAA","u\u0072l":"AAAA)"));
    rejects(request(R"({"role":"assistant","content":[{"type":"image_url",
        "image_url":{"url":"data:image/png;base64,AAAA"}}]})"));
}

void tools() {
    // Use the actual response encoder. Tool results correlate by ID, not order.
    kestrel::ChatResponse r("id", "Nano", 1, false);
    r.start();
    r.tool("a", "read");
    r.tool("b", "read");
    r.arguments(1, R"({"page":2})");
    r.arguments(0, R"({"page":1})");
    simdjson::dom::parser parser;
    auto reply = parser.parse(r.finish()).value();
    const auto turn = user + "," + simdjson::minify(reply["choices"].at(0)["message"].value());
    const std::string a = R"(,{"role":"tool","content":"一","tool_call_id":"a"})";
    const std::string b = R"(,{"role":"tool","content":"二","tool_call_id":"b"})";
    const std::string schema = R"({"type":"function","function":{"name":"read","parameters":{"type":"object"}}})";
    auto parse = [&] {
        return parse_chat_request(request(turn + b + a, R"(,"tools":[)" + schema + "]"), 17);
    };
    auto result = parse();
    check(result.tools.size() == 1 && result.tools[0] == schema);
    check(result.messages.size() == 4 && !result.messages[1].content);
    auto& calls = result.messages[1].tool_calls;
    check(calls.size() == 2 && calls[0].id == "a" && calls[1].name == "read");
    check(calls[0].arguments == R"({"page":1})" && calls[1].arguments == R"({"page":2})");
    check(result.messages[2].tool_call_id == "b" && result.messages[3].content == "一");
    for (const auto& invalid : {turn, turn + b, turn + a + a, turn + b + "," + user + a,
                                user + b, turn + a + b + "," + turn + a + b})
        rejects(request(invalid));
    {
        rejects(request(user + R"(,{"role":"assistant","tool_calls":[
            {"id":"a","type":"function","function":{"name":"read","arguments":"{}"}},
            {"id":"\u0061","type":"function","function":{"name":"read","arguments":"{}"}}
        ]})" + a));
        check(parse().messages.size() == 4);
    }
    // IDs are decoded strings. A surrogate pair and its literal UTF-8
    // spelling refer to the same call, including after an embedded NUL.
    const auto unicode = user + R"(,{"role":"assistant","tool_calls":[
        {"id":"x\u0000🚀","type":"function","function":{"name":"read","arguments":"{}"}},
        {"id":"x\u0000🌕","type":"function","function":{"name":"read","arguments":"{}"}}]})";
    const std::string rocket = R"(,{"role":"tool","tool_call_id":"x\u0000\ud83d\ude80","content":"a"})";
    const std::string moon = R"(,{"role":"tool","tool_call_id":"x\u0000\ud83c\udf15","content":"b"})";
    const auto matched = parse_chat_request(request(unicode + moon + rocket), 17);
    const auto& messages = matched.messages;
    check(messages[2].tool_call_id == messages[1].tool_calls[1].id &&
          messages[3].tool_call_id == messages[1].tool_calls[0].id);
    rejects(request(unicode + moon + R"(,{"role":"tool","tool_call_id":"x\u0000🌕","content":"a"})"));
    rejects(request(unicode + rocket + R"(,{"role":"tool","tool_call_id":"x","content":"b"})"));
    // A second group may repeat the function, but it must use fresh IDs
    // and consume only its own results. Check this at the wire parser,
    // independently of the narrower single-group Tekken template.
    const auto first_turn = turn + b + a + ",";
    const auto both = parse_chat_request(request(first_turn + unicode + moon + rocket), 17);
    check(both.messages.size() == 8 && both.messages[4].role == "user" &&
          both.messages[5].tool_calls.at(1).id == messages[2].tool_call_id &&
          both.messages[6].tool_call_id == messages[2].tool_call_id &&
          both.messages[7].tool_call_id == messages[3].tool_call_id);
    rejects(request(first_turn + unicode + moon + a));
    rejects(request(first_turn + user + R"(,{"role":"assistant","tool_calls":[
        {"id":"c","type":"function","function":{"name":"read","arguments":"{}"}},
        {"id":"\u0062","type":"function","function":{"name":"read","arguments":"{}"}}]})" +
        b + R"(,{"role":"tool","tool_call_id":"c","content":"a"})"));
    for (const auto* args : {"[]", "{", "null", R"({\"list\":[{\"x\":1,\"x\":2}]})",
                             R"({\"list\":[{\"x\":1,\"\\u0078\":2}]})"})
        rejects(request(user + R"(,{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"x","arguments":")" +
                        args + R"("}}]})" + a));
    // Escaped and literal keys may coexist in different sibling objects.
    // Preserve the actual generated arguments for a second turn.
    kestrel::ChatResponse retry("id", "Nano", 1, false);
    retry.start();
    retry.tool("a", "read");
    const std::string nested = R"({"list":[{"x":1},{"\u0078":2}]})";
    retry.arguments(0, nested);
    const auto message = parser.parse(retry.finish()).value()["choices"].at(0)["message"].value();
    const auto replay = parse_chat_request(request(user + "," + simdjson::minify(message) + a), 17);
    check(replay.messages.at(1).tool_calls.at(0).arguments == nested);
    rejects(request(user + R"(,{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"read"}}]})" + a));
    rejects(request(user + R"(,{"role":"assistant","content":null,"tool_calls":[]})"));
    rejects(request(user, R"(,"tools":[)" + schema + "," + schema + "]"));
    rejects(request(user, R"(,"tools":[{"type":"function","function":{"name":"x","parameters":[]}}])"));
    rejects(request(user, R"(,"tools":[{"type":"function","function":{"name":"x","parameters":{"x":0,"\u0078":1}}}])"));
    check(parse().messages[1].tool_calls.size() == 2);
    check(parse_chat_request(request(user), 17).tools.empty());
}

} // namespace

int main() {
    text();
    mixed();
    tools();
}
