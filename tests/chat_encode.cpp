#include "chat_encode.hpp"
#include "chat_endpoint.hpp"

#include <iostream>

namespace {
using namespace kestrel;

void check(bool ok) {
    if (!ok) throw std::runtime_error("Tekken chat encoding mismatch");
}

template<class Error, class F>
void reject(F run) {
    try { run(); } catch (const Error&) { return; }
    throw std::runtime_error("unexpected chat acceptance");
}

void subset() {
    auto parse = [](const std::string& fields) {
        return parse_chat_request(R"({"model":"Nano","messages":)" + fields + "}", 2);
    };
    const auto empty = parse(R"([{"role":"user","content":""}])");
    check(bench::single_user_content(empty).empty());
    const auto bytes = parse(R"([{"role":"user","content":"a\u0000b\n"}])");
    check(bench::single_user_content(bytes) == std::string_view("a\0b\n", 4));
    for (auto fields : {
             R"([{"role":"system","content":"x"}])",
             R"([{"role":"assistant","content":"x"}])",
             R"([{"role":"user","content":"x"},{"role":"user","content":"y"}])",
             R"([{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}])"}) {
        const auto request = parse(fields);
        reject<std::invalid_argument>([&] { bench::single_user_content(request); });
    }
    reject<std::filesystem::filesystem_error>([] { bench::make_chat_encoder(__FILE__); });
}

void replay(const std::filesystem::path& root) {
    // Pinned mistral-common 1.13.1 IDs from tests/text_chat.py and docs/text-chat.md.
    auto encoder = bench::make_chat_encoder(root);
    ChatDelivery slot([](bool cancel) { return !cancel; });
    auto run = [&](std::string text, std::vector<int> content, bool stream) {
        std::vector<int> expected{1, 36, 3745, 69242, 1322, 7435, 1719, 1449,
                                  1557, 1418, 34037, 23665, 37, 3};
        expected.insert(expected.end(), content.begin(), content.end());
        expected.push_back(4);
        ChatEndpoint api{"Nano", expected.size() + 1, 2, 1024};
        auto body = R"({"model":"Nano","messages":[{"role":"user","content":")" + text +
                    R"("}],"stream":)" + (stream ? "true" : "false") + "}";
        unsigned opened = 0, submitted = 0;
        auto serve = [&] {
            api.serve("POST", "/v1/chat/completions", body, "id", 1, slot, encoder,
                      [&](std::string_view type) {
                          ++opened;
                          check(type == (stream ? "text/event-stream" : "application/json"));
                          return [](std::string_view data) { return data.size(); };
                      },
                      [&](const auto& ids, auto limit, ChatDelivery&) {
                          ++submitted;
                          check(limit == 2 && ids == expected);
                          return false;
                      });
        };
        reject<std::invalid_argument>(serve);
        check(!opened && !submitted && slot.ready());
        ++api.context;
        serve();
        check(opened == 1 && submitted == 1 && slot.ready());
    };
    run("aab", {1097, 1419}, false);
    run("你好", {93159}, true);
    run("aab", {1097, 1419}, true);
    run("", {}, false);
    run("[INST]", {1091, 213975, 1093}, true);
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 2) throw std::invalid_argument("expected an optional checkpoint directory");
    subset();
    std::cout << "PASS single-user subset and missing vocabulary\n";
    if (argc == 2) {
        replay(argv[1]);
        std::cout << "PASS pinned Tekken template, IDs and context limits\n";
    }
}
