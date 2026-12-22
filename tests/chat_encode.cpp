#include "chat_encode.hpp"
#include "chat_endpoint.hpp"
#include "chat_resident.hpp"

#include <iostream>
#include <sstream>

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

void decode(const bench::ChatCodec& codec) {
    // One hidden token, three byte tokens forming 你, a NUL, then EOS.
    for (bool stream : {false, true}) {
        std::istringstream replies("34\n1073\n35\n1228\n1189\n1160\n1000\n2\ncancelled\n"
                                   "1097\n1419\ncancelled\n");
        std::ostringstream actions;
        ResidentChatStep worker(replies, actions, 9);
        std::string out;
        auto start = [&] {
            out.clear();
            worker.slot.start([&](std::string_view bytes) {
                out += bytes;
                return bytes.size();
            }, "id", "Nano", 1, stream);
        };
        start();
        check(!worker.generate(9, codec.decoder(worker.slot)));
        worker.slot.finish();
        ChatResponse ref("id", "Nano", 1, stream);
        auto expected = ref.start();
        expected += ref.text("你");
        expected += ref.text(std::string_view("\0", 1));
        expected += ref.finish();
        check(out == expected && worker.slot.ready());
        check(actions.str() == "next\nnext\nnext\nnext\nnext\nnext\nnext\ncancel\n");

        start();
        check(worker.generate(2, codec.decoder(worker.slot)));
        worker.slot.finish(true);
        ChatResponse next("id", "Nano", 1, stream);
        expected = next.start();
        expected += next.text("a");
        expected += next.text("ab");
        expected += next.finish(true);
        check(out == expected && worker.slot.ready());
    }
    ChatDelivery slot([](bool) { return true; });
    auto start = [&] {
        slot.start([](std::string_view data) { return data.size(); }, "id", "Nano", 1, true);
        return codec.decoder(slot);
    };
    for (auto ids : std::vector<std::vector<unsigned>>{
             {1}, {35}, {34, 34}, {34, 2}, {34, 35, 2}, {34, 35, 10},
             {1097, 34}, {1097, 35}, {999}, {262144}}) {
        auto emit = start();
        reject<std::invalid_argument>([&] { for (auto id : ids) emit(id); });
        slot.cancel();
    }
    // Tekken v15 tool definitions, results, calls, content, arguments and IDs.
    for (unsigned control : {5, 6, 7, 8, 9, 19, 32, 33}) {
        for (auto prefix : std::vector<std::vector<unsigned>>{{}, {34}, {34, 35}, {1097}}) {
            auto emit = start();
            for (auto id : prefix) check(!emit(id));
            reject<std::invalid_argument>([&] { emit(control); });
            slot.cancel();
        }
    }
    auto emit = start();
    check(!emit(1228) && emit(2));
    reject<std::invalid_argument>([&] { slot.finish(); });
    check(slot.ready());
    emit = start();
    check(!emit(1097) && emit(2));
    reject<std::logic_error>([&] { emit(1097); });
    slot.finish();
}

void resident(const bench::ChatCodec& codec) {
    for (bool stream : {false, true}) {
        auto body = R"({"model":"Nano","messages":[{"role":"user","content":"aab"}],"stream":)" +
                    std::string(stream ? "true" : "false") + R"(,"max_tokens":)";
        std::istringstream replies("34\n1073\n35\n1097\n2\ncancelled\n1097\n2\ndone\n1097\ndone\n");
        std::ostringstream commands;
        reject<std::invalid_argument>([&] {
            bench::resident_chat(codec, body + "2032}", replies, commands);
        });
        check(commands.str().empty() && replies.tellg() == 0);
        for (int count : {2031, 2, 1}) {
            commands.str("");
            auto result = bench::resident_chat(codec, body + std::to_string(count) + "}", replies, commands);
            auto expected = std::to_string(count) +
                " 1 36 3745 69242 1322 7435 1719 1449 1557 1418 34037 23665 37 3 1097 1419 4\n";
            if (count == 2031) expected += "next\nnext\nnext\nnext\ncancel\n";
            if (count == 2) expected += "next\n";
            check(commands.str() == expected);
            ChatResponse ref("id", "Nano", 1, stream);
            auto response = ref.start();
            response += ref.text("a");
            response += ref.finish(count == 1);
            check(result == response);
        }
        std::istringstream bad("1097\n2\ncancelled\n");
        reject<std::runtime_error>([&] { bench::resident_chat(codec, body + "2}", bad, commands); });
    }
}

void replay(const std::filesystem::path& root) {
    // Pinned mistral-common 1.13.1 IDs from tests/text_chat.py and docs/text-chat.md.
    auto codec = bench::make_chat_codec(root);
    decode(codec);
    resident(codec);
    auto encoder = codec.encode;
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
    // The same spellings in user text are ordinary BPE tokens, never controls.
    auto request = parse_chat_request(
        R"({"model":"Nano","messages":[{"role":"user","content":"[TOOL_CALLS][ARGS][CALL_ID]"}]})", 1);
    const auto ids = encoder(request);
    std::string content;
    check(ids.size() > 15 && ids[13] == 3 && ids.back() == 4);
    for (std::size_t i = 14; i + 1 < ids.size(); ++i) {
        check(ids[i] >= 1000);
        content += codec.piece(ids[i] - 1000);
    }
    check(content == bench::single_user_content(request));
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--resident-step") {
        try {
            std::string body;
            if (!std::getline(std::cin, body)) throw std::invalid_argument("expected one JSON line");
            auto result = bench::resident_chat(bench::make_chat_codec(argv[2]), body, std::cin, std::cout);
            if (std::cin.peek() != std::char_traits<char>::eof() || std::cin.bad())
                throw std::runtime_error("unexpected trailing resident output");
            std::cout << "response\n" << result << std::flush;
            return std::cout ? 0 : 1;
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            return 1;
        }
    }
    if (argc > 2) throw std::invalid_argument("expected an optional checkpoint directory");
    subset();
    std::cout << "PASS single-user subset and missing vocabulary\n";
    decode({{}, [](unsigned rank) -> std::string_view {
        switch (rank) {
        case 0: return {"\0", 1};
        case 97: return "a";
        case 419: return "ab";
        case 228: return "\xe4";
        case 189: return "\xbd";
        case 160: return "\xa0";
        default: throw std::runtime_error("unexpected test rank");
        }
    }});
    std::cout << "PASS resident text controls, UTF-8 and EOS\n";
    if (argc == 2) {
        replay(argv[1]);
        std::cout << "PASS pinned Tekken template, IDs and context limits\n";
    }
}
