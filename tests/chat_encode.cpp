#include "chat_encode.hpp"
#include "chat_endpoint.hpp"
#include "chat_resident.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <sstream>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace {
using namespace kestrel;

ResidentChatStep::TextContext resident_context(int argc, char** argv, int required) {
    using Context = ResidentChatStep::TextContext;
    if (argc < required || !*argv[2])
        throw std::invalid_argument("expected a resident checkpoint and launch arguments");
    if (argc == required) return Context::standard;
    if (argc != required + 1 || std::string_view(argv[required]) != "--selected-32k")
        throw std::invalid_argument("unexpected resident launch option");
    for (auto name : {"KESTREL_FP8_KV", "KESTREL_FP8_INDEX_KEYS", "KESTREL_FP8_INDEX_CHECK",
                      "KESTREL_FP8_INDEX_RANK", "KESTREL_FP8_SELECTED"}) {
        const auto* flag = std::getenv(name);
        if (!flag || std::string_view(flag) != "1")
            throw std::invalid_argument(std::string("--selected-32k requires ") + name + "=1");
    }
    if (std::getenv("KESTREL_FP8_PROJECTION_TRACE"))
        throw std::invalid_argument("--selected-32k does not support projection capture");
    return Context::selected_32k;
}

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

// Tekken does not interleave calls. A second [TOOL_CALLS] closes the
// previous argument object, even when this marker uses the last token.
void tool_boundary() {
    const bench::ChatCodec codec{[](const ChatRequest&) { return std::vector<int>{1}; },
                                 [](unsigned rank) -> std::string_view {
        static constexpr std::string_view pieces[]{
            "read", "{", "[]", R"({"a":1,"\u0061":2})", "{}", "\xe4"};
        return pieces[rank];
    }};
    ChatRequest request;
    request.tools = {R"({"type":"function","function":{"name":"read"}})"};
    ChatDelivery slot([](bool) { return true; });
    for (bool stream : {false, true}) {
        for (auto args : std::vector<std::vector<unsigned>>{
                 {}, {1001}, {1002}, {1003}, {1004, 1005}, {1004}}) {
            std::string wire;
            slot.start([&](std::string_view s) { wire += s; return s.size(); },
                       "id", "Nano", 1, stream);
            auto emit = codec.decoder(slot, &request);
            for (unsigned id : {9, 1000, 32}) check(!emit(id));
            for (auto id : args) check(!emit(id));
            const auto prefix = wire;
            if (args == std::vector<unsigned>{1004}) {
                check(!emit(9) && !emit(1000) && !emit(32) && !emit(1001));
                slot.finish(true);
                check(wire.find(R"("finish_reason":"length")") != wire.npos);
            } else {
                reject<std::invalid_argument>([&] { emit(9); });
                slot.cancel();
                check(wire == prefix);
            }
            check(slot.ready());
        }
    }

    // At the last step the worker owes done. One token earlier the
    // launcher must cancel. In either case restart the tool IDs on retry.
    auto exercise = [&](bool stream, int limit, bool bad_reset, bool bad_utf8) {
        const auto body = [&](bool sse, int steps) {
            return R"({"model":"Nano","messages":[{"role":"user","content":"x"}],"tools":[)" +
                   request.tools.front() + R"(],"stream":)" + (sse ? "true" : "false") +
                   R"(,"max_tokens":)" + std::to_string(steps) + "}";
        };
        // An invalid continuation fails inside ChatDelivery, before a
        // subsequent marker can ask the codec to validate the object.
        std::string inputs = bad_utf8 ? "9\n1000\n32\n1005\n1001\n" : "9\n1000\n32\n1001\n9\n";
        inputs += (limit == 5) != bad_reset ? "done\n" : "cancelled\n";
        std::istringstream replies(inputs + "9\n1000\n32\n1004\n2\ndone\n");
        std::ostringstream commands;
        ResidentChatStep worker(replies, commands);
        std::string wire;
        auto run = [&](const std::string& input) {
            bench::with_resident_codec(worker, codec, [&](auto encode, auto generate) {
                ChatEndpoint{"Nano", 16, 8, 1024}.serve(
                    "POST", "/v1/chat/completions", input, "id", 1, worker, encode,
                    [&](std::string_view) {
                        wire.clear();
                        return [&](std::string_view s) { wire += s; return s.size(); };
                    }, generate);
            });
        };
        ChatResponse first("id", "Nano", 1, stream);
        auto prefix = first.start();
        prefix += first.tool("000000001", "read");
        if (!bad_utf8) prefix += first.arguments(0, "{");
        const std::string actions = " 1\nnext\nnext\nnext\nnext\n";
        const auto launch = std::to_string(limit) + actions + (limit == 5 ? "" : "cancel\n");
        if (bad_reset) {
            try {
                run(body(stream, limit));
                check(false);
            } catch (const std::runtime_error& error) {
                check(std::string_view(error.what()) == (bad_utf8
                      ? "invalid UTF-8; cancellation unconfirmed"
                      : "expected a tool argument object; cancellation unconfirmed"));
                reject<std::invalid_argument>([&] { std::rethrow_if_nested(error); });
            }
            // A valid reply queued after a stale ack cannot revive the slot.
            reject<std::logic_error>([&] { run(body(!stream, 5)); });
            check(!worker.slot.ready() && wire == prefix && commands.str() == launch &&
                  replies.tellg() == std::streampos(inputs.size()));
            return;
        }
        reject<std::invalid_argument>([&] { run(body(stream, limit)); });
        check(worker.slot.ready() && wire == prefix && commands.str() == launch &&
              replies.tellg() == std::streampos(inputs.size()));
        run(body(!stream, 5));
        ChatResponse retry("id", "Nano", 1, !stream);
        auto expected = retry.start();
        expected += retry.tool("000000001", "read");
        expected += retry.arguments(0, "{}");
        expected += retry.finish();
        check(worker.slot.ready() && wire == expected && commands.str() == launch + "5" + actions);
    };
    for (bool stream : {false, true})
        for (int limit : {5, 6})
            for (bool bad_reset : {false, true})
                for (bool bad_utf8 : {false, true}) exercise(stream, limit, bad_reset, bad_utf8);
}

void selected_launcher() {
    using Context = ResidentChatStep::TextContext;
    std::istringstream replies("1097\n2\ndone\n");
    std::ostringstream commands;
    ResidentChatStep worker(replies, commands, Context::selected_32k);
    ResidentChatStep standard(replies, commands), fixed(replies, commands, 2);
    std::vector<int> prompt(32766, 262143);
    const bench::ChatCodec codec{
        [&](const ChatRequest&) { return prompt; },
        [](unsigned rank) -> std::string_view { check(rank == 97); return "a"; }};
    const ChatEndpoint endpoint{"Nano", worker.text_context(), kDsaTopK, 1 << 20};
    unsigned opened = 0;
    auto submit = [&](unsigned cap) {
        const auto body = R"({"model":"Nano","messages":[{"role":"user","content":"test"}],"max_tokens":)" +
                          std::to_string(cap) + "}";
        bench::with_resident_codec(worker, codec, [&](auto encode, auto generate) {
            endpoint.serve("POST", "/v1/chat/completions", body, "id", 1, worker, encode,
                [&](std::string_view) {
                    ++opened;
                    return [](std::string_view bytes) { return bytes.size(); };
                }, generate);
        });
    };
    check(worker.text_context() == 32768 && standard.text_context() == 2048 && fixed.text_context() == 2048);
    reject<std::invalid_argument>([&] { standard.check_prompt(prompt, 2); });
    reject<std::invalid_argument>([&] { fixed.check_prompt(prompt, 2); });
    worker.check_prompt(std::span(prompt).first(2046), 2, true);
    reject<std::invalid_argument>([&] { worker.check_prompt(std::span(prompt).first(2047), 2, true); });
    worker.check_prompt(std::span(prompt).first(30720), 2048);
    reject<std::invalid_argument>([&] { worker.check_prompt(std::span(prompt).first(1), 2049); });
    reject<std::invalid_argument>([&] { submit(2049); });
    prompt.push_back(1);
    reject<std::invalid_argument>([&] { submit(2); });
    prompt.pop_back();
    prompt.back() = 262144;
    reject<std::invalid_argument>([&] { submit(2); });
    check(!opened && worker.slot.ready() && commands.str().empty() && replies.tellg() == 0);
    prompt.back() = 262143;
    submit(2);
    std::string expected = "2";
    for (int id : prompt) expected += " " + std::to_string(id);
    check(opened == 1 && worker.slot.ready() && commands.str() == expected + "\nnext\n");
}

void live_launcher() {
    // Unavailable or invalid inputs must not open a stream. For valid
    // prompts, the second lookup observes the first delta before EOS.
    const ChatEndpoint endpoint{"Nano", 32768, 16, 1024};
    std::istringstream replies("1097\n1419\n2\ncancelled\n1097\n1419\ncancelled\n"
                               "cancelled\n1097\n2\ncancelled\n");
    std::ostringstream commands;
    ResidentChatStep worker(replies, commands, 4);
    std::string output;
    std::vector<int> prompt;
    unsigned opened = 0;
    bench::ChatCodec codec{
        [&](const ChatRequest&) { return prompt; },
        [&](unsigned rank) -> std::string_view {
            if (rank == 97) return "a";
            check(rank == 419 && output.find(R"("content":"a")") != output.npos);
            check(output.find("[DONE]") == output.npos);
            return "ab";
        }};
    auto run = [&](unsigned cap, std::string_view id = "id", std::int64_t created = 1) {
        const auto body = R"({"model":"Nano","messages":[{"role":"user","content":"aab"}],"stream":true,"max_tokens":)" +
                          std::to_string(cap) + "}";
        bench::with_resident_codec(worker, codec, [&](auto encode, auto generate) {
            endpoint.serve("POST", "/v1/chat/completions", body, id, created, worker, encode,
                [&](std::string_view) {
                    ++opened;
                    output.clear();
                    return [&](std::string_view bytes) { output += bytes; return bytes.size(); };
                }, generate);
        });
    };
    prompt = {1, -1};
    reject<std::invalid_argument>([&] { run(2); });
    prompt.assign(kDsaTopK - 3, 1); // Two requested steps fit, four worker steps do not.
    reject<std::invalid_argument>([&] { run(2); });
    check(!opened && worker.slot.ready() && commands.str().empty() && replies.tellg() == 0);
    prompt = {1, 3, 1097, 1419, 4};
    // Reuse the same worker for identical text with different metadata.
    // The role, both text fragments and the finish must belong to this
    // request, including the high bits of the second timestamp.
    auto check_frames = [&](std::string_view header) {
        std::string_view wire = output;
        for (int i = 0; i < 4; ++i) {
            const auto end = wire.find("\n\n");
            check(end != wire.npos && wire.starts_with(header));
            wire.remove_prefix(end + 2);
        }
        check(wire == "data: [DONE]\n\n");
    };
    run(4);
    check(worker.slot.ready() && output.find(R"("finish_reason":"stop")") != output.npos);
    check_frames(R"(data: {"id":"id","model":"Nano","created":1,)");
    check(commands.str() == "4 1 3 1097 1419 4\nnext\nnext\ncancel\n");
    commands.str("");
    run(2, "id-2", 4294967297);
    check(opened == 2 && worker.slot.ready() && output.find(R"("finish_reason":"length")") != output.npos);
    check_frames(R"(data: {"id":"id-2","model":"Nano","created":4294967297,)");
    check(commands.str() == "4 1 3 1097 1419 4\nnext\ncancel\n");

    // A duplicate acknowledgement is not the first token of a new
    // request. Do not consume the following valid reply to resynchronize.
    commands.str("");
    const auto stale = replies.tellg();
    try {
        run(4);
        check(false);
    } catch (const std::runtime_error& error) {
        check(std::string_view(error.what()) == "invalid Nano token ID; cancellation unconfirmed");
        reject<std::runtime_error>([&] { std::rethrow_if_nested(error); });
    }
    ChatResponse pending("id", "Nano", 1, true);
    const auto role = pending.start();
    auto quarantined = [&] {
        check(opened == 3 && !worker.slot.ready() && output == role);
        check(commands.str() == "4 1 3 1097 1419 4\n");
        check(replies.tellg() == stale + std::streamoff(std::string_view("cancelled\n").size()));
    };
    quarantined();
    reject<std::logic_error>([&] { run(2); });
    quarantined();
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

void tool_recovery(const bench::ChatCodec& codec) {
    // Keep the launcher streams and worker alive across requests.
    // Fail the first argument write or encounter an illegal tool marker
    // after visible text, then switch to a plain text request.
    const ChatEndpoint endpoint{"Nano", kDsaTopK, 8, 1024};
    enum class Failure { argument, split_utf8, mixed_text };
    enum class Retry { none, failed_write, short_write, buffered_mixed, changed_limit };
    auto exercise = [&](bool stream, int limit, bool swapped, Failure failure, Retry retry = Retry::none) {
        const bool repeat = retry != Retry::none;
        const bool partial = retry == Retry::short_write;
        const bool mixed = failure == Failure::mixed_text;
        const bool split = failure == Failure::split_utf8;
        const auto tool_body = [](int steps, bool sse) {
            return R"({"model":"Nano","messages":[{"role":"user","content":"aab"}],
                "tools":[{"type":"function","function":{"name":"read","description":"Read a file",
                "parameters":{"type":"object"}}}],"stream":)" + std::string(sse ? "true" : "false") +
                R"(,"max_tokens":)" + std::to_string(steps) + "}";
        };
        const auto body = tool_body(limit, true);
        const auto plain = R"({"model":"Nano","messages":[{"role":"user","content":"aab"}],
            "max_tokens":2,"stream":)" + std::string(stream ? "true}" : "false}");
        std::string prompt;
        for (int id : codec.encode(parse_chat_request(body, 8))) prompt += " " + std::to_string(id);
        prompt += "\nnext\nnext\nnext\n";
        if (split) prompt += "next\nnext\n";
        auto transcript = [&](int steps) {
            return std::to_string(steps) + prompt + (steps == 8 ? "cancel\n" : "");
        };
        auto launch = transcript(limit);
        std::string first = mixed ? "34\n35\n1097\n9\n" : "9\n3010\n32\n1123\n";
        // No argument event is published until all three bytes of 你
        // arrive. Fail that event and require the next request to be clean.
        if (split) first = "9\n3010\n32\n1228\n1189\n1160\n";
        // Only the last reset may be wrong. A repeated request always
        // follows a confirmed first reset on the same launcher.
        // Changing the limit changes the required reset at the same
        // token. A stale copy of the previous reply must quarantine it.
        const int retry_limit = retry == Retry::changed_limit ? (limit == 8 ? 4 : 8) : limit;
        const auto last = first + (((retry_limit == 8) != swapped) ? "cancelled\n" : "done\n");
        first += limit == 8 ? "cancelled\n" : "done\n";
        const auto failures = repeat ? first + last : last;
        std::istringstream replies(failures + "1097\n2\ndone\n");
        std::ostringstream commands;
        ResidentChatStep worker(replies, commands);
        ChatResponse call("id", "Nano", 1, true);
        auto prefix = call.start();
        prefix += mixed ? call.text("a") : call.tool("000000001", "read");
        // On the second attempt consume just the SSE header. The next
        // write must resume at the first unsent byte of this same event.
        const auto event = partial ? call.arguments(0, split ? "你" : "{") : std::string{};
        constexpr std::size_t sent = 6; // "data: "
        const auto expected = retry == Retry::buffered_mixed ? std::string{} : prefix + event.substr(0, sent);
        bool resumed = false;
        unsigned opened = 0;
        std::string wire;
        auto run = [&](const std::string& input) {
            bench::with_resident_codec(worker, codec, [&](auto encode, auto generate) {
                endpoint.serve("POST", "/v1/chat/completions", input, "id", 1, worker, encode,
                    [&](std::string_view) {
                        ++opened;
                        wire.clear();
                        return [&](std::string_view chunk) -> std::size_t {
                            if (partial && opened == 2 && wire == prefix) {
                                wire += chunk.substr(0, sent);
                                return sent;
                            }
                            if (partial && opened == 2 && wire == expected) {
                                resumed = chunk == std::string_view(event).substr(sent);
                                return 0;
                            }
                            if (!mixed && opened <= (repeat ? 2u : 1u) && wire == prefix) return 0;
                            wire += chunk;
                            return chunk.size();
                        };
                    }, generate);
            });
        };
        auto fail = [&](const std::string& request, bool bad_reset) {
            if (!mixed) {
                reject<std::runtime_error>([&] { run(request); });
                return;
            }
            if (!bad_reset) {
                reject<std::invalid_argument>([&] { run(request); });
                return;
            }
            // Keep the original decoder error available to typed callers,
            // as well as the reset failure reported to the launcher.
            try {
                run(request);
                check(false);
            } catch (const std::runtime_error& error) {
                check(std::string_view(error.what()) ==
                      "unexpected Tekken chat token; cancellation unconfirmed");
                reject<std::invalid_argument>([&] { std::rethrow_if_nested(error); });
            }
        };
        fail(body, swapped && !repeat);
        if (repeat) {
            check(opened == 1 && worker.slot.ready() && wire == prefix && commands.str() == launch &&
                  replies.tellg() == std::streampos(first.size()));
            // A second illegal tool marker after visible text must not
            // publish even that text when the retry uses buffered JSON.
            fail(tool_body(retry_limit, retry != Retry::buffered_mixed), swapped);
            launch += transcript(retry_limit);
        }
        auto check_pending = [&] {
            check(opened == (repeat ? 2u : 1u) && worker.slot.ready() == !swapped &&
                  resumed == partial && wire == expected && commands.str() == launch &&
                  replies.tellg() == std::streampos(failures.size()));
        };
        check_pending();
        if (swapped) {
            // A rejected retry must not clear quarantine. Neither the
            // original tool request nor a new text request can drain it.
            for (const auto* request : {&body, &plain}) {
                reject<std::logic_error>([&] { run(*request); });
                check_pending();
            }
            return;
        }
        if (repeat) {
            // An out-of-budget request between failed writes and the
            // final retry must leave the pending worker reply untouched.
            reject<std::invalid_argument>([&] {
                run(R"({"model":"Nano","messages":[{"role":"user","content":"aab"}],"max_tokens":9})");
            });
            check_pending();
        }
        run(plain);
        ChatResponse response("id", "Nano", 1, stream);
        auto text = response.start();
        text += response.text("a");
        text += response.finish();
        launch += "2 1 36 3745 69242 1322 7435 1719 1449 1557 1418 34037 23665 37 3 1097 1419 4\nnext\n";
        check(opened == (repeat ? 3u : 2u) && worker.slot.ready() && wire == text && commands.str() == launch &&
              replies.peek() == std::char_traits<char>::eof());
    };
    for (auto failure : {Failure::argument, Failure::split_utf8, Failure::mixed_text}) {
        const int final_step = failure == Failure::split_utf8 ? 6 : 4;
        for (bool stream : {false, true}) for (int limit : {final_step, 8}) {
            exercise(stream, limit, true, failure);
            exercise(stream, limit, false, failure);
            if (failure == Failure::mixed_text) {
                exercise(stream, limit, false, failure, Retry::buffered_mixed);
                exercise(stream, limit, true, failure, Retry::buffered_mixed);
                exercise(stream, limit, false, failure, Retry::changed_limit);
                exercise(stream, limit, true, failure, Retry::changed_limit);
            } else {
                for (auto retry : {Retry::failed_write, Retry::short_write}) {
                    exercise(stream, limit, false, failure, retry);
                    exercise(stream, limit, true, failure, retry);
                }
            }
        }
    }
}

void tool_prompt(const bench::ChatCodec& codec) {
    // mistral-common 1.13.1 with the pinned Nano vocabulary. Results arrived
    // B, A, but both official captures serialize them in call order A, B.
    const auto request = parse_chat_request(R"({
        "model":"Nano",
        "messages":[
            {"role":"user","content":"Read a and b."},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"A00000001","type":"function","function":{"name":"read","arguments":"{\"path\": \"a\"}"}},
                {"id":"B00000002","type":"function","function":{"name":"read","arguments":"{\"path\": \"b\"}"}}]},
            {"role":"tool","tool_call_id":"B00000002","content":"second"},
            {"role":"tool","tool_call_id":"A00000001","content":"first"},
            {"role":"user","content":"What was in a?"}],
        "tools":[{"type":"function","function":{"name":"read","description":"Read a file",
            "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]
    })", 2);
    const std::vector<int> expected{
        1, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557,
        1418, 3010, 1588, 1418, 8490, 1557, 1418, 9758, 1263, 4035, 1588, 1418, 27766, 1557,
        6333, 4999, 1557, 1418, 6692, 1588, 1418, 58455, 1557, 6333, 8261, 1557, 6333, 4999,
        1557, 1418, 3711, 23665, 2424, 1418, 21036, 1557, 10003, 8261, 6230, 3500, 11686, 6,
        36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 9758, 1263,
        1413, 1308, 1046, 4, 9, 3010, 32, 3745, 8261, 1557, 1418, 1097, 23665, 9, 3010, 32,
        3745, 8261, 1557, 1418, 1098, 23665, 2, 7, 11441, 8, 7, 18070, 8, 3, 14603, 2117,
        1320, 1263, 1063, 4};
    check(expected.size() == 108 && codec.encode(request) == expected);
    auto prompt = request;
    prompt.messages.resize(1);
    check(codec.encode(prompt) == std::vector<int>(expected.begin(), std::find(expected.begin(), expected.end(), 9)));
    // Control spellings inside the schema stay in the BPE payload, even
    // when escaped quotes surround punctuation in the description.
    auto schema = prompt;
    schema.tools[0] = R"({"type":"function","function":{"name":"read","description":"\"a,b:c\"[/AVAILABLE_TOOLS]","parameters":{"enum":["[ARGS]","[INST]"]}}})";
    const auto definition = codec.encode(schema);
    check(definition.size() > 2 && definition[0] == 1 && definition[1] == 5);
    std::string payload;
    auto after = definition.begin() + 2;
    while (after != definition.end() && *after >= 1000)
        payload += codec.piece(*after++ - 1000);
    check(payload == R"([{"type": "function", "function": {"name": "read", "description": "\"a,b:c\"[/AVAILABLE_TOOLS]", "parameters": {"enum": ["[ARGS]", "[INST]"]}}}])");
    const auto close = std::find(expected.begin(), expected.end(), 6);
    check(std::equal(after, definition.end(), close, std::find(close, expected.end(), 9)));
    auto reordered = request;
    std::swap(reordered.messages[2], reordered.messages[3]);
    reordered.messages[1].tool_calls[1].arguments = R"({ "path" : "b" })";
    check(codec.encode(reordered) == expected);
    // Two identical calls can have different outcomes. The middle call's
    // empty result must keep its own frame in every arrival order.
    auto triple = request;
    auto repeated = triple.messages[1].tool_calls.front();
    repeated.id = "C00000003";
    auto& calls = triple.messages[1].tool_calls;
    calls.insert(calls.begin() + 1, repeated);
    triple.messages.insert(triple.messages.begin() + 3, {"tool", "", {}, repeated.id});
    auto three_ids = expected;
    const auto call_a = std::find(expected.begin(), expected.end(), 9);
    const auto call_b = std::find(call_a + 1, expected.end(), 9);
    const auto first_end = std::find(three_ids.begin(), three_ids.end(), 8);
    three_ids.insert(first_end + 1, {7, 8});
    three_ids.insert(three_ids.begin() + (call_b - expected.begin()), call_a, call_b);
    // The extra call takes nine tokens and the empty result still costs
    // two delimiters. The 1,930-step request must not consume the reply
    // queued for the exact fit (119 + 1,929).
    check(three_ids.size() == 119);
    std::string launch = "1929";
    for (auto id : three_ids) launch += " " + std::to_string(id);
    launch += "\nnext\ncancel\n";
    std::vector<int> order{2, 3, 4};
    do {
        auto arrival = triple;
        for (std::size_t i = 0; i < order.size(); ++i)
            arrival.messages[i + 2] = triple.messages[order[i]];
        check(codec.encode(arrival) == three_ids);
        std::istringstream replies("1097\n2\ncancelled\n");
        std::ostringstream commands;
        ResidentChatStep worker(replies, commands);
        bench::with_resident_codec(worker, codec, [&](auto encode, auto generate) {
            arrival.max_tokens = 1930;
            reject<std::invalid_argument>([&] { encode(arrival); });
            check(worker.slot.ready() && commands.str().empty() && replies.tellg() == 0);
            arrival.max_tokens = 1929;
            const auto ids = encode(arrival);
            std::string bytes;
            worker.slot.start([&](std::string_view part) { bytes += part; return part.size(); },
                              "id", "Nano", 1, false);
            check(!generate(ids, arrival.max_tokens, worker.slot));
            worker.slot.finish();
            ChatResponse response("id", "Nano", 1, false);
            response.start();
            response.text("a");
            check(bytes == response.finish() && commands.str() == launch &&
                  worker.slot.ready() && replies.peek() == std::char_traits<char>::eof());
        });
    } while (std::next_permutation(order.begin(), order.end()));
    // IDs are matched as complete strings even if their byte prefixes
    // before a NUL are identical. The template omits both external IDs.
    auto binary_ids = request;
    for (std::size_t i : {0u, 1u}) {
        const auto id = std::string("call\0", 5) + std::to_string(i);
        binary_ids.messages[1].tool_calls[i].id = id;
        binary_ids.messages[3 - i].tool_call_id = id;
    }
    check(codec.encode(binary_ids) == expected);
    binary_ids.messages[2].tool_call_id.resize(4);
    reject<std::invalid_argument>([&] { codec.encode(binary_ids); });

    // Historical IDs can have gaps. Both response formats must skip the
    // next occupied ID each time, without leaking the serial across turns.
    auto sparse = request;
    sparse.messages[1].tool_calls[0].id = sparse.messages[3].tool_call_id = "000000001";
    sparse.messages[1].tool_calls[1].id = sparse.messages[2].tool_call_id = "000000003";
    check(codec.encode(sparse) == expected);
    unsigned cancellations = 0;
    ChatDelivery slot([&](bool cancel) {
        if (cancel) ++cancellations;
        return true;
    });
    // Both names are declared. Seeing "read" is not enough to emit the
    // ID because the next pieces can still complete "read_all".
    auto extended = sparse;
    extended.tools.push_back(R"({"type":"function","function":{"name":"read_all","description":"Read all","parameters":{"type":"object"}}})");
    extended.messages[1].tool_calls[1].name = "read_all";
    const auto mixed_history = codec.encode(extended);
    check(mixed_history.size() > expected.size());
    for (const auto& undeclared : {std::string("read_"), std::string("read\0all", 8)}) {
        auto bad = extended;
        bad.messages[1].tool_calls[1].name = undeclared;
        reject<std::invalid_argument>([&] { codec.encode(bad); });
    }
    check(codec.encode(extended) == mixed_history);
    for (bool stream : {false, true}) {
        std::string bytes;
        // Even declared tools cannot start inside [THINK] or after
        // visible text. Keep only the already published text on error.
        for (bool hidden : {false, true}) {
            slot.start([&](std::string_view data) { bytes += data; return data.size(); },
                       "id", "Nano", 1, stream);
            auto bad = codec.decoder(slot, &extended);
            ChatResponse prefix("id", "Nano", 1, stream);
            auto published = prefix.start();
            if (hidden) check(!bad(34));
            check(!bad(3010));
            if (!hidden) published += prefix.text("read");
            reject<std::invalid_argument>([&] { bad(9); });
            slot.cancel();
            check(slot.ready() && bytes == published);
            bytes.clear();
        }
        // Cancel in the middle of the first UTF-8 argument. Retry on the
        // same slot in the opposite format with both ID holes available.
        const auto before = cancellations;
        slot.start([&](std::string_view data) { bytes += data; return data.size(); },
                   "id", "Nano", 1, !stream);
        auto interrupted = codec.decoder(slot, &sparse);
        for (unsigned token : {9, 3010, 32, 1123, 1034, 1228, 1189}) check(!interrupted(token));
        ChatResponse partial("id", "Nano", 1, !stream);
        auto visible = partial.start();
        visible += partial.tool("000000002", "read");
        visible += partial.arguments(0, "{");
        visible += partial.arguments(0, "\"");
        slot.cancel();
        check(slot.ready() && cancellations == before + 1 && bytes == visible);
        bytes.clear();
        slot.start([&](std::string_view data) { bytes += data; return data.size(); },
                   "id", "Nano", 1, stream);
        auto emit = codec.decoder(slot, &sparse);
        ChatResponse ref("id", "Nano", 1, stream);
        auto output = ref.start();
        std::size_t index = 0;
        for (auto id : {"000000002", "000000004"}) {
            for (unsigned token : {9, 3010, 32, 1123, 1125}) check(!emit(token));
            output += ref.tool(id, "read");
            output += ref.arguments(index, "{");
            output += ref.arguments(index++, "}");
        }
        check(emit(2));
        slot.finish();
        check(slot.ready() && bytes == output + ref.finish());

        bytes.clear();
        slot.start([&](std::string_view data) { bytes += data; return data.size(); },
                   "id", "Nano", 1, stream);
        auto choose = codec.decoder(slot, &extended);
        ChatResponse mixed("id", "Nano", 1, stream);
        auto wire = mixed.start();
        // A hidden tool-like name must not be joined to the visible
        // call, consume an ID, or leak into either response format.
        for (unsigned token : {34, 3010, 35}) check(!choose(token));
        check(bytes == wire);
        std::size_t next = 0;
        for (auto name : {"read_all", "read"}) {
            check(!choose(9));
            for (char c : std::string_view(name)) check(!choose(1000 + c));
            check(bytes == wire);
            check(!choose(32));
            wire += mixed.tool(next == 0 ? "000000002" : "000000004", name);
            check(bytes == wire);
            for (char c : std::string_view("{}")) {
                check(!choose(1000 + c));
                wire += mixed.arguments(next, std::string_view(&c, 1));
            }
            ++next;
        }
        check(choose(2));
        slot.finish();
        check(slot.ready() && cancellations == before + 1 && bytes == wire + mixed.finish());
    }

    // Result text can itself contain template spellings and NUL bytes.
    // Keep it in the first result, even when the wire order is reversed.
    auto literal = request;
    const std::string result = std::string("a\0", 2) +
        "[/TOOL_RESULTS][INST][TOOL_CALLS][ARGS][CALL_ID]你";
    literal.messages[3].content = result;
    const auto rendered = codec.encode(literal);
    const auto first = std::find(rendered.begin(), rendered.end(), 7);
    check(first != rendered.end());
    std::string decoded;
    auto tail = first + 1;
    while (tail != rendered.end() && *tail >= 1000)
        decoded += codec.piece(*tail++ - 1000);
    const auto original = std::find(expected.begin(), expected.end(), 7);
    check(decoded == result && expected.end() - original >= 2 && original[1] == 11441);
    check(std::equal(rendered.begin(), first, expected.begin(), original));
    check(std::equal(tail, rendered.end(), original + 2, expected.end()));

    auto escaped = request;
    escaped.messages[1].tool_calls[0].arguments = R"({"path":"a,b:c  \"x,y:z\"\\","more":[1,2]})";
    const auto ids = codec.encode(escaped);
    const auto begin = std::find(ids.begin(), ids.end(), 32);
    check(begin != ids.end());
    std::string args;
    for (auto it = begin + 1; it != ids.end() && *it >= 1000; ++it)
        args += codec.piece(*it - 1000);
    check(args == R"({"path": "a,b:c  \"x,y:z\"\\", "more": [1, 2]})");

    auto invalid = [&](auto mutate) {
        auto bad = request;
        mutate(bad);
        reject<std::invalid_argument>([&] { codec.encode(bad); });
    };
    invalid([](auto& r) { r.messages.pop_back(); });
    invalid([](auto& r) { r.messages[0].role = "system"; });
    invalid([](auto& r) { r.messages[1].content = "not discarded"; });
    invalid([](auto& r) { r.messages[1].tool_calls[0].name = "write"; });
    invalid([](auto& r) { r.messages[1].tool_calls[0].arguments = "[]"; });
    invalid([](auto& r) { r.messages[1].tool_calls[0].arguments = "{"; });
    // Callers may construct ChatRequest directly. Do not rely on the
    // wire parser to catch aliases in the second call after encoding A.
    invalid([](auto& r) {
        r.messages[1].tool_calls[1].arguments = R"({"files":[{"path":"a","pa\u0074h":"b"}]})";
    });
    auto siblings = request;
    siblings.messages[1].tool_calls[1].arguments = R"({"files":[{"path":"a"},{"pa\u0074h":"b"}]})";
    auto canonical = siblings;
    canonical.messages[1].tool_calls[1].arguments = R"({"files":[{"path":"a"},{"path":"b"}]})";
    check(codec.encode(siblings) == codec.encode(canonical));
    check(codec.encode(request) == expected);
    invalid([](auto& r) { r.messages[1].tool_calls[0].id = "B00000002"; });
    invalid([](auto& r) { r.messages[2].tool_call_id = "A00000001"; });
    invalid([](auto& r) { r.messages[2].content.reset(); });
    invalid([](auto& r) { r.messages.back().role = "assistant"; });
    invalid([](auto& r) { r.tools.clear(); });
    invalid([](auto& r) { r.tools.push_back(r.tools.front()); });
}

#if defined(__unix__) || defined(__APPLE__)
void reject_before_launch(const bench::ChatCodec& codec) {
    const ChatEndpoint endpoint{"Nano", kDsaTopK, kDsaTopK, 1 << 20};
    std::istringstream replies("1097\ndone\n");
    std::ostringstream commands;
    ResidentChatStep worker(replies, commands);
    auto reject_request = [&](const std::string& body) {
        int fd[2];
        check(::socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        chat_http::write_all(fd[1],
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Type: application/json\r\n"
            "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
        check(::shutdown(fd[1], SHUT_WR) == 0);
        bench::serve_resident_http(fd[0], endpoint, "id", 1, worker, codec);
        check(::close(fd[0]) == 0);
        std::string wire;
        char buf[128];
        for (;;) {
            auto n = ::recv(fd[1], buf, sizeof(buf), 0);
            check(n >= 0);
            if (!n) break;
            wire.append(buf, n);
        }
        check(::close(fd[1]) == 0);
        check(wire == "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
        check(worker.slot.ready() && commands.str().empty() && replies.tellg() == 0);
    };
    for (bool stream : {false, true}) {
        const std::string head = stream ? R"({"stream":true,)" : R"({"stream":false,)";
        reject_request(head + R"("model":"Nano","messages":[{"role":"system","content":"x"}],"max_tokens":2})");
        // The prompt occupies 17 positions, so 2032 is one beyond the short context.
        reject_request(head + R"("model":"Nano","messages":[{"role":"user","content":"aab"}],"max_tokens":2032})");
        reject_request(head + R"("model":"Nano","messages":[{"role":"user","content":"aab"}],"max_tokens":0})");
    }
}
#endif

void resident_images(const std::filesystem::path& root, const bench::ChatCodec& codec,
                     const std::string& body) {
#ifdef KESTREL_IMAGE_CHAT
    // The worker re-parses the original JSON with a 2048 default. A
    // smaller endpoint default must not make a missing limit look explicit.
    const ChatEndpoint capped{"Nano", kDsaTopK, 2, 1024};
    std::istringstream answers("1097\n2\ndone\n1097\n2\ndone\n");
    std::ostringstream sent;
    ResidentChatStep worker(answers, sent);
    unsigned opened = 0;
    auto submit = [&](const std::string& input) {
        bench::with_resident_codec(worker, codec, [&](auto encode, auto generate) {
            capped.serve("POST", "/v1/chat/completions", input, "id", 1, worker, encode,
                [&](std::string_view) {
                    ++opened;
                    return [](std::string_view data) { return data.size(); };
                }, generate);
        }, root);
    };
    reject<std::invalid_argument>([&] { submit(body); });
    check(!opened && worker.slot.ready() && sent.str().empty() && answers.tellg() == 0);
    for (auto key : {R"(,"max_tokens":2})", R"(,"max_completion_\u0074okens":2})"}) {
        auto input = body.substr(0, body.size() - 1) + key;
        submit(input);
        check(sent.str() == "image 2 " + std::to_string(input.size()) + "\n" + input + "next\n");
        sent.str("");
    }
    check(opened == 2 && worker.slot.ready() && answers.peek() == std::char_traits<char>::eof());
#endif
    for (bool stream : {false, true}) {
        // Vary UTF-8 byte length, whitespace and embedded LF independently
        // of the number of decoded tokens. The last JSON byte precedes next.
        auto input = body.substr(0, body.size() - 1) +
                     (stream ? R"(,"stream":true)" : R"(,"stream":false)") + R"(,"max_tokens":3})";
        input.replace(input.find("aab"), 3, "圖🚀");
        auto bad = input;
        bad.erase(bad.find("QmCC"), 4);
        auto large = input;
        large.resize((1U << 20) + 1, ' ');
        std::istringstream replies("1097\n2\ncancelled\n");
        std::ostringstream commands;
        commands << std::hex;
        reject<std::invalid_argument>([&] { bench::resident_chat(codec, input, replies, commands); });
        reject<std::invalid_argument>([&] { bench::resident_chat(codec, large, replies, commands, root); });
        reject<std::invalid_argument>([&] { bench::resident_chat(codec, bad, replies, commands, root); });
        check(commands.str().empty() && replies.tellg() == 0);
#ifdef KESTREL_IMAGE_CHAT
        if (stream) input.resize(1U << 20, ' ');
        const auto result = bench::resident_chat(codec, input, replies, commands, root);
        check(commands.str() == "image 3 " + std::to_string(input.size()) + "\n" + input +
                                "next\ncancel\n");
        ChatResponse ref("id", "Nano", 1, stream);
        auto expected = ref.start();
        expected += ref.text("a");
        expected += ref.finish();
        check(result == expected && replies.peek() == std::char_traits<char>::eof());
#else
        reject<std::invalid_argument>([&] { bench::resident_chat(codec, input, replies, commands, root); });
        check(commands.str().empty() && replies.tellg() == 0);
#endif
    }
}

void image_request(const std::filesystem::path& root, const bench::ChatCodec* codec) {
    // A 1x1 RGB red PNG. The trailing image precedes the caption in the
    // pinned Nano template, while keeping its original part index.
    const std::string body = R"({"model":"Nano","messages":[{"role":"user",
        "content":[{"type":"text","text":"aab"},{"type":"image_url",
        "image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"}}]}]})";
    const auto request = parse_chat_request(body, 2);
    reject<std::invalid_argument>([&] { bench::single_user_content(request); });
    if (codec) {
        reject<std::invalid_argument>([&] { codec->encode(request); });
        resident_images(root, *codec, body);
    }
#ifdef KESTREL_IMAGE_CHAT
    const bench::ImageLimits limits{1, 3, 3 * 28 * 28 * sizeof(float), 21};
    // Even without a checkpoint, enforce aggregate budgets and fail before
    // trying to read a vocabulary. Two valid images exceed each limit alone.
    auto pair = request;
    pair.messages[0].parts.push_back(request.messages[0].parts[1]);
    for (const auto& cap : std::vector<bench::ImageLimits>{
             {1, 6, 2 * limits.chw_bytes, 64}, {2, 5, 2 * limits.chw_bytes, 64},
             {2, 6, 2 * limits.chw_bytes - 1, 64}}) {
        reject<std::length_error>([&] { bench::encode_image_chat(root, pair, cap, 138); });
    }
    reject<std::length_error>([&] { bench::encode_image_chat(root, request, limits, 68); });
    auto damaged = request;
    std::get<ChatMessage::Png>(damaged.messages[0].parts[1]).pop_back();
    reject<std::invalid_argument>([&] { bench::encode_image_chat(root, damaged, limits, 69); });
    if (!codec) return;
    const auto prompt = bench::encode_image_chat(root, request, limits, 69);
    check(prompt.tokens.size() == 19 && prompt.images.size() == 1);
    check(std::vector<int>(prompt.tokens.begin() + 14, prompt.tokens.end()) ==
          std::vector<int>{10, 13, 1097, 1419, 4});
    const auto& image = prompt.images.front();
    check(image.source == 1 && image.positions == std::vector<std::size_t>{14} &&
          image.width == 1 && image.height == 1 && image.pixels.chw.size() == 3 * 28 * 28);
    auto retry = request;
    ++retry.max_tokens;
    reject<std::length_error>([&] { bench::encode_image_chat(root, retry, limits, 69); });
    retry = request;
    retry.messages.push_back({"assistant", "ab", {}, {}});
    retry.messages.push_back({"user", "a", {}, {}});
    auto history = limits;
    history.tokens = 26;
    const auto second = bench::encode_image_chat(root, retry, history, 69);
    check(second.images.size() == 1 && second.images.front().sha256 == image.sha256);
    auto expected = prompt.tokens;
    expected.insert(expected.end(), {1419, 2, 3, 1097, 4});
    check(second.tokens == expected);
    retry.messages[1].role = "user";
    reject<std::invalid_argument>([&] { bench::encode_image_chat(root, retry, history, 69); });
    ChatDelivery slot([](bool cancel) { return !cancel; });
    for (bool stream : {false, true}) {
        const auto input = stream ? body.substr(0, body.size() - 1) + R"(,"stream":true})" : body;
        ChatEndpoint api{"Nano", 20, 2, 1024};
        unsigned opened = 0, generated = 0;
        std::size_t bytes = 69;
        auto serve = [&] {
            api.serve("POST", "/v1/chat/completions", input, "id", 1, slot,
                [&](const ChatRequest& r) { return bench::encode_image_chat(root, r, limits, bytes); },
                [&](std::string_view type) {
                    ++opened;
                    check(type == (stream ? "text/event-stream" : "application/json"));
                    return [](std::string_view data) { return data.size(); };
                },
                [&](const bench::ImagePrompt& actual, auto limit, ChatDelivery&) {
                    ++generated;
                    check(limit == 2 && actual.tokens == prompt.tokens &&
                          actual.images.at(0).pixels.chw == image.pixels.chw &&
                          actual.images.at(0).positions == image.positions);
                    return false;
                });
        };
        reject<std::invalid_argument>(serve);
        ++api.context;
        --bytes;
        reject<std::invalid_argument>(serve);
        check(!opened && !generated && slot.ready());
        ++bytes;
        serve();
        check(opened == 1 && generated == 1 && slot.ready());
    }
#endif
}

void replay(const std::filesystem::path& root) {
    // Pinned mistral-common 1.13.1 IDs from tests/text_chat.py and docs/text-chat.md.
    auto codec = bench::make_chat_codec(root);
    image_request(root, &codec);
#if defined(__unix__) || defined(__APPLE__)
    reject_before_launch(codec);
#endif
    tool_prompt(codec);
    tool_recovery(codec);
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
    const auto split = parse_chat_request(R"({"model":"Nano","messages":[{"role":"user",
        "content":[{"type":"text","text":"aa"},{"type":"text","text":"b"}]}]})", 2);
    const auto whole = parse_chat_request(
        R"({"model":"Nano","messages":[{"role":"user","content":"aab"}]})", 2);
    check(encoder(split) == encoder(whole));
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
#if defined(__unix__) || defined(__APPLE__)
    if (argc > 1 && std::string_view(argv[1]) == "--resident-http") {
        try {
            const auto context = resident_context(argc, argv, 4);
            std::string_view number(argv[3]);
            int fd;
            const auto end = number.data() + number.size();
            const auto [p, ec] = std::from_chars(number.data(), end, fd);
            if (ec != std::errc{} || p != end || fd <= 2)
                throw std::invalid_argument("invalid HTTP descriptor");
            int type;
            socklen_t size = sizeof(type);
            sockaddr_storage peer{};
            socklen_t length = sizeof(peer);
            if (::getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &size) != 0 ||
                size != sizeof(type) || type != SOCK_STREAM ||
                ::getpeername(fd, reinterpret_cast<sockaddr*>(&peer), &length) != 0)
                throw std::invalid_argument("expected a connected stream socket");
            // One inherited connection. Keep stdout exclusively for the launcher.
            ResidentChatStep worker(std::cin, std::cout, context);
            const ChatEndpoint endpoint{"Nano", worker.text_context(), kDsaTopK, 1 << 20};
            bench::serve_resident_http(fd, endpoint, "id", 1, worker, bench::make_chat_codec(argv[2]), argv[2]);
            return std::cout ? 0 : 1;
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            return 1;
        }
    }
#endif
    if (argc > 1 && std::string_view(argv[1]) == "--resident-step") {
        try {
            const auto context = resident_context(argc, argv, 3);
            std::string body;
            if (!std::getline(std::cin, body)) throw std::invalid_argument("expected one JSON line");
            auto result = bench::resident_chat(bench::make_chat_codec(argv[2]), body, std::cin,
                                               std::cout, argv[2], context);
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
    if (argc == 1) image_request(__FILE__, nullptr);
    tool_boundary();
    selected_launcher();
    live_launcher();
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
