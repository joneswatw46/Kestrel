#include "chat_http.hpp"
#ifdef KESTREL_CHAT_TEKKEN
#include "chat_encode.hpp"
#include "chat_resident.hpp"
#endif

#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <functional>
#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {
using namespace kestrel;

void check(bool ok) {
    if (!ok) throw std::logic_error("chat HTTP replay mismatch");
}

// A single request fits in the local socket buffer. Shut down the response
// only after serve returns, so reading the body to EOF also checks ownership.
struct Pair {
    int fd[2];
    Pair() { check(::socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0); }
    Pair(const Pair&) = delete;
    Pair& operator=(const Pair&) = delete;
    ~Pair() {
        ::close(fd[0]);
        if (fd[1] >= 0) ::close(fd[1]);
    }

    void send_request(std::string_view data) {
        if (data.size() > 8192) {
            // The 16 KiB header boundary exceeds a default macOS socketpair.
            const int space = 32768;
            check(::setsockopt(fd[1], SOL_SOCKET, SO_SNDBUF, &space, sizeof(space)) == 0);
            check(::setsockopt(fd[0], SOL_SOCKET, SO_RCVBUF, &space, sizeof(space)) == 0);
        }
        timeval limit{2, 0};
        for (int s : fd) {
            check(::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit)) == 0);
            check(::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &limit, sizeof(limit)) == 0);
        }
        while (!data.empty()) {
            auto n = ::send(fd[1], data.data(), data.size(), 0);
            check(n > 0);
            data.remove_prefix(n);
        }
    }

    std::string read_until(std::string_view suffix = {}) {
        if (suffix.empty()) check(::shutdown(fd[0], SHUT_WR) == 0);
        std::string result;
        char buf[97];
        while (true) {
            auto n = ::recv(fd[1], buf, sizeof(buf), 0);
            check(n >= 0);
            if (!n) break;
            result.append(buf, n);
            if (!suffix.empty() && result.ends_with(suffix)) break;
        }
        check(result.ends_with(suffix));
        return result;
    }

    void expect_quiet() const {
        char byte;
        auto n = ::recv(fd[1], &byte, 1, MSG_DONTWAIT);
        check(n == -1 && (errno == EAGAIN || errno == EWOULDBLOCK));
    }
};

std::string frame(const std::string& body, const std::string& extra = {}) {
    return "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Type: application/json\r\n" +
           extra + "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
}

std::string request(bool stream, std::string extra = {}, std::size_t size = 0, unsigned limit = 8,
                    const std::string& text = "搜尋") {
    std::string body =
        R"({"model":"Nano","messages":[{"role":"user","content":")" + text + R"("}],"max_tokens":)" +
        std::to_string(limit) + R"(,"stream":)" + (stream ? "true" : "false") + "}";
    if (size) {
        check(size >= body.size());
        body.insert(0, size - body.size(), ' ');
    }
    return frame(body, extra);
}

constexpr auto args = R"({"path":"目錄"})";

void replay(bool stream) {
    ChatEndpoint endpoint{"Nano", 11, 8, 4608};
    unsigned encoded = 0, submitted = 0, completed = 0, cancelled = 0;
    ChatDelivery slot([&](bool cancel) {
        ++(cancel ? cancelled : completed);
        return true;
    });
    bool disconnected = false;
    auto serve = [&](Pair& pair, bool disconnect) {
        serve_chat_http(pair.fd[0], endpoint, "id", 1, slot,
            [&](const ChatRequest& r) {
                ++encoded;
                check(r.stream == stream && r.messages.size() == 1 &&
                      r.messages[0].content == "搜尋");
                return std::vector<int>{1, 3, 4};
            },
            [&](const auto& ids, auto limit, ChatDelivery& events) {
                ++submitted;
                check(ids == std::vector<int>{1, 3, 4} && limit == 8);
                events.text("好");
                if (disconnect) {
                    // Confirm actual delivery before dropping the client.
                    ChatResponse initial("id", "Nano", 1, stream);
                    auto sent = initial.start();
                    sent += initial.text("好");
                    const auto prefix = pair.read_until(stream ? sent : "\r\n\r\n");
                    check(prefix.starts_with("HTTP/1.1 200 OK\r\n"));
                    check(::close(pair.fd[1]) == 0);
                    pair.fd[1] = -1;
                    disconnected = true;
                }
                events.tool("a", "read");
                events.arguments(0, args);
                return false;
            });
    };
    auto reject = [&](std::string_view bad) {
        Pair pair;
        pair.send_request(bad);
        check(::shutdown(pair.fd[1], SHUT_WR) == 0);
        serve(pair, false);
        check(pair.read_until() == "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
        check(!encoded && !submitted && !completed && !cancelled && slot.ready());
    };
    // Half-close at every byte boundary, including inside a UTF-8 character
    // and after valid JSON that is still shorter than Content-Length.
    const auto wire = request(stream);
    for (std::size_t n = 0; n < wire.size(); ++n)
        reject(std::string_view(wire).substr(0, n));
    // A complete JSON body cannot override the isolated HTTP route.
    for (std::string_view line : {"GET /v1/chat/completions HTTP/1.1",
                                  "POST /v1/completions HTTP/1.1",
                                  "POST /v1/chat/completions HTTP/1.0"})
        reject(std::string(line) + wire.substr(wire.find("\r\n")));
    auto padded = frame(wire.substr(wire.find("\r\n\r\n") + 4) + " ");
    padded.pop_back();
    reject(padded);
    // A queued second frame must not depend on whether its first byte
    // fits in the initial 4096-byte read of the connection.
    reject(wire + wire);
    reject(request(stream, "", endpoint.body_limit) + wire);
    // The terminating CRLF pair counts toward the 16 KiB limit.
    auto full = request(stream, "X-Pad: \r\n");
    const auto head_size = full.find("\r\n\r\n") + 4;
    const auto fill = full.find("X-Pad: ") + 7;
    full.insert(fill, 16384 - head_size, 'x');
    check(full.find("\r\n\r\n") + 4 == 16384);
    reject(std::string(full).insert(fill, 1, 'x'));
    auto no_host = request(stream);
    constexpr std::string_view host = "Host: local\r\n";
    no_host.erase(no_host.find(host), host.size());
    for (auto value : {"local host", "local\thost", "local/path", "user@local", "local?q", "local#f"}) {
        auto invalid = wire;
        invalid.replace(invalid.find("local"), 5, value);
        reject(invalid);
    }
    for (const auto& bad : {request(stream, "Content-Length: 1\r\n"),
                            request(stream, "Transfer-Encoding: chunked\r\n"),
                            request(stream, "cOnTeNt-EnCoDiNg: gzip\r\n"),
                            request(stream, "eXpEcT: 100-continue\r\n"),
                            request(stream, "CONTENT-TYPE: application/json\r\n"),
                            request(stream, "Bad Name: x\r\n"),
                            request(stream, "Content-Length : 9\r\n"),
                            request(stream, "hOsT: another\r\n"),
                            request(stream, "", endpoint.body_limit + 1), no_host})
        reject(bad);
    // Host must be a single URI host with an optional decimal port.
    // Preserve brackets and percent-encoded bytes without resolving names.
    auto with_host = [&](std::string_view value) {
        auto input = wire;
        input.replace(input.find(host), host.size(), "hOsT:\t" + std::string(value) + " \t\r\n");
        return input;
    };
    for (auto value : {":80", "local:abc", "local:+42", "local:10:99", "local%2", "local%XX",
                       "lo\\cal", "[]", "::1", "[::1", "[::1]x", "[::1]:bad", "[not-IP]",
                       "[v.abc]", "[v1.]", "[v1.x%20]"})
        reject(with_host(value));
    for (auto value : {"local:", "127.0.0.1:8080", "n%61no.example", "[::1]", "[::1]:443",
                       "[::ffff:192.0.2.1]:80", "[vA.chat:01]:8080"}) {
        Pair pair;
        pair.send_request(with_host(value));
        check(chat_http::read_body(pair.fd[0], endpoint.body_limit) == wire.substr(wire.find("\r\n\r\n") + 4));
    }
    // A complete JSON payload must not make a partial numeric parse valid.
    constexpr std::string_view length = "Content-Length: ";
    const auto start = wire.find(length) + length.size();
    const auto digits = wire.substr(start, wire.find("\r\n", start) - start);
    // Even an identical length cannot be repeated across a receive boundary.
    // A same-size extension field at that position must leave the body intact.
    const auto line_end = start + digits.size() + 2;
    const std::string repeated = "cOnTeNt-LeNgTh: " + digits + "\r\n";
    for (std::size_t split = 0; split <= repeated.size(); ++split) {
        auto input = wire;
        const auto offset = 4096 - split;
        std::string padding = "X-Pad: ";
        padding.resize(offset - line_end - 2, 'x');
        input.insert(line_end, padding + "\r\n" + repeated);
        check(input.substr(offset, repeated.size()) == repeated);
        reject(input);
        input.replace(offset, 2, "X-");
        Pair pair;
        pair.send_request(input);
        check(chat_http::read_body(pair.fd[0], endpoint.body_limit) == wire.substr(line_end + 2));
    }
    for (const auto& bad : {"+" + digits, digits + "x", digits + ", " + digits,
                            digits + "00000000000000000000"})
        reject(std::string(wire).replace(start, digits.size(), bad));
    // Unknown extension headers still undergo line and byte validation.
    for (char control : {'\0', '\r', '\n', '\x1f', '\x7f'})
        reject(request(stream, std::string("X-Test: a") + control + "b\r\n"));
    {
        Pair pair;
        auto field = "cOnTeNt-LeNgTh:\t0" + digits + " \t";
        pair.send_request(std::string(wire).replace(wire.find(length),
                                                   length.size() + digits.size(), field));
        check(chat_http::read_body(pair.fd[0], endpoint.body_limit) == wire.substr(wire.find("\r\n\r\n") + 4));
    }
    // Only the UTF-8 spelling is supported. Field and value case and
    // surrounding horizontal whitespace must not change the JSON bytes.
    constexpr std::string_view media = "Content-Type: application/json\r\n";
    auto with_type = [&](std::string_view field) {
        auto input = wire;
        input.replace(input.find(media), media.size(), field);
        return input;
    };
    reject(with_type(""));
    reject(with_type("Content-Type: application/json; charset=utf-16\r\n"));
    {
        Pair pair;
        pair.send_request(with_type("cONTENT-tYPE:\tApplication/JSON; Charset=UTF-8 \t\r\n"));
        check(chat_http::read_body(pair.fd[0], endpoint.body_limit) == wire.substr(wire.find("\r\n\r\n") + 4));
    }
    {
        // A valid frame can still exceed the prompt + completion budget.
        Pair pair;
        pair.send_request(request(stream));
        --endpoint.context;
        serve(pair, false);
        ++endpoint.context;
        check(pair.read_until().starts_with("HTTP/1.1 400 Bad Request\r\n"));
        check(encoded == 1 && !submitted && !completed && !cancelled && slot.ready());
    }
    {
        Pair pair;
        pair.send_request(request(stream));
        bool lost = false;
        try { serve(pair, true); }
        catch (const std::system_error&) { lost = true; }
        check(lost && disconnected && encoded == 2 && submitted == 1 &&
              cancelled == 1 && !completed && slot.ready());
    }

    Pair retry;
    // Exceed the 4096-byte read buffer, keeping the JSON after the split.
    auto valid = request(stream, "", endpoint.body_limit);
    valid.replace(valid.find("local"), 5, "\t[::1]:8080 \t");
    retry.send_request(valid);
    serve(retry, false);
    const auto reply = retry.read_until();
    const auto end = reply.find("\r\n\r\n");
    check(end != reply.npos);
    const auto headers = reply.substr(0, end + 2);
    check(headers.starts_with("HTTP/1.1 200 OK\r\n") &&
          headers.find("\r\nConnection: close\r\n") != headers.npos &&
          headers.find(stream ? "\r\nContent-Type: text/event-stream\r\n" :
                                "\r\nContent-Type: application/json\r\n") != headers.npos);
    ChatResponse ref("id", "Nano", 1, stream);
    auto expected = ref.start();
    expected += ref.text("好");
    expected += ref.tool("a", "read");
    expected += ref.arguments(0, args);
    expected += ref.finish();
    check(reply.substr(end + 4) == expected);
    check(encoded == 3 && submitted == 2 && cancelled == 1 && completed == 1 && slot.ready());
    Pair exact;
    exact.send_request(full);
    serve(exact, false);
    check(exact.read_until() == reply);
    check(encoded == 4 && submitted == 3 && cancelled == 1 && completed == 2 && slot.ready());
}

// Feed the first connection's actual assistant message back into the next
// request. The fixture echoes parsed content without a model template.
void tool_roundtrip(bool stream) {
    const ChatEndpoint endpoint{"Nano", 128, 8, 4096};
    unsigned encoded = 0, completed = 0;
    ChatDelivery slot([&](bool cancel) { ++completed; return !cancel; });
    const std::string user = R"({"role":"user","content":"搜尋"})";
    const std::string schema = R"({"type":"function","function":{"name":"read"}})";
    auto exchange = [&](const std::string& wire, bool valid = true) {
        Pair pair;
        pair.send_request(wire);
        serve_chat_http(pair.fd[0], endpoint, "id", 1, slot,
            [&](const ChatRequest& req) -> std::string {
                ++encoded;
                const auto& messages = req.messages;
                if (encoded == 1) {
                    check(!req.stream && req.tools == std::vector<std::string>{schema});
                    check(messages.size() == 1 && messages[0].content == "搜尋");
                    return "calls";
                }
                check(req.tools.empty());
                if (encoded == 2) {
                    check(req.stream == stream && messages.size() == 4);
                    const auto& calls = messages[1].tool_calls;
                    check(calls.size() == 2 && calls[0].name == "read" && calls[1].name == "read");
                    check(calls[0].id == "a" && calls[0].arguments == R"({"page":1})");
                    check(calls[1].id == "b" && calls[1].arguments == R"({"page":2})");
                    check(messages[2].tool_call_id == "b" && messages[2].content == "二");
                    check(messages[3].tool_call_id == "a" && messages[3].content == "一");
                    return *messages[2].content + *messages[3].content;
                }
                check(req.stream != stream && messages.size() == 1 && messages[0].content == "新");
                check(messages[0].tool_calls.empty() && messages[0].tool_call_id.empty());
                return *messages[0].content;
            },
            [&](std::string_view text, auto, ChatDelivery& events) {
                if (text == "calls") {
                    events.tool("a", "read");
                    events.tool("b", "read");
                    events.arguments(1, R"({"page":2})");
                    events.arguments(0, R"({"page":1})");
                } else {
                    events.text(text);
                }
                return false;
            });
        const auto reply = pair.read_until();
        check(slot.ready());
        if (!valid) {
            check(reply == "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
            check(encoded == 1 && completed == 1);
            return std::string{};
        }
        const auto end = reply.find("\r\n\r\n");
        check(reply.starts_with("HTTP/1.1 200 OK\r\n") && end != reply.npos);
        return reply.substr(end + 4);
    };
    const auto first = exchange(frame(R"({"model":"Nano","messages":[)" + user + R"(],"tools":[)" + schema + "]}"));
    simdjson::dom::parser parser;
    const auto choice = parser.parse(first).value()["choices"].at(0).value();
    check(choice["finish_reason"].get_string().value() == "tool_calls");
    const auto history = user + "," + simdjson::minify(choice["message"].value());
    const std::string a = R"(,{"role":"tool","content":"一","tool_call_id":"a"})";
    const std::string b = R"(,{"role":"tool","content":"二","tool_call_id":"b"})";
    auto follow = [&](const std::string& results) {
        return frame(R"({"model":"Nano","messages":[)" + history + results + R"(],"stream":)" +
                     (stream ? "true" : "false") + "}");
    };
    exchange(follow(b), false);
    exchange(follow(a + a), false);
    auto expected = [](bool sse, std::string_view text) {
        ChatResponse ref("id", "Nano", 1, sse);
        auto body = ref.start();
        body += ref.text(text);
        body += ref.finish();
        return body;
    };
    check(exchange(follow(b + a)) == expected(stream, "二一"));
    check(exchange(request(!stream, "", 0, 8, "新")) == expected(!stream, "新"));
    check(encoded == 3 && completed == 3);
}

// The next reply is unavailable until the client has read this step's
// complete event. A buffered response cannot pass by flushing at finish.
void incremental_text() {
    const ChatEndpoint endpoint{"Nano", 11, 8, 1024};
    for (bool spare : {false, true}) {
        std::istringstream ids("11\n");
        std::ostringstream actions;
        ResidentChatStep worker(ids, actions, spare ? 3 : 2);
        Pair pair;
        pair.send_request(request(true, "", 0, 2));
        ChatResponse ref("id", "Nano", 1, true);
        serve_chat_http(pair.fd[0], endpoint, "id", 1, worker,
            [](const auto&) { return std::vector<int>{1}; },
            [&](const auto&, auto count, ChatDelivery& events) {
                check(pair.read_until(ref.start()).starts_with("HTTP/1.1 200 OK\r\n"));
                return worker.generate(count, [&](unsigned id) {
                    const auto text = std::to_string(id);
                    events.text(text);
                    const auto delta = ref.text(text);
                    check(pair.read_until(delta) == delta);
                    pair.expect_quiet();
                    check(worker.slot.active() && !worker.slot.ready());
                    if (id == 11) {
                        check(actions.str().empty());
                        ids.str("12\n");
                    } else {
                        check(id == 12 && actions.str() == "next\n");
                        ids.str(spare ? "cancelled\n" : "done\n");
                    }
                    return false;
                });
            });
        check(pair.read_until() == ref.finish(true));
        check(worker.slot.ready() && ids.peek() == std::char_traits<char>::eof());
        check(actions.str() == (spare ? "next\ncancel\n" : "next\n"));
    }
}

void incremental_tools() {
    const ChatEndpoint endpoint{"Nano", 16, 8, 1024};
    for (bool confirmed : {false, true}) {
        Pair pair;
        pair.send_request(frame(R"({"model":"Nano","messages":[{"role":"user","content":"read"}],)"
                                R"("tools":[{"type":"function","function":{"name":"read"}}],"stream":true})"));
        std::istringstream ids("11\n12\n13\n14\n15\n16\n2\n");
        std::ostringstream actions;
        ResidentChatStep worker(ids, actions, 8);
        ChatResponse ref("id", "Nano", 1, true);
        std::string sent;
        bool failed = false;
        try {
            serve_chat_http(pair.fd[0], endpoint, "id", 1, worker,
                [](const auto& r) {
                    check(r.tools.size() == 1);
                    return std::vector<int>{1};
                },
                [&](const auto&, auto count, ChatDelivery& events) {
                    check(pair.read_until(ref.start()).starts_with("HTTP/1.1 200 OK\r\n"));
                    return worker.generate(count, [&](unsigned id) {
                        std::string delta;
                        switch (id) {
                        case 11: events.tool("a", "read"); delta = ref.tool("a", "read"); break;
                        case 12: events.tool("b", "read"); delta = ref.tool("b", "read"); break;
                        case 13:
                            events.argument_bytes(0, "{\"path\":\"\xe7");
                            delta = ref.arguments(0, "{\"path\":\"");
                            break;
                        case 14: events.argument_bytes(0, "\x9b"); break;
                        case 15: events.argument_bytes(1, "{}"); delta = ref.arguments(1, "{}"); break;
                        case 16:
                            events.argument_bytes(0, "\xae\"}");
                            delta = ref.arguments(0, "目\"}");
                            break;
                        case 2: ids.str(confirmed ? "cancelled\n" : "done\n"); break;
                        default: throw std::logic_error("unknown fixture token");
                        }
                        if (!delta.empty()) check(pair.read_until(delta) == delta);
                        pair.expect_quiet();
                        check(actions.str() == sent);
                        sent += id == 2 ? "cancel\n" : "next\n";
                        return id == 2;
                    });
                });
        } catch (const std::runtime_error&) { failed = true; }
        check(failed != confirmed && worker.slot.ready() == confirmed && !worker.slot.active());
        check(pair.read_until() == (confirmed ? ref.finish() : ""));
        check(sent.ends_with("cancel\n") && actions.str() == sent && ids.peek() == std::char_traits<char>::eof());
    }
}

// A peer can stop reading without closing the socket. Force a short write
// inside the argument event, then hit the caller's send deadline.
void stalled_tool_reader() {
    const ChatEndpoint endpoint{"Nano", 16, 3, 1024};
    const auto wire = frame(R"({"model":"Nano","messages":[{"role":"user","content":"read"}],)"
                            R"("tools":[{"type":"function","function":{"name":"read"}}],"stream":true})");
    const std::string large = R"({"path":")" + std::string(256 * 1024, 'x') + R"("})";
    auto response = [](const std::string& argument) {
        ChatResponse ref("id", "Nano", 1, true);
        std::string bytes = "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: text/event-stream\r\n\r\n";
        bytes += ref.start();
        bytes += ref.tool("a", "read");
        bytes += ref.arguments(0, argument);
        return bytes + ref.finish();
    };
    const auto complete = response(large);
    for (bool confirmed : {false, true}) {
        std::istringstream replies(std::string("11\n12\n") + (confirmed ? "cancelled\n" : "done\n") +
                                   "11\n12\n2\ndone\n");
        std::ostringstream commands;
        ResidentChatStep engine(replies, commands, 3);
        auto serve = [&](Pair& pair, const std::string& argument) {
            serve_chat_http(pair.fd[0], endpoint, "id", 1, engine,
                [](const auto&) { return std::vector<int>{1}; },
                [&](const auto&, auto count, ChatDelivery& events) {
                    return engine.generate(count, [&](unsigned id) {
                        if (id == 11) events.tool("a", "read");
                        else if (id == 12) events.arguments(0, argument);
                        else check(id == 2);
                        return id == 2;
                    });
                });
        };
        Pair slow;
        slow.send_request(wire);
        const int space = 8192;
        const timeval deadline{0, 20000};
        check(::setsockopt(slow.fd[0], SOL_SOCKET, SO_SNDBUF, &space, sizeof(space)) == 0);
        check(::setsockopt(slow.fd[1], SOL_SOCKET, SO_RCVBUF, &space, sizeof(space)) == 0);
        check(::setsockopt(slow.fd[0], SOL_SOCKET, SO_SNDTIMEO, &deadline, sizeof(deadline)) == 0);
        bool timed_out = false;
        try { serve(slow, large); }
        catch (const std::system_error& e) {
            timed_out = e.code() == std::errc::resource_unavailable_try_again ||
                        e.code() == std::errc::operation_would_block;
            check(std::string_view(e.what()).ends_with("cancellation unconfirmed") == !confirmed);
        }
        check(timed_out && engine.slot.ready() == confirmed && !engine.slot.active());
        check(commands.str() == "next\ncancel\n");
        const auto partial = slow.read_until();
        check(complete.starts_with(partial) && partial.ends_with("xxx"));

        Pair retry;
        retry.send_request(wire);
        bool refused = false;
        try { serve(retry, "{}"); }
        catch (const std::logic_error& e) { refused = std::string_view(e.what()) == "chat slot unavailable"; }
        check(refused != confirmed);
        if (!confirmed) {
            check(retry.read_until().empty() && commands.str() == "next\ncancel\n");
            check(replies.peek() == '1');
        } else {
            check(retry.read_until() == response("{}"));
            check(commands.str() == "next\ncancel\nnext\nnext\n" && engine.slot.ready());
            check(replies.peek() == std::char_traits<char>::eof());
        }
    }
}

void check_disconnect(const std::system_error& error, bool confirmed) {
    check(error.code() == std::errc::broken_pipe || error.code() == std::errc::connection_reset);
    const std::string original = std::system_error(error.code(), "chat write").what();
    check(error.what() == original + (confirmed ? "" : "; cancellation unconfirmed"));
    try {
        std::rethrow_if_nested(error);
        check(confirmed);
    } catch (const std::system_error& cause) {
        check(!confirmed && cause.code() == error.code());
        check(cause.what() == original);
    }
}

void resident(bool stream) {
    const ChatEndpoint endpoint{"Nano", 11, 8, 1024};
    unsigned encoded = 0;
    bool generated = false;
    auto serve = [&](ResidentChatStep& worker, Pair& pair, unsigned limit,
                     std::string_view disconnect_after = {}, unsigned drop_at = 0) {
        generated = false;
        pair.send_request(request(stream, "", 0, limit));
        serve_chat_http(pair.fd[0], endpoint, "id", 1, worker,
            [&](const ChatRequest&) {
                ++encoded;
                return std::vector<int>{1, 3, 4};
            },
            [&](const auto&, auto count, ChatDelivery& events) {
                check(count == limit);
                unsigned seen = 0;
                const bool truncated = worker.generate(count, [&](unsigned id) {
                    ++seen;
                    if (id != 2) events.text(std::to_string(id));
                    if (seen == drop_at) {
                        // Close after a known delta (or just JSON headers).
                        // The worker has not consumed its reset yet.
                        auto wire = pair.read_until(disconnect_after);
                        check(wire.starts_with("HTTP/1.1 200 OK\r\n"));
                        check(::close(pair.fd[1]) == 0);
                        pair.fd[1] = -1;
                    }
                    return id == 2;
                });
                generated = true;
                return truncated;
            });
    };
    auto expected = [&](std::initializer_list<int> tokens, bool length, bool confirmed) {
        ChatResponse ref("id", "Nano", 1, stream);
        auto body = ref.start();
        for (auto token : tokens) body += ref.text(std::to_string(token));
        if (confirmed) body += ref.finish(length);
        return body;
    };
    auto response = [&](Pair& pair, const std::string& body) {
        const auto wire = pair.read_until();
        const auto end = wire.find("\r\n\r\n");
        check(wire.starts_with("HTTP/1.1 200 OK\r\n") && end != wire.npos);
        check(wire.substr(end + 4) == body);
    };

    // An encoder rejection must not open a response, submit a prompt or
    // disturb the first reply waiting for the next connection.
    for (bool throws : {false, true}) {
        std::istringstream replies("92\ndone\n");
        std::ostringstream commands;
        ResidentChatStep engine(replies, commands);
        unsigned attempts = 0;
        auto run = [&](Pair& pair, const std::string& text) {
            pair.send_request(request(stream, "", 0, 1, text));
            serve_chat_http(pair.fd[0], endpoint, "id", 1, engine,
                [&](const ChatRequest& r) {
                    ++attempts;
                    check(r.messages.at(0).content == text);
                    if (text == "retry") return std::vector<int>{1, 3, 4};
                    if (throws) throw std::invalid_argument("tokenizer rejected input");
                    return std::vector<int>{};
                },
                [&](const auto& prompt, auto limit, ChatDelivery& events) {
                    return engine.generate_prompt(prompt, limit, [&](unsigned id) {
                        events.text(std::to_string(id));
                        return false;
                    });
                });
        };
        Pair rejected, retry;
        run(rejected, "bad");
        check(rejected.read_until() ==
              "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
        check(attempts == 1 && commands.str().empty() && replies.tellg() == 0);
        check(engine.slot.ready() && !engine.slot.active());
        run(retry, "retry");
        response(retry, expected({92}, true, true));
        check(attempts == 2 && commands.str() == "1 1 3 4\n" && engine.slot.ready());
        check(replies.peek() == std::char_traits<char>::eof());
    }

    // The client can disappear during tokenization. An initial HTTP write
    // failure must not submit a prompt or consume the next worker reply.
    {
        std::istringstream replies("91\ndone\n");
        std::ostringstream commands;
        ResidentChatStep engine(replies, commands, 1);
        Pair lost, retry;
        lost.send_request(request(stream, "", 0, 1));
        bool disconnected = false;
        try {
            serve_chat_http(lost.fd[0], endpoint, "id", 1, engine,
                [&](const ChatRequest&) {
                    check(::close(lost.fd[1]) == 0);
                    lost.fd[1] = -1;
                    return std::vector<int>{1, 3, 4};
                },
                [](const auto&, auto, ChatDelivery&) -> bool {
                    throw std::logic_error("generation after failed HTTP open");
                });
        } catch (const std::system_error& e) {
            disconnected = e.code() == std::errc::broken_pipe ||
                           e.code() == std::errc::connection_reset;
        }
        check(disconnected && lost.fd[1] == -1 && engine.slot.ready() && !engine.slot.active());
        check(commands.str().empty() && replies.tellg() == 0);
        serve(engine, retry, 1);
        response(retry, expected({91}, true, true));
        check(engine.slot.ready() && commands.str().empty() &&
              replies.peek() == std::char_traits<char>::eof());
    }

    // A second failure during cleanup must neither discard the cause
    // nor turn an opened response into a new HTTP error document.
    for (bool confirmed : {false, true}) {
        for (bool native : {false, true}) {
            unsigned drains = 0;
            ChatDelivery slot([&](bool cancel) {
                ++drains;
                return cancel && confirmed;
            });
            Pair first;
            first.send_request(request(stream));
            bool caught = false;
            try {
                serve_chat_http(first.fd[0], endpoint, "id", 1, slot,
                    [](const auto&) { return std::vector<int>{1}; },
                    [&](const auto&, auto, ChatDelivery&) -> bool {
                        if (native) throw 7;
                        throw std::invalid_argument("invalid decode");
                    });
            } catch (int error) {
                caught = native && error == 7;
            } catch (const std::invalid_argument& error) {
                caught = !native && confirmed && std::string_view(error.what()) == "invalid decode";
            } catch (const std::runtime_error& error) {
                check(!native && !confirmed &&
                      std::string_view(error.what()) == "invalid decode; cancellation unconfirmed");
                try { std::rethrow_if_nested(error); }
                catch (const std::invalid_argument& cause) {
                    caught = std::string_view(cause.what()) == "invalid decode";
                }
            }
            check(caught && drains == 1 && slot.ready() == confirmed && !slot.active());
            response(first, expected({}, false, false));
        }
    }

    // First-token EOS produces no content, but still needs the correct
    // reset before publishing stop or allowing a subsequent connection.
    for (bool spare : {false, true}) {
        const std::string ack = spare ? "cancelled\n" : "done\n";
        const std::string command = spare ? "cancel\n" : "";
        for (bool confirmed : {false, true}) {
            const auto wrong = spare ? "done\n" : "cancelled\n";
            std::istringstream replies("2\n" + (confirmed ? ack : wrong) + "93\n" + ack);
            std::ostringstream commands;
            ResidentChatStep engine(replies, commands, 1 + spare);
            Pair first, retry;
            bool failed = false;
            try { serve(engine, first, 1); }
            catch (const std::runtime_error& e) {
                check(std::string_view(e.what()) ==
                      "resident reset unconfirmed; cancellation unconfirmed");
                failed = true;
            }
            check(failed != confirmed && engine.slot.ready() == confirmed && !engine.slot.active());
            response(first, expected({}, false, confirmed));
            check(commands.str() == command);
            if (confirmed) {
                serve(engine, retry, 1);
                response(retry, expected({93}, true, true));
                check(commands.str() == command + command && engine.slot.ready());
                check(replies.peek() == std::char_traits<char>::eof());
            } else {
                const auto before = encoded;
                bool refused = false;
                try { serve(engine, retry, 1); }
                catch (const std::logic_error&) { refused = true; }
                check(refused && encoded == before && retry.read_until().empty());
                std::string pending;
                check(commands.str() == command && std::getline(replies, pending) && pending == "93");
            }
        }
    }

    // The same worker receives a semantic stop, a client length stop and
    // a full worker-length request. Each starts only after the previous ack.
    std::istringstream ids("11\n2\ncancelled\n21\n22\ncancelled\n31\n32\n33\ndone\n");
    std::ostringstream actions;
    ResidentChatStep worker(ids, actions, 3);
    Pair eos, shorter, full;
    serve(worker, eos, 3);
    response(eos, expected({11}, false, true));
    check(worker.slot.ready() && actions.str() == "next\ncancel\n");
    serve(worker, shorter, 2);
    response(shorter, expected({21, 22}, true, true));
    check(worker.slot.ready() && actions.str() == "next\ncancel\nnext\ncancel\n");
    serve(worker, full, 3);
    response(full, expected({31, 32, 33}, true, true));
    check(worker.slot.ready() && ids.peek() == std::char_traits<char>::eof());
    check(actions.str() == "next\ncancel\nnext\ncancel\nnext\nnext\n");

    // Fail either the finish write or the next visible token after a
    // successful SSE delta. Neither may cancel a second time or consume
    // the next request's first token. Cover both termination protocols.
    enum class Drop { length, eos, middle };
    for (auto drop : {Drop::length, Drop::eos, Drop::middle}) {
        if (drop == Drop::middle && !stream) continue;
        for (bool spare : {false, true}) {
            const unsigned limit = drop == Drop::length ? 1 : 2;
            const unsigned steps = limit + spare;
            std::string transcript = "51\n";
            if (drop == Drop::eos) transcript += "2\n";
            if (drop == Drop::middle) transcript += "52\n";
            transcript += spare ? "cancelled\n" : "done\n";
            transcript += steps > 1 ? "61\ncancelled\n" : "61\ndone\n";
            std::istringstream replies(transcript);
            std::ostringstream commands;
            ResidentChatStep engine(replies, commands, steps);
            Pair lost, retry;
            bool failed = false;
            try {
                serve(engine, lost, limit, stream ? expected({51}, false, false) : "\r\n\r\n",
                      drop == Drop::middle ? 1 : limit);
            } catch (const std::system_error& e) {
                check_disconnect(e, true);
                failed = true;
            }
            check(failed && lost.fd[1] == -1 && engine.slot.ready() && !engine.slot.active());
            check(generated == (drop != Drop::middle));
            std::string sent = limit == 2 ? "next\n" : "";
            if (spare) sent += "cancel\n";
            check(commands.str() == sent);
            serve(engine, retry, 1);
            response(retry, expected({61}, true, true));
            if (steps > 1) sent += "cancel\n";
            check(commands.str() == sent && engine.slot.ready() &&
                  replies.peek() == std::char_traits<char>::eof());
        }
    }

    // Neither a mismatched ack nor a truncated final line can authorize a
    // finish event or another connection. A buffered JSON response stays empty.
    for (bool cancel : {true, false}) {
        std::istringstream broken(cancel ? "41\n42\ndone\n" : "41\n42\n43\ndone");
        std::ostringstream commands;
        ResidentChatStep failed(broken, commands, 3);
        Pair first, retry;
        bool threw = false;
        try { serve(failed, first, cancel ? 2 : 3); }
        catch (const std::runtime_error&) { threw = true; }
        check(threw && !failed.slot.ready() && !failed.slot.active());
        response(first, cancel ? expected({41, 42}, true, false) :
                                 expected({41, 42, 43}, true, false));
        const auto before = encoded;
        bool refused = false;
        try { serve(failed, retry, 3); }
        catch (const std::logic_error&) { refused = true; }
        check(refused && retry.read_until().empty() && encoded == before);
        check(commands.str() == (cancel ? "next\ncancel\n" : "next\nnext\n"));
    }

    // A bad ID after a visible delta leaves the worker phase unknown.
    // Even a plausible token and reset behind it must not enable reuse.
    for (const auto& bad : {"262144", "72x", "done", "cancelled"}) {
        std::istringstream replies(std::string("71\n") + bad + "\n73\ndone\n");
        std::ostringstream commands;
        ResidentChatStep failed(replies, commands, 3);
        Pair first, retry;
        bool threw = false;
        try { serve(failed, first, 3); }
        catch (const std::runtime_error&) { threw = true; }
        check(threw && !failed.slot.ready() && !failed.slot.active());
        response(first, expected({71}, false, false));
        const auto before = encoded;
        bool refused = false;
        try { serve(failed, retry, 3); }
        catch (const std::logic_error&) { refused = true; }
        check(refused && retry.read_until().empty() && encoded == before);
        std::string pending;
        check(commands.str() == "next\n" && std::getline(replies, pending) && pending == "73");
    }

    // A peer disconnect and a reset failure can coincide. Preserve the
    // socket failure, but quarantine the worker if it replies with the
    // wrong acknowledgment for its remaining step count.
    if (stream) for (bool spare : {false, true}) {
        std::istringstream replies(spare ? "81\n82\ndone\n83\n" : "81\n82\ncancelled\n83\n");
        std::ostringstream commands;
        ResidentChatStep engine(replies, commands, 2 + spare);
        Pair lost, retry;
        lost.send_request(request(true, "", 0, 2));
        bool disconnected = false;
        try {
            serve_chat_http(lost.fd[0], endpoint, "id", 1, engine,
                [](const ChatRequest&) { return std::vector<int>{1, 3, 4}; },
                [&](const auto&, auto limit, ChatDelivery& events) {
                    return engine.generate(limit, [&](unsigned id) {
                        events.text(std::to_string(id));
                        check(id == 81);
                        const auto wire = lost.read_until(expected({81}, false, false));
                        check(wire.starts_with("HTTP/1.1 200 OK\r\n"));
                        check(::close(lost.fd[1]) == 0);
                        lost.fd[1] = -1;
                        return false;
                    });
                });
        } catch (const std::system_error& e) {
            check_disconnect(e, false);
            disconnected = true;
        }
        check(disconnected && lost.fd[1] == -1 && !engine.slot.active() && !engine.slot.ready());
        const auto before = encoded;
        bool refused = false;
        try { serve(engine, retry, 2); }
        catch (const std::logic_error&) { refused = true; }
        check(refused && encoded == before && retry.read_until().empty());
        check(commands.str() == (spare ? "next\ncancel\n" : "next\n"));
        std::string pending;
        check(std::getline(replies, pending) && pending == "83");
    }
}
#ifdef KESTREL_CHAT_TEKKEN
// The pinned 76/108-token prompts and two generated calls are independently
// checked in chat_encode.cpp. Here they cross the HTTP and resident adapters.
void pinned_tools(const bench::ChatCodec& codec) {
    const std::string user = R"({"role":"user","content":"Read a and b."})";
    const std::string tools = R"([{"type":"function","function":{"name":"read","description":"Read a file",
        "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}])";
    const std::vector<int> calls{9, 3010, 32, 3745, 8261, 1557, 1418, 1097, 23665,
                                 9, 3010, 32, 3745, 8261, 1557, 1418, 1098, 23665, 2};
    // Same declared name as four byte tokens, then three tokens for 你.
    const std::vector<int> split{9, 1114, 1101, 1097, 1100, 32, 3745, 8261, 1557, 1418,
                                 1228, 1189, 1160, 23665, 2};
    auto transcript = [](const std::vector<int>& tokens, std::string ack) {
        std::string result;
        for (int token : tokens) result += std::to_string(token) + "\n";
        return result + ack + "\n";
    };
    std::string history;
    for (bool stream : {false, true}) {
        const ChatEndpoint endpoint{"Nano", 128, calls.size(), 4096};
        std::istringstream ids(transcript(calls, "done") + transcript({1097, 2}, "cancelled") +
                               transcript(split, "cancelled") + transcript(split, "done"));
        std::ostringstream actions;
        ResidentChatStep worker(ids, actions, calls.size());
        std::istringstream launch_ids(ids.str());
        std::ostringstream commands;
        ResidentChatStep launcher(launch_ids, commands);
        std::vector<int> prompt;
        std::string request_wire;
        auto serve = [&](Pair& pair, const std::string& messages) {
            request_wire = frame(R"({"model":"Nano","messages":[)" + messages +
                R"(],"tools":)" + tools + R"(,"stream":)" + (stream ? "true" : "false") + "}");
            pair.send_request(request_wire);
            std::function<bool(unsigned)> emit;
            serve_chat_http(pair.fd[0], endpoint, "id", 1, worker,
                [&](const ChatRequest& request) {
                    emit = codec.decoder(worker.slot, &request);
                    return codec.encode(request);
                },
                [&](const auto& encoded, auto count, ChatDelivery&) {
                    prompt = encoded;
                    return worker.generate(count, std::move(emit));
                });
        };
        auto body = [](Pair& pair) {
            auto wire = pair.read_until();
            const auto end = wire.find("\r\n\r\n");
            check(wire.starts_with("HTTP/1.1 200 OK\r\n") && end != wire.npos);
            return wire.substr(end + 4);
        };
        auto action_lines = [](std::size_t tokens, std::size_t budget) {
            std::string expected;
            for (std::size_t i = 1; i < tokens; ++i) expected += "next\n";
            if (tokens < budget) expected += "cancel\n";
            return expected;
        };
        auto prompt_line = [&](std::size_t count) {
            auto line = std::to_string(count);
            for (int id : prompt) line += " " + std::to_string(id);
            return line + "\n";
        };
        auto launch = [&](std::size_t tokens) {
            return prompt_line(calls.size()) + action_lines(tokens, calls.size());
        };
        auto verify_actions = [&](std::size_t tokens, const std::string& expected_body,
                                  bool confirmed = true) {
            check(actions.str() == action_lines(tokens, calls.size()));
            actions.str("");

            // Replay the same request through the launcher. Unlike the
            // fixed worker, it needs a full prompt line before any action.
            Pair launched;
            launched.send_request(request_wire);
            bool failed = false;
            try { bench::serve_resident_http(launched.fd[0], endpoint, "id", 1, launcher, codec); }
            catch (const std::runtime_error&) { failed = true; }
            check(failed != confirmed && launcher.slot.ready() == confirmed && !launcher.slot.active());
            check(body(launched) == expected_body);
            check(commands.str() == launch(tokens));
            commands.str("");
        };
        enum class Attempt { original, cross_format, lost };
        auto expected_calls = [&](bool bytes, bool confirmed, std::size_t missing = 0,
                                  Attempt attempt = Attempt::original) {
            const bool lost = attempt == Attempt::lost;
            ChatResponse ref(lost ? "lost" : "id", "Nano", lost ? 0 : 1,
                             stream != (attempt == Attempt::cross_format));
            auto result = ref.start();
            for (unsigned i = 0; i < (bytes ? 1u : 2u); ++i) {
                const auto id = bytes ? "000000003" : (i ? "000000002" : "000000001");
                result += ref.tool(id, "read");
                const auto path = (i == 0) != lost ? "a" : "b";
                for (auto piece : {"{\"", "path", "\":", " \"", bytes ? "你" : path})
                    result += ref.arguments(i, piece);
                // The last two original IDs close the second object and
                // emit EOS, respectively. Never invent the missing suffix.
                if (i == 0 || missing < 2) result += ref.arguments(i, "\"}");
            }
            if (confirmed) result += ref.finish(missing != 0);
            return result;
        };
        Pair first, follow, divided, broken;
        serve(first, user);
        const auto answer = body(first);
        check(prompt.size() == 76 && answer == expected_calls(false, true) && worker.slot.ready());
        verify_actions(calls.size(), answer);
        // Never publish the first call as a successful group, or append
        // a second HTTP status line, if call B fails to decode.
        auto reject_second = [&](const std::vector<int>& tokens, std::size_t budget,
                                 std::string_view reason, const std::string& prefix,
                                 bool confirmed = true) {
            const bool last = budget == tokens.size();
            const auto bad = transcript(tokens, last == confirmed ? "done" : "cancelled");
            std::istringstream replies(bad + transcript(calls, "done"));
            std::ostringstream sent;
            ResidentChatStep engine(replies, sent);
            Pair rejected, retry;
            rejected.send_request(request_wire);
            const ChatEndpoint turn{"Nano", 128, budget, 4096};
            bool failed = false;
            try { bench::serve_resident_http(rejected.fd[0], turn, "id", 1, engine, codec); }
            catch (const std::invalid_argument& e) {
                check(confirmed && std::string_view(e.what()) == reason);
                failed = true;
            } catch (const std::runtime_error& e) {
                check(!confirmed && e.what() == std::string(reason) + "; cancellation unconfirmed");
                failed = true;
            }
            const auto commands = prompt_line(budget) + action_lines(tokens.size(), budget);
            check(failed && engine.slot.ready() == confirmed && !engine.slot.active());
            check(body(rejected) == prefix);
            check(sent.str() == commands && replies.tellg() == std::streamoff(bad.size()));
            retry.send_request(request_wire);
            if (!confirmed) {
                bool blocked = false;
                try { bench::serve_resident_http(retry.fd[0], endpoint, "id", 1, engine, codec); }
                catch (const std::logic_error&) { blocked = true; }
                check(blocked && retry.read_until().empty() && sent.str() == commands);
                check(replies.tellg() == std::streamoff(bad.size()));
                return;
            }
            bench::serve_resident_http(retry.fd[0], endpoint, "id", 1, engine, codec);
            check(body(retry) == answer && engine.slot.ready() && sent.str() == commands + launch(calls.size()));
            check(replies.peek() == std::char_traits<char>::eof());
        };
        // Early EOS is invalid JSON, unlike length at the same prefix.
        auto incomplete = calls;
        incomplete.erase(incomplete.end() - 2);
        // The second call names "a" instead of the declared "read".
        // Its ID must not be emitted when [ARGS] resolves the name.
        std::vector<int> unknown(calls.begin(), calls.begin() + 10);
        unknown.insert(unknown.end(), {1097, 32});
        ChatResponse partial("id", "Nano", 1, stream);
        auto prefix = partial.start();
        prefix += partial.tool("000000001", "read");
        for (auto piece : {"{\"", "path", "\":", " \"", "a", "\"}"})
            prefix += partial.arguments(0, piece);
        const std::vector<int> second(calls.begin(), calls.begin() + 12);
        const auto second_prefix = prefix + partial.tool("000000002", "read");
        // A malformed UTF-8 fragment must stop on the first bad byte,
        // before reading EOS or emitting a partial argument. The new
        // connection reuses this index immediately on a valid second call.
        auto bad_utf8 = second;
        bad_utf8.insert(bad_utf8.end(), {1228, 1189, 1097});
        for (auto budget : {bad_utf8.size(), bad_utf8.size() + 1})
            reject_second(bad_utf8, budget, "invalid UTF-8", second_prefix);
        // A syntactically complete second object can still be ambiguous.
        // Send an escaped alias byte by byte so only the assembled object
        // reveals the duplicate. Neither call may be confirmed on EOS.
        auto duplicate = second;
        auto duplicate_prefix = second_prefix;
        for (char c : std::string_view(R"({"a":0,"\u0061":1})")) {
            duplicate.push_back(1000 + c);
            duplicate_prefix += partial.arguments(1, std::string_view(&c, 1));
        }
        duplicate.push_back(2);
        for (bool last : {false, true}) {
            reject_second(incomplete, last ? incomplete.size() : calls.size(),
                          "expected a tool argument object", expected_calls(false, false, 2));
            reject_second(duplicate, duplicate.size() + !last, "duplicate chat field", duplicate_prefix);
            // EOS is consumed before validating the assembled object.
            // If its reset is wrong, quarantine the slot before inspecting
            // the duplicate, even though the queued retry is well formed.
            reject_second(duplicate, duplicate.size() + !last, "resident reset unconfirmed",
                          duplicate_prefix, false);
            for (bool confirmed : {false, true})
                reject_second(unknown, last ? unknown.size() : calls.size(),
                              "undeclared generated tool", prefix, confirmed);
        }
        if (!stream) {
            simdjson::dom::parser parser;
            const auto message = parser.parse(answer).value()["choices"].at(0)["message"].value();
            history = user + "," + simdjson::minify(message) +
                R"(,{"role":"tool","tool_call_id":"000000002","content":"second"},
                    {"role":"tool","tool_call_id":"000000001","content":"first"},
                    {"role":"user","content":"What was in a?"})";
        }
        auto expected = prompt;
        expected.insert(expected.end(), calls.begin(), calls.end());
        expected.insert(expected.end(), {7, 11441, 8, 7, 18070, 8, 3, 14603, 2117, 1320, 1263, 1063, 4});
        check(expected.size() == 108);
        {
            // T48-3399 used a different prompt from the short fixture.
            // Simulate the 188 hidden IDs, not the model's actual output.
            const std::string original = R"({"role":"user","content":"Use the read tool twice, once for path a and once for path b. Make both calls now."})";
            auto payload = [&](const std::string& messages, bool streaming) {
                return R"({"model":"Nano","messages":[)" + messages + R"(],"tools":)" +
                       tools + R"(,"stream":)" + (streaming ? "true" : "false") + "}";
            };
            const auto body_in = payload(original, stream);
            const auto initial = codec.encode(parse_chat_request(body_in, 208));
            check(initial.size() == 92 && history.starts_with(user));
            auto follow_ids = initial;
            follow_ids.insert(follow_ids.end(), expected.begin() + 76, expected.end());
            const auto follow_messages = original + history.substr(user.size());
            const auto follow_body = payload(follow_messages, stream);
            check(follow_ids.size() == 124 && follow_ids == codec.encode(parse_chat_request(follow_body, 208)));
            std::vector<int> generated(188, 1120);
            generated.front() = 34;
            generated.back() = 35;
            generated.insert(generated.end(), calls.begin(), calls.end());
            check(generated.size() == 207);
            auto response_head = [](bool sse) {
                const std::string status = "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: ";
                return status + (sse ? "text/event-stream" : "application/json") + "\r\n\r\n";
            };
            auto replay_original = [&](std::size_t limit, bool confirmed, bool follow_stream,
                                       std::string malformed = {}, bool switch_retry = false) {
                const bool limited = limit < generated.size();
                const bool done = limit <= generated.size();
                const auto consumed = std::min(limit, generated.size());
                const std::vector<int> tokens(generated.begin(), generated.begin() + consumed);
                const auto turn = transcript(tokens, malformed.empty()
                        ? (done == confirmed ? "done" : "cancelled") : malformed);
                const auto retry_turn = limited ? transcript(generated, "done") : std::string{};
                std::istringstream replies(turn + retry_turn + transcript({11441, 2}, "cancelled"));
                std::ostringstream sent;
                ResidentChatStep engine(replies, sent);
                Pair pair;
                pair.send_request(frame(body_in));
                const ChatEndpoint long_turn{"Nano", 2048, limit, 4096};
                bool failed = false;
                try { bench::serve_resident_http(pair.fd[0], long_turn, "id", 1, engine, codec); }
                catch (const std::runtime_error& e) {
                    check(std::string_view(e.what()) ==
                          "resident reset unconfirmed; cancellation unconfirmed");
                    failed = true;
                }
                std::string line = std::to_string(limit);
                for (int id : initial) line += " " + std::to_string(id);
                auto commands = line + "\n" + action_lines(consumed, limit);
                check(failed != confirmed && engine.slot.ready() == confirmed && !engine.slot.active());
                // At 206 both argument objects are complete but EOS has
                // not arrived. A clean reset must still report length.
                const auto received = body(pair);
                check(received == expected_calls(false, confirmed, generated.size() - consumed));
                if (confirmed)
                    check(received.find(limited ? R"("finish_reason":"length")" :
                                                  R"("finish_reason":"tool_calls")") != received.npos);
                check(sent.str() == commands && replies.tellg() == std::streamoff(turn.size()));
                if (!confirmed) {
                    Pair blocked;
                    blocked.send_request(frame(follow_body));
                    bool refused = false;
                    try { bench::serve_resident_http(blocked.fd[0], long_turn, "id", 1, engine, codec); }
                    catch (const std::logic_error&) { refused = true; }
                    check(refused && blocked.read_until().empty() && sent.str() == commands);
                    check(replies.tellg() == std::streamoff(turn.size()));
                    return;
                }

                // A length stop is not permission to execute the calls, even
                // with both objects closed. Retry the original prompt through
                // EOS in the same slot before admitting any tool results.
                if (limited) {
                    const bool retry_stream = stream != switch_retry;
                    Pair repeat;
                    repeat.send_request(frame(payload(original, retry_stream)));
                    const ChatEndpoint full_turn{"Nano", 2048, generated.size(), 4096};
                    bench::serve_resident_http(repeat.fd[0], full_turn, "id", 1, engine, codec);
                    std::string full_line = std::to_string(generated.size());
                    for (int id : initial) full_line += " " + std::to_string(id);
                    commands += full_line + "\n" + action_lines(generated.size(), generated.size());
                    const auto full = expected_calls(false, true, 0,
                            switch_retry ? Attempt::cross_format : Attempt::original);
                    check(repeat.read_until() == response_head(retry_stream) + full);
                    check(engine.slot.ready() && sent.str() == commands &&
                          replies.tellg() == std::streamoff(turn.size() + retry_turn.size()));
                }

                // Reject the 124-ID follow-up one position over context.
                // Its queued answer must survive for the exact-fit retry.
                const auto room = 2048 - follow_ids.size();
                auto submit = [&](Pair& target, std::size_t budget, const std::string& request_body) {
                    target.send_request(frame(request_body));
                    const ChatEndpoint next{"Nano", 2048, budget, 4096};
                    bench::serve_resident_http(target.fd[0], next, "id", 1, engine, codec);
                };
                auto reject = [&](const std::string& invalid, std::size_t budget) {
                    Pair bad;
                    submit(bad, budget, invalid);
                    check(bad.read_until() ==
                          "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
                    check(engine.slot.ready() && sent.str() == commands &&
                          replies.tellg() == std::streamoff(turn.size() + retry_turn.size()));
                };
                reject(follow_body, room + 1);
                // Keep room for the entire prompt. Reusing the first result's
                // ID or returning a foreign ID must fail before generation.
                const auto last = follow_body.rfind(R"({"role":"tool","tool_call_id":"000000001")");
                const auto end = follow_body.find("},", last);
                check(last != follow_body.npos && end != follow_body.npos);
                auto incomplete = follow_body;
                incomplete.erase(last, end + 2 - last);
                reject(incomplete, room);
                // Two spellings of the same field may not redirect a
                // result to the wrong tool, even if one ID is correct.
                auto ambiguous = follow_body;
                ambiguous.insert(last + 1, R"("tool_call_\u0069d":"000000002",)");
                reject(ambiguous, room);
                for (char wrong : {'2', '3'}) {
                    auto mismatched = follow_body;
                    mismatched.at(mismatched.find("000000001", last) + 8) = wrong;
                    reject(mismatched, room);
                }
                Pair retry;
                submit(retry, room, payload(follow_messages, follow_stream));
                ChatResponse follow("id", "Nano", 1, follow_stream);
                auto bytes = follow.start();
                bytes += follow.text("first");
                bytes += follow.finish();
                check(retry.read_until() == response_head(follow_stream) + bytes);
                check(engine.slot.ready() && !engine.slot.active());
                std::string next_line = std::to_string(room);
                for (int id : follow_ids) next_line += " " + std::to_string(id);
                check(sent.str() == commands + next_line + "\nnext\ncancel\n" &&
                      replies.peek() == std::char_traits<char>::eof());
            };
            for (std::size_t limit : {205, 206, 207, 208}) {
                replay_original(limit, false, stream);
                // Extra bytes after a plausible terminal word must never
                // authorize the already queued retry or tool follow-up.
                replay_original(limit, false, stream, limit <= generated.size()
                        ? std::string("done\0ok", 7) : std::string("cancel\0ed", 9));
                for (bool follow_stream : {false, true}) {
                    replay_original(limit, true, follow_stream);
                    if (limit < generated.size())
                        replay_original(limit, true, follow_stream, {}, true);
                }
            }
            // Both calls have decoded and the worker has acknowledged the
            // reset, but the client vanishes before the terminal write.
            // A second drain would consume the next launcher's first ID.
            // Give the lost answer distinct arguments, leaving both the
            // 92-ID prompt and the successful retry unchanged. Reusing its
            // paths would otherwise be invisible even with a fresh header.
            auto lost_ids = generated;
            const auto start = lost_ids.size() - calls.size();
            check(lost_ids[start + 7] == 1097 && lost_ids[start + 16] == 1098);
            std::swap(lost_ids[start + 7], lost_ids[start + 16]);
            // A retry may change max_tokens on the same endpoint. Crossing
            // the EOS boundary must also change the worker reset protocol.
            for (auto [limit, retry_limit] : {std::pair{207u, 207u}, {208u, 208u},
                                             {207u, 208u}, {208u, 207u}}) {
                const bool changed = limit != retry_limit;
                const ChatEndpoint turn{"Nano", 2048, changed ? 208u : limit, 4096};
                auto request = [&](bool sse, unsigned budget) {
                    auto body = payload(original, sse);
                    if (changed) body.insert(1, R"("max_tokens":)" + std::to_string(budget) + ",");
                    return frame(body);
                };
                const auto reply = transcript(lost_ids, limit == 207 ? "done" : "cancelled");
                const auto retry_reply = transcript(generated, retry_limit == 207 ? "done" : "cancelled");
                std::istringstream replies(reply + retry_reply + transcript({11441, 2}, "cancelled"));
                std::ostringstream sent;
                ResidentChatStep engine(replies, sent);
                auto command = [&](const std::vector<int>& ids, std::size_t count, std::size_t budget) {
                    auto line = std::to_string(budget);
                    for (int id : ids) line += " " + std::to_string(id);
                    return line + "\n" + action_lines(count, budget);
                };
                const auto original_action = command(initial, generated.size(), limit);
                const auto both = original_action + command(initial, generated.size(), retry_limit);
                const auto prefix = response_head(stream) + expected_calls(false, false, 0, Attempt::lost);
                Pair lost, retry, result;
                lost.send_request(request(stream, limit));
                bool failed = false;
                try {
                    bench::with_resident_codec(engine, codec, [&](auto encode, auto generate) {
                        serve_chat_http(lost.fd[0], turn, "lost", 0, engine, encode,
                            [&](const auto& ids, auto count, ChatDelivery& events) {
                                const bool truncated = generate(ids, count, events);
                                check(!truncated && sent.str() == original_action &&
                                      replies.tellg() == std::streamoff(reply.size()));
                                check(lost.read_until(prefix) == prefix);
                                lost.expect_quiet();
                                check(::close(lost.fd[1]) == 0);
                                lost.fd[1] = -1;
                                return truncated;
                            });
                    });
                } catch (const std::system_error& e) {
                    check_disconnect(e, true);
                    failed = true;
                }
                check(failed && lost.fd[1] == -1 && engine.slot.ready() && !engine.slot.active());
                check(sent.str() == original_action && replies.tellg() == std::streamoff(reply.size()));
                retry.send_request(request(!stream, retry_limit));
                bench::serve_resident_http(retry.fd[0], turn, "id", 1, engine, codec);
                check(retry.read_until() == response_head(!stream) +
                      expected_calls(false, true, 0, Attempt::cross_format));
                check(engine.slot.ready() && !engine.slot.active() && sent.str() == both &&
                      replies.tellg() == std::streamoff(reply.size() + retry_reply.size()));
                result.send_request(frame(follow_body));
                bench::serve_resident_http(result.fd[0], turn, "follow", 2, engine, codec);
                ChatResponse follow("follow", "Nano", 2, stream);
                auto bytes = follow.start();
                bytes += follow.text("first");
                bytes += follow.finish();
                check(result.read_until() == response_head(stream) + bytes && engine.slot.ready() && !engine.slot.active());
                check(sent.str() == both + command(follow_ids, 2, turn.output_limit) &&
                      replies.peek() == std::char_traits<char>::eof());
            }
        }
        serve(follow, history);
        ChatResponse ref("id", "Nano", 1, stream);
        auto text = ref.start();
        text += ref.text("a");
        text += ref.finish();
        check(prompt == expected && body(follow) == text && worker.slot.ready());
        verify_actions(2, text);
        {
            // A prompt rejected after tokenization must leave the same
            // launcher's next reply and generated call ID untouched.
            const ChatEndpoint full{"Nano", 2048, 2048, 4096};
            const auto budget = full.context - expected.size();
            std::istringstream replies(transcript(split, "cancelled"));
            std::ostringstream sent;
            ResidentChatStep engine(replies, sent);
            auto submit = [&](Pair& pair, std::size_t limit) {
                pair.send_request(frame(R"({"model":"Nano","max_tokens":)" + std::to_string(limit) +
                    R"(,"messages":[)" + history + R"(],"tools":)" + tools + R"(,"stream":)" +
                    (stream ? "true" : "false") + "}"));
                bench::serve_resident_http(pair.fd[0], full, "id", 1, engine, codec);
            };
            Pair overflow, exact;
            submit(overflow, budget + 1);
            check(overflow.read_until() ==
                  "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
            check(engine.slot.ready() && !engine.slot.active() && sent.str().empty() && replies.tellg() == 0);
            submit(exact, budget);
            check(body(exact) == expected_calls(true, true) && engine.slot.ready() && !engine.slot.active());
            check(sent.str() == prompt_line(budget) + action_lines(split.size(), budget) &&
                  replies.peek() == std::char_traits<char>::eof());
        }
        {
            // Early EOS still requires cancelled. A stray done cannot
            // authorize the final text event or consume a queued tool turn.
            const auto malformed = transcript({1097, 2}, "done");
            std::istringstream replies(malformed + transcript(split, "cancelled"));
            std::ostringstream sent;
            ResidentChatStep engine(replies, sent);
            Pair rejected, blocked;
            rejected.send_request(request_wire);
            bool failed = false;
            try { bench::serve_resident_http(rejected.fd[0], endpoint, "id", 1, engine, codec); }
            catch (const std::runtime_error&) { failed = true; }
            check(failed && !engine.slot.ready() && !engine.slot.active());
            ChatResponse unfinished("id", "Nano", 1, stream);
            auto prefix = unfinished.start();
            prefix += unfinished.text("a");
            check(body(rejected) == prefix);
            blocked.send_request(request_wire);
            bool refused = false;
            try { bench::serve_resident_http(blocked.fd[0], endpoint, "id", 1, engine, codec); }
            catch (const std::logic_error&) { refused = true; }
            check(refused && blocked.read_until().empty() && sent.str() == launch(2));
            check(replies.tellg() == std::streamoff(malformed.size()));
        }
        if (stream) {
            // After the reversed tool results the answer is plain text.
            // Disconnect between two visible pieces and replay the same
            // 108-token prompt without carrying over any text or tool ID.
            std::istringstream replies(transcript({1097, 1098}, "cancelled") +
                                       transcript({1097, 1098, 2}, "cancelled"));
            std::ostringstream sent;
            ResidentChatStep engine(replies, sent);
            Pair lost, retry;
            ChatResponse answer("id", "Nano", 1, true);
            auto bytes = answer.start();
            bytes += answer.text("a");
            auto dropping = codec;
            dropping.piece = [&](unsigned rank) {
                if (rank == 1098 - 1000) {
                    check(lost.read_until(bytes).starts_with("HTTP/1.1 200 OK\r\n"));
                    lost.expect_quiet();
                    check(::close(lost.fd[1]) == 0);
                    lost.fd[1] = -1;
                }
                return codec.piece(rank);
            };
            lost.send_request(request_wire);
            bool failed = false;
            try { bench::serve_resident_http(lost.fd[0], endpoint, "id", 1, engine, dropping); }
            catch (const std::system_error&) { failed = true; }
            check(failed && lost.fd[1] == -1 && engine.slot.ready() && sent.str() == launch(2));
            retry.send_request(request_wire);
            bench::serve_resident_http(retry.fd[0], endpoint, "id", 1, engine, codec);
            bytes += answer.text("b");
            bytes += answer.finish();
            check(body(retry) == bytes && engine.slot.ready() && !engine.slot.active());
            check(sent.str() == launch(2) + launch(3) && replies.peek() == std::char_traits<char>::eof());
        }
        // Replaying the history must skip both previous call IDs.
        serve(divided, history);
        check(prompt == expected && body(divided) == expected_calls(true, true) && worker.slot.ready());
        verify_actions(split.size(), expected_calls(true, true));
        {
            // Exhaust the text budget without EOS. The same launcher must
            // accept a longer tool turn with no text or length flag left over.
            std::istringstream replies(transcript({1097}, "done") + transcript(split, "cancelled"));
            std::ostringstream sent;
            ResidentChatStep engine(replies, sent);
            Pair limited, tool;
            limited.send_request(frame(R"({"model":"Nano","max_tokens":1,"messages":[)" +
                history + R"(],"tools":)" + tools + R"(,"stream":)" + (stream ? "true" : "false") + "}"));
            bench::serve_resident_http(limited.fd[0], endpoint, "id", 1, engine, codec);
            ChatResponse limited_text("id", "Nano", 1, stream);
            auto bytes = limited_text.start();
            bytes += limited_text.text("a");
            bytes += limited_text.finish(true);
            check(body(limited) == bytes && engine.slot.ready() && sent.str() == prompt_line(1));
            tool.send_request(request_wire);
            bench::serve_resident_http(tool.fd[0], endpoint, "id", 1, engine, codec);
            check(body(tool) == expected_calls(true, true) && engine.slot.ready());
            check(sent.str() == prompt_line(1) + launch(split.size()) &&
                  replies.peek() == std::char_traits<char>::eof());
        }
        enum class Drop { first_argument, second_argument, second_name };
        auto interrupted_tool = [&](Drop at, bool final, bool confirmed, bool retry_stream) {
            // Disconnect with two pending bytes of 你, or during the second
            // tool name so [ARGS] fails to publish its ID. Only done can
            // clear the slot; with steps left we need cancel/cancelled.
            // At index one, an entire earlier call has already been sent.
            // A retry must start again at index zero and ID 000000003.
            const unsigned index = at == Drop::first_argument ? 0 : 1;
            const bool name = at == Drop::second_name;
            std::vector<int> partial;
            if (index) partial.insert(partial.end(), calls.begin(), calls.begin() + 9);
            partial.insert(partial.end(), split.begin(), split.begin() + (name ? 6 : 13));
            const auto budget = final ? partial.size() : partial.size() + 6;
            const ChatEndpoint first{"Nano", 2048, budget, 4096};
            const auto first_actions = prompt_line(budget) + action_lines(partial.size(), budget);
            const auto first_turn = transcript(partial, confirmed == final ? "done" : "cancelled");
            std::istringstream replies(first_turn + transcript(split, "cancelled"));
            std::ostringstream sent;
            ResidentChatStep engine(replies, sent);
            Pair lost, retry;
            lost.send_request(request_wire);
            auto dropping = codec;
            dropping.piece = [&](unsigned rank) {
                if (rank == (name ? 1100 : 1160) - 1000) {
                    ChatResponse prefix("id", "Nano", 1, true);
                    auto bytes = prefix.start();
                    if (index) {
                        bytes += prefix.tool("000000003", "read");
                        for (auto part : {"{\"", "path", "\":", " \"", "a", "\"}"})
                            bytes += prefix.arguments(0, part);
                    }
                    if (!name) {
                        bytes += prefix.tool(index ? "000000004" : "000000003", "read");
                        for (auto part : {"{\"", "path", "\":", " \""})
                            bytes += prefix.arguments(index, part);
                    }
                    check(lost.read_until(bytes).starts_with("HTTP/1.1 200 OK\r\n"));
                    lost.expect_quiet();
                    check(::close(lost.fd[1]) == 0);
                    lost.fd[1] = -1;
                }
                return codec.piece(rank);
            };
            bool failed = false;
            try { bench::serve_resident_http(lost.fd[0], first, "id", 1, engine, dropping); }
            catch (const std::system_error& e) {
                check_disconnect(e, confirmed);
                failed = true;
            }
            check(failed && lost.fd[1] == -1 && engine.slot.ready() == confirmed && !engine.slot.active());
            check(sent.str() == first_actions && replies.tellg() == std::streamoff(first_turn.size()));
            retry.send_request(retry_stream ? request_wire :
                frame(R"({"model":"Nano","messages":[)" + history +
                      R"(],"tools":)" + tools + R"(,"stream":false})"));
            if (!confirmed) {
                bool refused = false;
                try { bench::serve_resident_http(retry.fd[0], endpoint, "id", 1, engine, codec); }
                catch (const std::logic_error&) { refused = true; }
                check(refused && retry.read_until().empty() && sent.str() == first_actions);
                check(replies.tellg() == std::streamoff(first_turn.size()));
                return;
            }
            bench::serve_resident_http(retry.fd[0], endpoint, "id", 1, engine, codec);
            if (retry_stream) {
                check(body(retry) == expected_calls(true, true));
            } else {
                // No SSE bytes, partially sent argument or earlier ID may
                // precede the single complete JSON response on the new socket.
                ChatResponse json("id", "Nano", 1, false);
                json.start();
                json.tool("000000003", "read");
                json.arguments(0, R"({"path": "你"})");
                check(body(retry) == json.finish());
            }
            check(engine.slot.ready() && !engine.slot.active());
            check(sent.str() == first_actions + launch(split.size()));
            check(replies.peek() == std::char_traits<char>::eof());
        };
        if (stream) {
            for (auto at : {Drop::first_argument, Drop::second_argument, Drop::second_name})
                for (bool final : {false, true})
                    for (bool confirmed : {false, true})
                        for (bool retry_stream : {false, true})
                            interrupted_tool(at, final, confirmed, retry_stream);
        }
        // A wrong reset cannot publish tool_calls, [DONE] or buffered JSON.
        bool rejected = false;
        try { serve(broken, history); }
        catch (const std::runtime_error&) { rejected = true; }
        check(rejected && !worker.slot.ready() && body(broken) == expected_calls(true, false));
        verify_actions(split.size(), expected_calls(true, false), false);
        check(ids.peek() == std::char_traits<char>::eof());
        check(launch_ids.peek() == std::char_traits<char>::eof());
    }
}

// The literal tool marker in a user's message is plain text. The matching
// control ID from a text-only worker must instead abort the open response.
void tool_boundary(const bench::ChatCodec& codec, bool stream) {
    const ChatEndpoint endpoint{"Nano", 128, 8, 1024};
    const std::string literal = "[TOOL_CALLS][ARGS][CALL_ID]";
    std::istringstream ids("34\n1120\n35\n9\ncancelled\n"
                           "1097\n2\ncancelled\n"
                           "34\n1120\n9\ndone\n");
    std::ostringstream actions;
    ResidentChatStep worker(ids, actions, 8);
    unsigned encoded = 0;
    auto serve = [&](Pair& pair) {
        pair.send_request(request(stream, "", 0, 8, literal));
        serve_chat_http(pair.fd[0], endpoint, "id", 1, worker,
            [&](const ChatRequest& req) {
                ++encoded;
                return codec.encode(req);
            },
            [&](const auto& prompt, auto count, ChatDelivery& slot) {
                check(prompt.size() > 15 && prompt[13] == 3 && prompt.back() == 4);
                std::string text;
                for (std::size_t i = 14; i + 1 < prompt.size(); ++i) {
                    check(prompt[i] >= 1000);
                    text += codec.piece(prompt[i] - 1000);
                }
                check(text == literal);
                return worker.generate(count, codec.decoder(slot));
            });
    };
    auto response = [&](Pair& pair, const std::string& expected) {
        const auto wire = pair.read_until();
        const auto end = wire.find("\r\n\r\n");
        check(wire.starts_with("HTTP/1.1 200 OK\r\nConnection: close\r\n") && end != wire.npos);
        check(wire.substr(end + 4) == expected);
    };
    Pair rejected, retry, unconfirmed, blocked;
    ChatResponse ref("id", "Nano", 1, stream);
    const auto start = ref.start();
    bool failed = false;
    try { serve(rejected); }
    catch (const std::invalid_argument&) { failed = true; }
    check(failed && worker.slot.ready() && actions.str() == "next\nnext\nnext\ncancel\n");
    response(rejected, start);

    actions.str("");
    serve(retry);
    auto expected = start + ref.text("a");
    expected += ref.finish();
    response(retry, expected);
    check(worker.slot.ready() && actions.str() == "next\ncancel\n");

    // A bad cancellation ack must poison the slot even inside [THINK].
    actions.str("");
    failed = false;
    try { serve(unconfirmed); }
    catch (const std::runtime_error&) { failed = true; }
    check(failed && !worker.slot.ready() && !worker.slot.active());
    response(unconfirmed, start);
    failed = false;
    try { serve(blocked); }
    catch (const std::logic_error&) { failed = true; }
    check(failed && encoded == 3 && blocked.read_until().empty());
    check(actions.str() == "next\nnext\ncancel\n" && ids.peek() == std::char_traits<char>::eof());
}

// Replay resident protocol bytes on a socket pair with the pinned vocabulary.
// No model or listening socket is needed. A cancelled request ends mid-codepoint.
void tekken(const bench::ChatCodec& codec, bool stream) {
    const std::vector<int> prompt{1, 36, 3745, 69242, 1322, 7435, 1719, 1449,
                                  1557, 1418, 34037, 23665, 37, 3, 93159, 4};
    ChatEndpoint endpoint{"Nano", prompt.size() + 8, 8, 1024};
    std::string transcript = "1229\n1\ncancelled\n"
                             "34\n1120\ncancelled\n"
                             "1229\n1165\n1189\n2\ncancelled\n";
    if (stream) transcript += "1229\n1165\n1189\ncancelled\n";
    std::istringstream ids(transcript + "34\n1120\n35\n1229\n1165\n1189\n2\ncancelled\n");
    std::ostringstream actions;
    ResidentChatStep worker(ids, actions, 8);
    auto run = [&](Pair& pair, unsigned count = 8, bool disconnect = false) {
        pair.send_request(request(stream, "", 0, count, "你好"));
        serve_chat_http(pair.fd[0], endpoint, "id", 1, worker, codec.encode,
            [&](const auto& encoded, auto limit, ChatDelivery& slot) {
                check(encoded == prompt && limit == count);
                auto decode = codec.decoder(slot);
                return worker.generate(limit, [&](unsigned token) {
                    const bool stop = decode(token);
                    if (disconnect && token == 1229) {
                        // Close the peer after only the first byte of 好.
                        ChatResponse ref("id", "Nano", 1, true);
                        check(pair.read_until(ref.start()).starts_with("HTTP/1.1 200 OK\r\n"));
                        check(::close(pair.fd[1]) == 0);
                        pair.fd[1] = -1;
                    }
                    return stop;
                });
            });
    };
    auto body = [](Pair& pair) {
        auto wire = pair.read_until();
        const auto end = wire.find("\r\n\r\n");
        check(wire.starts_with("HTTP/1.1 200 OK\r\n") && end != wire.npos);
        return wire.substr(end + 4);
    };
    Pair oversized, broken, truncated, visible, retry;
    --endpoint.context;
    run(oversized);
    ++endpoint.context;
    check(oversized.read_until() ==
          "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    check(actions.str().empty() && ids.tellg() == 0 && worker.slot.ready());
    bool rejected = false;
    try { run(broken); }
    catch (const std::invalid_argument&) { rejected = true; }
    ChatResponse ref("id", "Nano", 1, stream);
    auto expected = ref.start();
    check(rejected && body(broken) == expected && worker.slot.ready());
    check(actions.str() == "next\ncancel\n");

    // Exhaust the client budget inside the hidden span. The next reply
    // begins directly with visible text and must not inherit that state.
    run(truncated, 2);
    ChatResponse hidden("id", "Nano", 1, stream);
    auto empty = hidden.start();
    empty += hidden.finish(true);
    check(body(truncated) == empty && worker.slot.ready());
    check(actions.str() == "next\ncancel\nnext\ncancel\n");
    run(visible);
    expected += ref.text("好");
    expected += ref.finish();
    check(body(visible) == expected && worker.slot.ready());
    check(actions.str() == "next\ncancel\nnext\ncancel\nnext\nnext\nnext\ncancel\n");
    if (stream) {
        actions.str("");
        Pair lost;
        bool failed = false;
        try { run(lost, 8, true); }
        catch (const std::system_error&) { failed = true; }
        check(failed && lost.fd[1] == -1 && worker.slot.ready());
        check(actions.str() == "next\nnext\ncancel\n");
    }
    actions.str("");
    run(retry);
    check(body(retry) == expected && worker.slot.ready());
    check(actions.str() == "next\nnext\nnext\nnext\nnext\nnext\ncancel\n");
    check(ids.peek() == std::char_traits<char>::eof());
}
#endif
} // namespace

int main(int argc, char** argv) {
#ifdef KESTREL_CHAT_TEKKEN
    check(argc <= 2);
    if (argc == 2) {
        const auto codec = bench::make_chat_codec(argv[1]);
        pinned_tools(codec);
        tekken(codec, false);
        tekken(codec, true);
        tool_boundary(codec, false);
        tool_boundary(codec, true);
    }
#else
    (void)argv;
    check(argc == 1);
#endif
    replay(true);
    replay(false);
    tool_roundtrip(true);
    tool_roundtrip(false);
    incremental_text();
    incremental_tools();
    stalled_tool_reader();
    resident(true);
    resident(false);
}
