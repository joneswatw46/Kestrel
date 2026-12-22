#include "chat_http.hpp"

#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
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
};

std::string request(bool stream, std::string extra = {}, std::size_t size = 0) {
    std::string body =
        R"({"model":"Nano","messages":[{"role":"user","content":"搜尋"}],"max_tokens":8,"stream":)" +
        std::string(stream ? "true" : "false") + "}";
    if (size) {
        check(size >= body.size());
        body.insert(0, size - body.size(), ' ');
    }
    return "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Type: application/json\r\n" +
           extra + "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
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
    auto truncated = request(stream);
    truncated.pop_back();
    auto no_host = request(stream);
    constexpr std::string_view host = "Host: local\r\n";
    no_host.erase(no_host.find(host), host.size());
    for (const auto& bad : {request(stream, "Content-Length: 1\r\n"),
                            request(stream, "Transfer-Encoding: chunked\r\n"),
                            request(stream, "Bad Name: x\r\n"),
                            request(stream, "Content-Length : 9\r\n"),
                            request(stream, "hOsT: another\r\n"),
                            request(stream, "", endpoint.body_limit + 1), no_host, truncated}) {
        Pair pair;
        pair.send_request(bad);
        check(::shutdown(pair.fd[1], SHUT_WR) == 0);
        serve(pair, false);
        const auto reply = pair.read_until();
        check(reply == "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
        check(!encoded && !submitted && !completed && !cancelled && slot.ready());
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
    retry.send_request(request(stream, "", endpoint.body_limit));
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
}
} // namespace

int main() {
    replay(true);
    replay(false);
}
