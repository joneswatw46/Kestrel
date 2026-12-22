#pragma once

#include "chat_endpoint.hpp"
#include <array>
#include <cerrno>
#include <sys/socket.h>
#include <system_error>

namespace kestrel::chat_http {

inline std::size_t write_some(int fd, std::string_view bytes) {
    for (;;) {
        const auto n = ::send(fd, bytes.data(), bytes.size(), MSG_NOSIGNAL);
        if (n > 0) return static_cast<std::size_t>(n);
        if (n < 0 && errno == EINTR) continue;
        throw std::system_error(n ? errno : EPIPE, std::generic_category(), "chat write");
    }
}

inline void write_all(int fd, std::string_view bytes) {
    while (!bytes.empty()) bytes.remove_prefix(write_some(fd, bytes));
}

inline std::string read_body(int fd, std::size_t limit) {
    constexpr std::size_t max_head = 16 * 1024;
    std::array<char, 4096> buf;
    std::string data;
    auto read = [&](std::size_t remaining) {
        ssize_t n;
        do {
            n = ::recv(fd, buf.data(), std::min(buf.size(), remaining), 0);
        } while (n < 0 && errno == EINTR);
        if (n < 0) throw std::system_error(errno, std::generic_category(), "chat read");
        if (!n) throw std::invalid_argument("truncated HTTP request");
        data.append(buf.data(), n);
    };
    std::size_t end;
    while ((end = data.find("\r\n\r\n")) == std::string::npos) {
        if (data.size() == max_head) throw std::invalid_argument("oversized HTTP header");
        read(max_head - data.size());
    }
    std::string_view head(data.data(), end + 2);
    auto line = [&] {
        auto pos = head.find("\r\n");
        auto field = head.substr(0, pos);
        if (pos == head.npos || field.find_first_of("\r\n") != field.npos)
            throw std::invalid_argument("invalid HTTP line");
        head.remove_prefix(pos + 2);
        return field;
    };
    if (line() != "POST /v1/chat/completions HTTP/1.1")
        throw std::invalid_argument("unsupported HTTP request");
    std::optional<std::size_t> length;
    bool host = false, json = false;
    auto lower = [](std::string_view s) {
        std::string text(s);
        for (char& c : text) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        return text;
    };
    while (!head.empty()) {
        auto field = line();
        for (unsigned char c : field)
            if ((c < 32 && c != '\t') || c == 127) throw std::invalid_argument("bad header byte");
        const auto colon = field.find(':');
        if (colon == field.npos || !colon) throw std::invalid_argument("bad header");
        auto key = lower(field.substr(0, colon));
        if (key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_") != key.npos)
            throw std::invalid_argument("invalid header name");
        auto value = field.substr(colon + 1);
        while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) value.remove_prefix(1);
        while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) value.remove_suffix(1);
        if (key == "host") {
            // Host carries the authority only. OWS around it was trimmed above.
            if (host || value.empty() || value.find_first_of(" \t/@?#") != value.npos)
                throw std::invalid_argument("bad host");
            host = true;
        } else if (key == "content-length") {
            std::size_t n;
            auto last = value.data() + value.size();
            auto [p, ec] = std::from_chars(value.data(), last, n);
            if (length || ec != std::errc{} || p != last || !n || n > limit)
                throw std::invalid_argument("bad HTTP body length");
            length = n;
        } else if (key == "content-type") {
            auto type = lower(value);
            if (json || (type != "application/json" && type != "application/json; charset=utf-8"))
                throw std::invalid_argument("bad content type");
            json = true;
        } else if (key == "transfer-encoding" || key == "expect" || key == "content-encoding") {
            throw std::invalid_argument("unsupported HTTP encoding or handshake");
        }
    }
    if (!length || !host || !json) throw std::invalid_argument("missing HTTP header");
    data.erase(0, end + 4);
    if (data.size() > *length) throw std::invalid_argument("pipelining unsupported");
    while (data.size() < *length) read(*length - data.size());
    // A frame ending on a read boundary can leave the next request queued.
    // Check what is already available without waiting for the peer to close.
    char extra;
    ssize_t n;
    do {
        n = ::recv(fd, &extra, 1, MSG_PEEK | MSG_DONTWAIT);
    } while (n < 0 && errno == EINTR);
    if (n > 0) throw std::invalid_argument("pipelining unsupported");
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK)
        throw std::system_error(errno, std::generic_category(), "chat read");
    return data;
}
} // namespace kestrel::chat_http

namespace kestrel {
// The isolated harness owns the connected descriptor, deadlines and close.
// One request per connection. Never append an error document to an open SSE.
template<class Engine, class Encode, class Generate>
void serve_chat_http(int fd, const ChatEndpoint& endpoint, std::string_view id,
                     std::int64_t created, Engine& slot, Encode encode, Generate generate) {
    bool opened = false;
    try {
        auto body = chat_http::read_body(fd, endpoint.body_limit);
        endpoint.serve("POST", "/v1/chat/completions", body, id, created, slot,
            std::move(encode), [&](std::string_view type) {
                opened = true;
                chat_http::write_all(fd, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: " +
                                         std::string(type) + "\r\n\r\n");
                return [fd](std::string_view b) { return chat_http::write_some(fd, b); };
            }, std::move(generate));
    } catch (const std::invalid_argument&) {
        if (opened) throw;
        chat_http::write_all(fd, "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    }
}
} // namespace kestrel
