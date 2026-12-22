#pragma once

#include "chat_request.hpp"
#include <simdjson.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kestrel {

// One request, one choice. Supply complete UTF-8 fragments after detokenization.
// Each event returns bytes to write, or nothing until finish() in JSON mode.
class ChatResponse {
    struct Call {
        std::string id, name, args;
    };

    enum class State { initial, active, closed };
    State state_ = State::initial;
    bool stream_;
    std::string header_, content_;
    std::vector<Call> calls_;

    static std::string quote(std::string_view text) {
        if (!text.empty() && !simdjson::validate_utf8(text))
            throw std::invalid_argument("invalid UTF-8");
        constexpr char hex[] = "0123456789abcdef";
        std::string out = "\"";
        for (unsigned char c : text) {
            if (c < 0x20) {
                out += "\\u00";
                out += hex[c >> 4];
                out += hex[c & 15];
            } else {
                if (c == '"' || c == '\\') out += '\\';
                out += static_cast<char>(c);
            }
        }
        return out + '"';
    }

    void active() const {
        if (state_ != State::active) throw std::logic_error("inactive response");
    }

    std::string chunk(const std::string& delta, const std::string& reason = "null") const {
        if (!stream_) return {};
        return "data: " + header_ + R"("delta":)" + delta +
               R"(,"finish_reason":)" + reason + "}]}\n\n";
    }

    static std::string function(const Call& call) {
        return R"("id":)" + quote(call.id) + R"(,"type":"function","function":{"name":)" +
               quote(call.name) + R"(,"arguments":)" + quote(call.args) + "}";
    }

    std::string message() const {
        std::string result = R"({"role":"assistant","content":)";
        result += content_.empty() && !calls_.empty() ? "null" : quote(content_);
        if (!calls_.empty()) {
            result += R"(,"tool_calls":[)";
            for (std::size_t i = 0; i < calls_.size(); ++i) {
                if (i) result += ',';
                result += "{" + function(calls_[i]) + "}";
            }
            result += ']';
        }
        return result + "}";
    }

public:
    ChatResponse(std::string_view id, std::string_view model, std::int64_t created, bool stream)
        : stream_(stream) {
        if (id.empty() || model.empty() || created < 0)
            throw std::invalid_argument("invalid response metadata");
        header_ = R"({"id":)" + quote(id) + R"(,"model":)" + quote(model) +
                  R"(,"created":)" + std::to_string(created) + R"(,"object":)" +
                  (stream ? R"("chat.completion.chunk")" : R"("chat.completion")") +
                  R"(,"choices":[{"index":0,)";
    }

    ChatResponse(const ChatResponse&) = delete;
    ChatResponse& operator=(const ChatResponse&) = delete;

    std::string start() {
        if (state_ != State::initial) throw std::logic_error("response already started");
        auto bytes = chunk(R"({"role":"assistant"})");
        state_ = State::active;
        return bytes;
    }

    std::string text(std::string_view fragment) {
        active();
        if (!calls_.empty()) throw std::logic_error("unexpected text after tool calls");
        auto bytes = chunk(R"({"content":)" + quote(fragment) + "}");
        if (!stream_) content_ += fragment;
        return bytes;
    }

    // Introduce calls in index order. Arguments may subsequently interleave.
    std::string tool(std::string id, std::string name) {
        active();
        if (id.empty() || name.empty()) throw std::invalid_argument("missing tool metadata");
        for (const auto& call : calls_)
            if (call.id == id) throw std::invalid_argument("repeated tool ID");
        Call call{std::move(id), std::move(name), {}};
        auto bytes = chunk(R"({"tool_calls":[{"index":)" + std::to_string(calls_.size()) +
                           "," + function(call) + "}]}");
        calls_.push_back(std::move(call));
        return bytes;
    }

    std::string arguments(std::size_t index, std::string_view fragment) {
        active();
        if (index >= calls_.size()) throw std::invalid_argument("unknown tool index");
        auto bytes = chunk(R"({"tool_calls":[{"index":)" + std::to_string(index) +
                           R"(,"function":{"arguments":)" + quote(fragment) + "}}]}");
        calls_[index].args += fragment;
        return bytes;
    }

    void check_arguments(std::size_t index, simdjson::dom::parser& parser) const {
        active();
        if (index >= calls_.size()) throw std::invalid_argument("unknown tool index");
        auto parsed = parser.parse(calls_[index].args);
        if (parsed.error() || !parsed.value().is_object())
            throw std::invalid_argument("expected a tool argument object");
        // Completed calls must survive the same duplicate-key check as
        // tool history on the following request.
        chat_input::fields(parsed.value());
    }

    std::string finish(bool length_limit = false) {
        active();
        // Never signal a completed call with truncated or malformed arguments.
        // Schema checks and execution are separate from response framing.
        if (!length_limit && !calls_.empty()) {
            simdjson::dom::parser parser;
            for (std::size_t i = 0; i < calls_.size(); ++i) check_arguments(i, parser);
        }
        const std::string reason = length_limit ? R"("length")" :
                                   calls_.empty() ? R"("stop")" : R"("tool_calls")";
        auto bytes = stream_ ? chunk("{}", reason) + "data: [DONE]\n\n"
                             : header_ + R"("message":)" + message() +
                               R"(,"finish_reason":)" + reason + "}]}";
        state_ = State::closed;
        return bytes;
    }

    void cancel() {
        if (state_ == State::closed) throw std::logic_error("response already closed");
        state_ = State::closed;
        content_.clear();
        calls_.clear();
    }
};

} // namespace kestrel
