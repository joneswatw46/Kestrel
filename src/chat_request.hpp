#pragma once

#include <simdjson.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace kestrel {

struct ChatMessage {
    struct Call {
        std::string id, name, arguments;
    };
    std::string role;
    std::optional<std::string> content;
    std::vector<Call> tool_calls;
    std::string tool_call_id;
    // Only mixed user messages use parts. Leave content disengaged so
    // text-only templates cannot silently drop an image.
    using Png = std::vector<std::uint8_t>;
    std::vector<std::variant<std::string, Png>> parts;
};

struct ChatRequest {
    std::string model;
    bool stream = false;
    std::uint64_t max_tokens = 0;
    std::vector<ChatMessage> messages;
    std::vector<std::string> tools; // JSON function definitions for the prompt template
    bool explicit_max_tokens = false; // Either supported wire spelling.
};

namespace chat_input {
using simdjson::dom::element;

// Schemas and argument objects have user-defined fields. Still reject
// ambiguous keys at every level, including objects inside arrays.
inline void fields(element value, std::initializer_list<std::string_view> allowed = {}) {
    if (!allowed.size() && !value.is_object()) {
        if (value.is_array())
            for (auto list = value.get_array().value(); auto child : list) fields(child);
        return;
    }
    std::set<std::string_view> seen;
    for (auto object = value.get_object().value(); auto [key, child] : object) {
        if (allowed.size() && std::find(allowed.begin(), allowed.end(), key) == allowed.end())
            throw std::invalid_argument("unsupported chat field");
        if (!seen.insert(key).second) throw std::invalid_argument("duplicate chat field");
        if (!allowed.size()) fields(child);
    }
}

inline std::string identifier(element value) {
    const auto text = value.get_string().value();
    if (text.empty()) throw std::invalid_argument("empty chat identifier");
    return std::string(text);
}

inline element function(element tool) {
    if (tool["type"].get_string().value() != "function")
        throw std::invalid_argument("unsupported tool type");
    return tool["function"].value();
}

inline void read_tools(element tools, ChatRequest& request) {
    std::set<std::string> names;
    for (auto list = tools.get_array().value(); auto tool : list) {
        fields(tool, {"type", "function"});
        const auto fn = function(tool);
        fields(fn, {"name", "description", "parameters"});
        if (!names.insert(identifier(fn["name"].value())).second)
            throw std::invalid_argument("duplicate tool name");
        if (auto desc = fn["description"]; !desc.error()) (void)desc.get_string().value();
        if (auto params = fn["parameters"]; !params.error()) {
            if (!params.value().is_object())
                throw std::invalid_argument("expected a tool parameter schema");
            fields(params.value());
        }
        request.tools.push_back(simdjson::minify(tool));
    }
}

inline ChatMessage::Call read_call(element call, simdjson::dom::parser& parser) {
    fields(call, {"id", "type", "function"});
    const auto fn = function(call);
    fields(fn, {"name", "arguments"});
    std::string args(fn["arguments"].get_string().value());
    auto parsed = parser.parse(args).value();
    if (!parsed.is_object()) throw std::invalid_argument("expected a tool argument object");
    fields(parsed);
    return {identifier(call["id"].value()), identifier(fn["name"].value()), std::move(args)};
}

inline ChatMessage::Png inline_png(element image) {
    fields(image, {"url"});
    auto data = image["url"].get_string().value();
    constexpr std::string_view header = "data:image/png;base64,";
    if (!data.starts_with(header)) throw std::invalid_argument("expected inline PNG");
    data.remove_prefix(header.size());
    if (data.empty() || data.size() % 4) throw std::invalid_argument("invalid PNG base64 length");
    const unsigned padding = data.ends_with("==") ? 2 : data.ends_with('=') ? 1 : 0;
    ChatMessage::Png bytes;
    bytes.reserve(data.size() / 4 * 3 - padding);
    data.remove_suffix(padding);
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    unsigned bits = 0, count = 0;
    for (char c : data) {
        const auto digit = alphabet.find(c);
        if (digit == std::string_view::npos) throw std::invalid_argument("invalid PNG base64");
        bits = (bits << 6) | static_cast<unsigned>(digit);
        count += 6;
        if (count >= 8) {
            count -= 8;
            bytes.push_back(static_cast<std::uint8_t>(bits >> count));
        }
    }
    if (bits & ((1u << count) - 1)) throw std::invalid_argument("noncanonical PNG base64");
    // The existing batch decoder validates PNG structure and pixel budgets.
    return bytes;
}

inline void user_parts(element content, ChatMessage& msg) {
    const auto parts = content.get_array().value();
    if (!parts.size()) throw std::invalid_argument("empty user content array");
    bool mixed = false;
    for (auto part : parts) {
        const auto type = part["type"].get_string().value();
        if (type == "text") {
            fields(part, {"type", "text"});
            msg.parts.emplace_back(std::string(part["text"].get_string().value()));
        } else if (type == "image_url") {
            fields(part, {"type", "image_url"});
            msg.parts.emplace_back(inline_png(part["image_url"].value()));
            mixed = true;
        } else {
            throw std::invalid_argument("unsupported user content part");
        }
    }
    if (!mixed) {
        // Adjacent text is tokenized together, including BPE merges across parts.
        msg.content.emplace();
        for (const auto& part : msg.parts) msg.content->append(std::get<std::string>(part));
        msg.parts.clear();
    }
}

inline void read_messages(element messages, ChatRequest& request) {
    std::set<std::string> pending, seen;
    simdjson::dom::parser arguments;
    for (auto list = messages.get_array().value(); auto item : list) {
        ChatMessage msg;
        msg.role = item["role"].get_string().value();
        if (msg.role != "tool" && !pending.empty())
            throw std::invalid_argument("missing tool result");
        if (msg.role == "tool") {
            fields(item, {"role", "content", "tool_call_id"});
            msg.tool_call_id = identifier(item["tool_call_id"].value());
            if (!pending.erase(msg.tool_call_id))
                throw std::invalid_argument("unmatched tool result");
        } else if (msg.role == "assistant") {
            fields(item, {"role", "content", "tool_calls"});
            if (auto calls = item["tool_calls"]; !calls.error()) {
                for (auto group = calls.get_array().value(); auto call : group) {
                    auto entry = read_call(call, arguments);
                    if (!seen.insert(entry.id).second)
                        throw std::invalid_argument("duplicate tool ID");
                    pending.insert(entry.id);
                    msg.tool_calls.push_back(std::move(entry));
                }
                if (msg.tool_calls.empty()) throw std::invalid_argument("empty tool calls");
            }
        } else if (msg.role == "user" || msg.role == "system") {
            fields(item, {"role", "content"});
        } else {
            throw std::invalid_argument("unsupported chat role");
        }
        auto content = item["content"];
        if (msg.role == "user" && !content.error() && content.is_array())
            user_parts(content.value(), msg);
        else if (msg.tool_calls.empty() || (!content.error() && !content.is_null()))
            msg.content.emplace(content.get_string().value());
        request.messages.push_back(std::move(msg));
    }
    if (request.messages.empty()) throw std::invalid_argument("empty messages");
    if (!pending.empty()) throw std::invalid_argument("missing tool result");
}
} // namespace chat_input

// The caller supplies the output ceiling and must still check the encoded
// prompt plus completion against the engine context before allocating a slot.
inline ChatRequest parse_chat_request(const std::string& body, std::uint64_t output_limit) {
    try {
        simdjson::dom::parser parser;
        auto root = parser.parse(body).value();
        chat_input::fields(root, {"model", "messages", "stream", "max_tokens",
                                  "max_completion_tokens", "tools"});
        ChatRequest request;
        request.model = chat_input::identifier(root["model"].value());
        if (auto stream = root["stream"]; !stream.error())
            request.stream = stream.get_bool().value();
        auto limit = root["max_completion_tokens"];
        if (auto legacy = root["max_tokens"]; !legacy.error()) {
            if (!limit.error()) throw std::invalid_argument("conflicting output limits");
            limit = legacy;
        }
        request.explicit_max_tokens = !limit.error();
        request.max_tokens = request.explicit_max_tokens ? limit.get_uint64().value() : output_limit;
        if (!request.max_tokens || request.max_tokens > output_limit)
            throw std::invalid_argument("invalid output limit");
        if (auto tools = root["tools"]; !tools.error())
            chat_input::read_tools(tools.value(), request);
        chat_input::read_messages(root["messages"].value(), request);
        return request;
    } catch (const simdjson::simdjson_error&) {
        throw std::invalid_argument("malformed chat request or invalid field type");
    }
}

} // namespace kestrel
