#include "tekken.hpp"
#include "chat_encode.hpp"
#include "image_prompt.hpp"
#include "plan.hpp"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <openssl/evp.h>
#include <simdjson.h>

#include <fstream>
#include <functional>
#include <memory>
#include <queue>
#include <set>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <unordered_map>

namespace bench {
namespace {
using std::string_view;
constexpr int first_id = 1000;
constexpr int vocabulary = 262144;

string token_bytes(string_view encoded) {
    // Compute the unpadded size independently of EVP's return convention.
    string bytes(encoded.size() / 4 * 3, '\0');
    auto size = bytes.size() - encoded.ends_with('=') - encoded.ends_with("==");
    int n = EVP_DecodeBlock(reinterpret_cast<unsigned char*>(bytes.data()),
                            reinterpret_cast<const unsigned char*>(encoded.data()),
                            static_cast<int>(encoded.size()));
    if (n < 0 || static_cast<size_t>(n) < size) throw std::runtime_error("invalid token bytes");
    bytes.resize(size);
    return bytes;
}

class Tekken {
    std::vector<string> pieces;
    std::unordered_map<string_view, int> ranks;
    std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> pattern{nullptr, pcre2_code_free};

    void merge(string_view word, std::vector<int>& ids) const {
        if (auto it = ranks.find(word); it != ranks.end()) {
            ids.push_back(it->second);
            return;
        }
        // Live byte boundaries form a linked list. Lower rank wins, then leftmost.
        const auto n = word.size();
        std::vector<size_t> prev(n + 1), next(n + 1);
        for (size_t i = 0; i < n; ++i) {
            prev[i + 1] = i;
            next[i] = i + 1;
        }
        using Pair = std::tuple<int, size_t, size_t, size_t>;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<>> pending;
        auto offer = [&](size_t i) {
            auto j = next[i];
            if (j == n) return;
            auto end = next[j];
            auto it = ranks.find(word.substr(i, end - i));
            if (it != ranks.end()) pending.emplace(it->second, i, j, end);
        };
        for (size_t i = 0; i < n; ++i) offer(i);
        while (!pending.empty()) {
            auto [rank, i, j, end] = pending.top();
            pending.pop();
            // A neighbouring merge may have invalidated either half.
            if (next[i] != j || next[j] != end) continue;
            next[j] = string_view::npos;
            next[i] = end;
            prev[end] = i;
            if (i) offer(prev[i]);
            offer(i);
        }
        for (size_t i = 0; i < n; i = next[i])
            ids.push_back(ranks.at(word.substr(i, next[i] - i)));
    }

public:
    explicit Tekken(const fs::path& path) {
        constexpr auto sha = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c";
        constexpr size_t size = 33528416;
        if (fs::file_size(path) != size) throw std::runtime_error("unexpected tekken.json size");
        Bytes bytes(size);
        std::ifstream in(path, std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(bytes.data()), size) || digest(bytes) != sha)
            throw std::runtime_error("tekken.json digest mismatch");

        simdjson::dom::parser parser;
        auto doc = parser.parse(bytes.data(), bytes.size()).value();
        auto config = doc["config"].value();
        auto vocab = doc["vocab"].get_array().value();
        if (config["version"].get_string().value() != "v15" ||
            config["default_num_special_tokens"].get_uint64().value() != first_id ||
            vocab.size() != vocabulary - first_id)
            throw std::runtime_error("unsupported Tekken configuration");
        auto regex = config["pattern"].get_string().value();
        int error;
        PCRE2_SIZE offset;
        pattern.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(regex.data()), regex.size(),
                                    PCRE2_UTF | PCRE2_UCP, &error, &offset, nullptr));
        if (!pattern) throw std::runtime_error("invalid Tekken pattern");

        // All string_views below point into stable, owned byte strings.
        pieces.reserve(vocab.size());
        ranks.reserve(vocab.size());
        for (auto entry : vocab) {
            auto rank = pieces.size();
            pieces.push_back(token_bytes(entry["token_bytes"].get_string().value()));
            if (entry["rank"].get_uint64().value() != rank ||
                !ranks.emplace(pieces.back(), first_id + static_cast<int>(rank)).second)
                throw std::runtime_error("invalid Tekken rank");
        }
    }

    string_view piece(unsigned rank) const { return pieces.at(rank); }

    void append(string_view text, std::vector<int>& ids) const {
        std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> match(
            pcre2_match_data_create_from_pattern(pattern.get(), nullptr), pcre2_match_data_free);
        if (!match) throw std::bad_alloc();
        for (size_t i = 0; i < text.size();) {
            // First match validates the whole UTF-8 subject. Subsequent starts are match ends.
            int result = pcre2_match(pattern.get(), reinterpret_cast<PCRE2_SPTR>(text.data()),
                                     text.size(), i, PCRE2_ANCHORED | (i ? PCRE2_NO_UTF_CHECK : 0),
                                     match.get(), nullptr);
            if (result <= 0) throw std::invalid_argument("invalid UTF-8 or unmatched Tekken input");
            auto end = pcre2_get_ovector_pointer(match.get())[1];
            if (end <= i) throw std::runtime_error("empty Tekken piece");
            merge(text.substr(i, end - i), ids);
            i = end;
        }
    }
};

std::vector<int> prefix_tokens(const Tekken& encoder, bool chat) {
    std::vector<int> prefix{1};
    if (chat) {
        prefix.push_back(36);
        encoder.append(R"({"reasoning_effort": "high"})", prefix);
        prefix.insert(prefix.end(), {37, 3});
    }
    return prefix;
}

// Match the pinned tool template's JSON separators without touching literal
// colons, commas, spaces or escaped quotes in strings.
string tool_json(simdjson::dom::element value) {
    const auto compact = simdjson::minify(value);
    string text;
    bool quoted = false;
    for (size_t i = 0; i < compact.size(); ++i) {
        const char c = compact[i];
        text += c;
        if (quoted && c == '\\') text += compact.at(++i);
        else if (c == '"') quoted = !quoted;
        else if (!quoted && (c == ':' || c == ',')) text += ' ';
    }
    return text;
}

// One user turn with declarations, optionally followed by one group of
// calls, its complete results and the next user turn. Tool IDs determine
// result order but do not appear in the pinned v15 prompt.
std::vector<int> tool_prompt(const Tekken& encoder, const std::vector<int>& prefix,
                             const kestrel::ChatRequest& request) try {
    namespace input = kestrel::chat_input;
    const auto& messages = request.messages;
    if (messages.empty()) throw std::invalid_argument("empty tool prompt");
    simdjson::dom::parser parser;
    std::set<string> names;
    string definitions = "[";
    for (const auto& raw : request.tools) {
        const auto tool = parser.parse(raw).value();
        input::fields(tool, {"type", "function"});
        const auto fn = input::function(tool);
        input::fields(fn, {"name", "description", "parameters"});
        if (!names.insert(input::identifier(fn["name"].value())).second)
            throw std::invalid_argument("duplicate tool declaration");
        const auto description = fn["description"].value();
        const auto parameters = fn["parameters"].value();
        if (!description.is_string() || !parameters.is_object())
            throw std::invalid_argument("expected described function with a parameter schema");
        input::fields(parameters);
        if (names.size() > 1) definitions += ", ";
        definitions += R"({"type": "function", "function": {"name": )" + tool_json(fn["name"].value()) +
                       R"(, "description": )" + tool_json(description) +
                       R"(, "parameters": )" + tool_json(parameters) + "}}";
    }
    definitions += ']';
    std::vector<int> ids{1, 5};
    encoder.append(definitions, ids);
    ids.push_back(6);
    ids.insert(ids.end(), prefix.begin() + 1, prefix.end()); // settings and first [INST]
    encoder.append(user_text(messages.front()), ids);
    ids.push_back(4);
    if (messages.size() == 1) return ids;

    const auto& reply = messages[1];
    if (reply.role != "assistant" || reply.content || !reply.tool_call_id.empty() ||
        reply.tool_calls.empty() || messages.size() != reply.tool_calls.size() + 3)
        throw std::invalid_argument("unsupported tool history");
    std::unordered_map<string_view, string_view> results;
    for (size_t i = 2; i + 1 < messages.size(); ++i) {
        const auto& result = messages[i];
        if (result.role != "tool" || !result.content || !result.tool_calls.empty() ||
            result.tool_call_id.empty() || !results.emplace(result.tool_call_id, *result.content).second)
            throw std::invalid_argument("invalid tool result");
    }
    for (const auto& call : reply.tool_calls) {
        if (!names.contains(call.name)) throw std::invalid_argument("undeclared tool");
        const auto args = parser.parse(call.arguments).value();
        if (!args.is_object()) throw std::invalid_argument("expected object arguments");
        input::fields(args);
        ids.push_back(9);
        encoder.append(call.name, ids);
        ids.push_back(32);
        encoder.append(tool_json(args), ids);
    }
    ids.push_back(image_eos);
    for (const auto& call : reply.tool_calls) {
        const auto result = results.find(call.id);
        if (result == results.end()) throw std::invalid_argument("missing tool result");
        ids.push_back(7);
        encoder.append(result->second, ids);
        ids.push_back(8);
        results.erase(result);
    }
    ids.push_back(3);
    encoder.append(user_text(messages.back()), ids);
    ids.push_back(4);
    return ids;
} catch (const simdjson::simdjson_error&) {
    throw std::invalid_argument("invalid tool definition or arguments");
}

kestrel::ImageLayout checked_layout(const DecodedImage& image) {
    const auto [w, h, channels, bytes] = image;
    if (w <= 0 || h <= 0 || (channels != 3 && channels != 4) ||
        uint64_t(w) * h * channels != bytes.size())
        throw std::invalid_argument("invalid decoded image");
    return kestrel::nano_image_layout(w, h);
}
} // namespace

std::function<bool(unsigned)> ChatCodec::decoder(kestrel::ChatDelivery& slot,
                                                  const kestrel::ChatRequest* request) const {
    std::set<string> allowed, used;
    if (request) {
        simdjson::dom::parser parser;
        for (const auto& raw : request->tools) {
            const auto fn = kestrel::chat_input::function(parser.parse(raw).value());
            allowed.insert(kestrel::chat_input::identifier(fn["name"].value()));
        }
        for (const auto& message : request->messages)
            for (const auto& call : message.tool_calls) used.insert(call.id);
    }
    // Tekken v15 can start a reply with [THINK] ... [/THINK]. As in
    // tests/vision_answer.py, only the visible body belongs to the user.
    enum class Phase { start, thinking, body, text, name, arguments, done };
    return [&slot, lookup = piece, phase = Phase::start, names = std::move(allowed),
            ids = std::move(used), serial = 0u, count = size_t{0}, name = string{}](unsigned id) mutable {
        if (phase == Phase::done) throw std::logic_error("token after EOS");
        if (id == 34 && phase == Phase::start) {
            phase = Phase::thinking;
        } else if (id == 35 && phase == Phase::thinking) {
            phase = Phase::body;
        } else if (id == 9 && !names.empty() &&
                   (phase == Phase::start || phase == Phase::body || phase == Phase::arguments)) {
            // A second marker makes the previous arguments final. Do not
            // publish another tool or let a later length stop mask them.
            if (phase == Phase::arguments) slot.check_arguments(count - 1);
            name.clear();
            phase = Phase::name;
        } else if (id == 32 && phase == Phase::name) {
            if (!names.contains(name)) throw std::invalid_argument("undeclared generated tool");
            // The pinned template omits external IDs. Generate a stable,
            // unique nine-character ID, skipping previous calls in this chat.
            string call;
            do {
                call = std::to_string(++serial);
                call.insert(0, 9 - call.size(), '0');
            } while (!ids.insert(call).second);
            slot.tool(std::move(call), name);
            ++count;
            phase = Phase::arguments;
        } else if (id == image_eos && (phase == Phase::text || phase == Phase::arguments)) {
            phase = Phase::done;
            return true;
        } else if (id < first_id || id >= vocabulary) {
            throw std::invalid_argument("unexpected Tekken chat token");
        } else if (phase == Phase::name) {
            name += lookup(id - first_id);
        } else if (phase == Phase::arguments) {
            slot.argument_bytes(count - 1, lookup(id - first_id));
        } else if (phase != Phase::thinking) {
            slot.token_bytes(lookup(id - first_id));
            phase = Phase::text;
        }
        return false;
    };
}

ChatCodec make_chat_codec(const fs::path& root) {
    auto encoder = std::make_shared<const Tekken>(root / "tekken.json");
    auto encode = [encoder, prefix = prefix_tokens(*encoder, true)](const kestrel::ChatRequest& request) {
        if (!request.tools.empty()) return tool_prompt(*encoder, prefix, request);
        const auto text = single_user_content(request);
        auto ids = prefix;
        encoder->append(text, ids);  // JSON strings may contain embedded NULs.
        ids.push_back(4);
        return ids;
    };
    return {std::move(encode), [encoder](unsigned rank) { return encoder->piece(rank); }};
}

std::function<std::vector<int>(const kestrel::ChatRequest&)>
make_chat_encoder(const fs::path& root) {
    return make_chat_codec(root).encode;
}

std::vector<std::vector<int>> encode_prompts(const fs::path& root, std::span<char*> prompts, bool chat) {
    Tekken encoder(root / "tekken.json");
    const auto prefix = prefix_tokens(encoder, chat);
    std::vector<std::vector<int>> rows;
    for (auto input : prompts) {
        auto& row = rows.emplace_back(prefix);
        encoder.append(input, row);
        if (chat) row.push_back(4);
    }
    return rows;
}

ImagePrompt encode_image_prompt(const fs::path& root, std::span<const Content> chunks,
                                ImageLimits limits) {
    ImagePrompt result;
    // The trailing-image rule applies independently to each user message.
    std::vector<bool> before_caption(chunks.size());
    size_t count = 0, in_turn = 0, last_image = string_view::npos;
    bool has_content = false;
    auto finish_turn = [&] {
        if (!has_content) throw std::invalid_argument("missing user message");
        if (in_turn == 1 && last_image != string_view::npos) before_caption[last_image] = true;
        in_turn = 0;
        last_image = string_view::npos;
        has_content = false;
    };
    for (size_t i = 0; i < chunks.size(); ++i) {
        const auto& chunk = chunks[i];
        if (const auto* image = std::get_if<DecodedImage>(&chunk)) {
            const auto layout = checked_layout(*image);
            const size_t bytes = 3 * layout.width * layout.height * sizeof(float);
            if (++count > limits.images || image->bytes.size() > limits.source_bytes ||
                bytes > limits.chw_bytes)
                throw std::length_error("image budget exceeded");
            limits.source_bytes -= image->bytes.size();
            limits.chw_bytes -= bytes;
            ++in_turn;
            last_image = i;
            has_content = true;
        } else if (const auto* reply = std::get_if<AssistantReply>(&chunk)) {
            if (reply->text.empty()) throw std::invalid_argument("empty assistant reply");
            finish_turn();
        } else if (!std::get<string_view>(chunk).empty()) {
            has_content = true;
            last_image = string_view::npos;
        }
    }
    if (!count) throw std::invalid_argument("missing image");
    finish_turn();

    const Tekken encoder(root / "tekken.json");
    auto& ids = result.tokens;
    ids = prefix_tokens(encoder, true);
    string pending;
    auto flush = [&] {
        if (!pending.empty()) encoder.append(pending, ids);
        pending.clear();
    };
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (const auto* text = std::get_if<string_view>(&chunks[i])) {
            pending.append(*text);
            continue;
        }
        if (const auto* reply = std::get_if<AssistantReply>(&chunks[i])) {
            flush();
            ids.push_back(4);  // End user message.
            encoder.append(reply->text, ids);
            ids.insert(ids.end(), {image_eos, 3});  // EOS and next user, without BOS or settings.
            if (ids.size() >= limits.tokens) throw std::length_error("image prompt too long");
            continue;
        }
        if (!before_caption[i]) flush();
        const auto& image = std::get<DecodedImage>(chunks[i]);
        const auto layout = kestrel::nano_image_layout(image.width, image.height);
        if (ids.size() >= limits.tokens || layout.tokens.size() >= limits.tokens - ids.size())
            throw std::length_error("image prompt too long");
        PromptImage entry{i, ids.size(), image.width, image.height, image.channels,
                          digest(image.bytes), {}, {}, {}};
        for (int token : layout.tokens) {
            if (token == 10) entry.positions.push_back(ids.size());
            ids.push_back(token);
        }
        result.images.push_back(std::move(entry));
    }
    flush();
    ids.push_back(4);
    if (ids.size() > limits.tokens) throw std::length_error("image prompt too long");
    for (auto& entry : result.images) {
        const auto& image = std::get<DecodedImage>(chunks[entry.source]);
        entry.pixels = kestrel::nano_image_pixels(image.width, image.height, image.channels, image.bytes);
        const auto& layout = entry.pixels.layout;
        const int columns = layout.width / 14, rows = layout.height / 14;
        entry.patches.reserve(rows * columns);
        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < columns; ++x) {
                const int cell = (y / 2) * (columns / 2) + x / 2;
                entry.patches.push_back({y, x, entry.positions.at(cell)});
            }
        }
    }
    validate_image_prompt(result, chunks);
    return result;
}

void validate_image_prompt(const ImagePrompt& prompt, std::span<const Content> chunks) {
    size_t n = 0, cursor = 0;
    const auto& ids = prompt.tokens;
    auto skip_text = [&] {
        while (cursor < ids.size() && ids[cursor] != 10 && ids[cursor] != 12 && ids[cursor] != 13)
            ++cursor;
    };
    for (size_t i = 0; i < chunks.size(); ++i) {
        const auto* source = std::get_if<DecodedImage>(&chunks[i]);
        if (!source) continue;
        skip_text();
        if (n >= prompt.images.size()) throw std::invalid_argument("missing image mapping");
        const auto& entry = prompt.images[n++];
        const auto layout = checked_layout(*source);
        const auto& actual = entry.pixels.layout;
        if (entry.source != i || entry.begin != cursor || entry.width != source->width ||
            entry.height != source->height || entry.channels != source->channels ||
            entry.sha256 != digest(source->bytes) ||
            actual.width != layout.width || actual.height != layout.height || actual.tokens != layout.tokens ||
            entry.pixels.chw.size() != 3u * layout.width * layout.height)
            throw std::invalid_argument("image mapping mismatch");
        const int columns = layout.width / 14;
        if (entry.patches.size() != std::size_t(columns) * (layout.height / 14))
            throw std::invalid_argument("image patch count mismatch");
        size_t k = 0;
        int row = 0, column = 0;
        for (int token : layout.tokens) {
            if (cursor >= ids.size() || ids[cursor] != token)
                throw std::invalid_argument("image control mismatch");
            if (token == 10) {
                if (k >= entry.positions.size() || entry.positions[k++] != cursor)
                    throw std::invalid_argument("image position mismatch");
                for (int y : {row, row + 1}) {
                    for (int x : {column, column + 1}) {
                        const auto& patch = entry.patches.at(y * columns + x);
                        if (patch.row != y || patch.column != x || patch.token != cursor)
                            throw std::invalid_argument("image patch position mismatch");
                    }
                }
                column += 2;
            } else {
                row += 2;
                column = 0;
            }
            ++cursor;
        }
        if (k != entry.positions.size()) throw std::invalid_argument("extra image position");
    }
    skip_text();
    if (!n || n != prompt.images.size() || cursor != ids.size())
        throw std::invalid_argument("unexpected image or marker");
}
} // namespace bench
