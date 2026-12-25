// Official Muse HuggingFace tokenizer.json -> GGUF/pack tables serve already reads.
#include "muse_tokenizer.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <simdjson.h>

namespace kestrel::muse {
namespace {

constexpr int kUnused = 5, kNormal = 1, kControl = 3, kUserDefined = 4;

// The release's tokenizer.json split (OpenAI o200k / llama.cpp GPT4O).
constexpr const char* kSplit =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

bool fail(std::string& err, const std::string& message) {
    err = message;
    return false;
}

bool read_file(const std::string& path, std::string& text, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail(err, "cannot read " + path.substr(path.find_last_of("/\\") + 1));
    text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

void json_escape(std::string& out, std::string_view s) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char) c;
                }
        }
    }
    out += '"';
}

bool as_bytes(const std::string& text, std::vector<std::uint8_t>& out) {
    out.assign(text.begin(), text.end());
    return !out.empty();
}

int64_t json_int(simdjson::dom::element e, bool& ok) {
    ok = false;
    if (e.is_int64()) {
        ok = true;
        return e.get_int64();
    }
    if (e.is_uint64()) {
        const uint64_t u = e.get_uint64();
        if (u > (uint64_t) INT64_MAX) return 0;
        ok = true;
        return (int64_t) u;
    }
    return 0;
}

}  // namespace

bool tokenizer_tables(const std::string& official_dir,
                      std::map<std::string, std::vector<std::uint8_t>>& tables,
                      std::string& err) {
    tables.clear();
    std::string cfg_text, tok_text;
    if (!read_file(official_dir + "/config.json", cfg_text, err)) return false;
    if (!read_file(official_dir + "/tokenizer.json", tok_text, err)) return false;

    simdjson::dom::parser cfg_parser, tok_parser;
    simdjson::dom::element cfg, tok;
    if (cfg_parser.parse(cfg_text).get(cfg) || !cfg.is_object())
        return fail(err, "config.json is not an object");
    if (tok_parser.parse(tok_text).get(tok) || !tok.is_object())
        return fail(err, "tokenizer.json is not an object");

    simdjson::dom::element text_cfg = cfg;
    if (auto nested = cfg["text_config"]; !nested.error() && nested.value().is_object())
        text_cfg = nested.value();
    bool vocab_ok = false;
    const int64_t n_vocab = json_int(text_cfg["vocab_size"], vocab_ok);
    if (!vocab_ok || n_vocab <= 0) return fail(err, "config.json vocab_size is missing");

    auto model = tok["model"];
    if (model.error() || !model.value().is_object()) return fail(err, "tokenizer.json has no BPE model");
    auto type = model.value()["type"];
    if (type.error() || !type.value().is_string() || type.value().get_string().value() != "BPE")
        return fail(err, "tokenizer.json: only byte-level BPE is converted");
    auto ignore = model.value()["ignore_merges"];
    if (ignore.error() || !ignore.value().is_bool() || !ignore.value().get_bool())
        return fail(err, "tokenizer.json: Muse BPE requires ignore_merges");

    auto pre = tok["pre_tokenizer"];
    if (pre.error() || !pre.value().is_object()) return fail(err, "tokenizer.json has no pre_tokenizer");
    auto pretoks = pre.value()["pretokenizers"];
    if (pretoks.error() || !pretoks.value().is_array())
        return fail(err, "tokenizer.json pre_tokenizer is not a Sequence");
    std::string split;
    int splits = 0;
    for (auto item : pretoks.value().get_array()) {
        if (!item.is_object()) continue;
        auto kind = item["type"];
        if (kind.error() || !kind.value().is_string() || kind.value().get_string().value() != "Split")
            continue;
        auto pattern = item["pattern"];
        if (pattern.error() || !pattern.value().is_object())
            return fail(err, "tokenizer.json Split has no Regex");
        auto regex = pattern.value()["Regex"];
        if (regex.error() || !regex.value().is_string())
            return fail(err, "tokenizer.json Split has no Regex");
        split = std::string(regex.value().get_string().value());
        ++splits;
    }
    if (splits != 1 || split != kSplit)
        return fail(err, "tokenizer.json: the pre-tokenizer is not the museglimmer split");

    auto vocab = model.value()["vocab"];
    if (vocab.error() || !vocab.value().is_object()) return fail(err, "tokenizer.json vocab is missing");
    std::unordered_map<int64_t, std::string> rev;
    int64_t max_id = -1;
    for (auto field : vocab.value().get_object()) {
        bool id_ok = false;
        const int64_t id = json_int(field.value, id_ok);
        if (!id_ok || id < 0) return fail(err, "tokenizer.json vocab id is not an integer");
        rev[id] = std::string(field.key);
        if (id > max_id) max_id = id;
    }

    struct Added {
        std::string content;
        bool special = false;
    };
    std::unordered_map<int64_t, Added> added;
    if (auto added_el = tok["added_tokens"]; !added_el.error() && added_el.value().is_array()) {
        for (auto item : added_el.value().get_array()) {
            if (!item.is_object()) return fail(err, "tokenizer.json added_tokens entry is not an object");
            bool id_ok = false;
            const int64_t id = json_int(item["id"], id_ok);
            auto content = item["content"];
            if (!id_ok || id < 0 || content.error() || !content.value().is_string())
                return fail(err, "tokenizer.json added_tokens entry is incomplete");
            Added a;
            a.content = std::string(content.value().get_string().value());
            if (auto special = item["special"]; !special.error() && special.value().is_bool())
                a.special = special.value().get_bool();
            added[id] = std::move(a);
            rev[id] = added[id].content;
            if (id > max_id) max_id = id;
        }
    }
    if (max_id >= n_vocab)
        return fail(err, "tokenizer.json: id " + std::to_string(max_id) + " is beyond the vocabulary of " +
                             std::to_string(n_vocab));
    bool have_bos = false;
    for (const auto& [id, token] : added) {
        (void) id;
        if (token.content == "<|begin_of_text|>") have_bos = true;
    }
    if (!have_bos) return fail(err, "tokenizer.json is missing <|begin_of_text|>");

    auto merges_el = model.value()["merges"];
    if (merges_el.error() || !merges_el.value().is_array())
        return fail(err, "tokenizer.json merges are missing");
    std::string merges;
    for (auto item : merges_el.value().get_array()) {
        if (item.is_string()) {
            merges += std::string(item.get_string().value());
            merges += '\n';
            continue;
        }
        if (!item.is_array()) return fail(err, "tokenizer.json merge is not a pair");
        auto pair = item.get_array();
        if (pair.size() != 2) return fail(err, "tokenizer.json merge is not a pair");
        auto left = pair.at(0);
        auto right = pair.at(1);
        if (left.error() || right.error() || !left.value().is_string() || !right.value().is_string())
            return fail(err, "tokenizer.json merge is not a pair of strings");
        merges += std::string(left.value().get_string().value());
        merges += ' ';
        merges += std::string(right.value().get_string().value());
        merges += '\n';
    }
    if (merges.empty()) return fail(err, "tokenizer.json merges are empty");

    std::string vocab_json = "{";
    std::string types_json = "[";
    bool first = true;
    for (int64_t i = 0; i < n_vocab; ++i) {
        std::string token;
        int kind = kUnused;
        auto found = rev.find(i);
        if (found == rev.end()) {
            token = "[PAD" + std::to_string(i) + "]";
        } else {
            token = found->second;
            auto add = added.find(i);
            if (add != added.end()) {
                const bool special = add->second.special ||
                    (token.size() >= 4 && token.compare(0, 2, "<|") == 0 &&
                     token.compare(token.size() - 2, 2, "|>") == 0);
                kind = special ? kControl : kUserDefined;
            } else {
                kind = kNormal;
            }
        }
        if (!first) {
            vocab_json += ',';
            types_json += ',';
        }
        first = false;
        json_escape(vocab_json, token);
        vocab_json += ':';
        vocab_json += std::to_string(i);
        types_json += std::to_string(kind);
    }
    vocab_json += '}';
    types_json += ']';

    const std::string cfg_json = "{\"model\": \"gpt2\", \"pre\": \"museglimmer\"}\n";
    if (!as_bytes(vocab_json, tables["tokenizer/vocab.json"]) ||
        !as_bytes(merges, tables["tokenizer/merges.txt"]) ||
        !as_bytes(types_json, tables["tokenizer/token_type.json"]) ||
        !as_bytes(cfg_json, tables["tokenizer/tokenizer.json"]))
        return fail(err, "converted tokenizer tables are empty");
    return true;
}

}  // namespace kestrel::muse
