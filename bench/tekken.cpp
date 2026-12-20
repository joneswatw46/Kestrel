#include "tekken.hpp"
#include "plan.hpp"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <openssl/evp.h>
#include <simdjson.h>

#include <fstream>
#include <functional>
#include <memory>
#include <queue>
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
} // namespace

std::vector<std::vector<int>> encode_prompts(const fs::path& root, std::span<char*> prompts, bool chat) {
    Tekken encoder(root / "tekken.json");
    std::vector<int> prefix{1};
    if (chat) {
        prefix.push_back(36);
        encoder.append(R"({"reasoning_effort": "high"})", prefix);
        prefix.insert(prefix.end(), {37, 3});
    }
    std::vector<std::vector<int>> rows;
    for (auto input : prompts) {
        auto& row = rows.emplace_back(prefix);
        encoder.append(input, row);
        if (chat) row.push_back(4);
    }
    return rows;
}
} // namespace bench
