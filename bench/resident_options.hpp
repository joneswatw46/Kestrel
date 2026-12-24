#pragma once
#include <algorithm>
#include <charconv>
#include <istream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace bench {
inline int token_id(std::string_view s, int vocab) {
    int id = 0;
    const auto end = s.data() + s.size();
    const auto [p, ec] = std::from_chars(s.data(), end, id);
    if (ec != std::errc{} || p != end || id < 0 || id >= vocab)
        throw std::invalid_argument("invalid token");
    return id;
}

// Long prompts can exceed exec's argv limit. Stop at the first LF so a
// stepped request can still receive commands on the same pipe.
inline std::vector<int> resident_prompt_line(std::istream& input, int limit, int vocab) {
    std::vector<int> ids;
    char field[6]; // Nano IDs are in [0, 262143].
    std::size_t size = 0;
    char c;
    while (input.get(c)) {
        if (c != ' ' && c != '\n') {
            if (c < '0' || c > '9' || size == sizeof(field) || (size && field[0] == '0'))
                throw std::invalid_argument("invalid prompt ID");
            field[size++] = c;
            continue;
        }
        if (!size) throw std::invalid_argument("empty prompt ID");
        if (ids.size() >= static_cast<std::size_t>(limit))
            throw std::invalid_argument("selected history exceeds context");
        ids.push_back(token_id({field, size}, vocab));
        size = 0;
        if (c == '\n') return ids;
    }
    throw std::invalid_argument("expected LF after prompt");
}

inline std::vector<int> resident_stdin_ids(std::istream& input, bool selected_greedy,
                                           int arguments, int limit, int vocab) {
    if (!selected_greedy || arguments != 1)
        throw std::invalid_argument("--stdin-ids requires selected resident greedy and no other IDs");
    auto ids = resident_prompt_line(input, limit, vocab);
    char c;
    if (input.get(c) || !input.eof() || input.bad())
        throw std::invalid_argument("expected EOF after prompt");
    return ids;
}

inline std::vector<int> resident_stdin_prompt(std::istream& input, bool selected_step,
                                              int arguments, int limit, int vocab) {
    if (!selected_step || arguments != 1)
        throw std::invalid_argument("--stdin-prompt requires selected resident step and no other IDs");
    return resident_prompt_line(input, limit, vocab);
}

inline std::vector<int> resident_stdin_replay(std::istream& input, bool selected_step,
                                              int arguments, int limit, int vocab) {
    if (!selected_step || arguments != 1)
        throw std::invalid_argument("--stdin-replay requires selected resident step and no other IDs");
    auto ids = resident_prompt_line(input, limit, vocab);
    const auto length = ids.size();
    ids.resize(2 * length + 1);
    ids[length] = -1; // Same reset boundary as positional prompts.
    std::copy_n(ids.begin(), length, ids.begin() + length + 1);
    return ids;
}

inline int resident_root(int argc, const char* const* argv, unsigned& reserve_mib) {
    reserve_mib = 256;
    int index = 3;
    bool seen_reserve = false;
    while (index < argc && std::string_view(argv[index]) == "--reserve-mib") {
        if (seen_reserve)
            throw std::invalid_argument("duplicate --reserve-mib");
        seen_reserve = true;
        if (index + 1 >= argc)
            throw std::invalid_argument("missing --reserve-mib value");
        const std::string_view value(argv[index + 1]);
        unsigned parsed{};
        const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
        if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || parsed < 256)
            throw std::invalid_argument("invalid --reserve-mib value");
        reserve_mib = parsed;
        index += 2;
    }
    if (index >= argc)
        throw std::invalid_argument("missing checkpoint");
    const std::string_view checkpoint(argv[index]);
    if (checkpoint.empty() || checkpoint.starts_with("--"))
        throw std::invalid_argument("invalid checkpoint");
    if (index + 1 >= argc)
        throw std::invalid_argument("missing token");
    return index;
}
} // namespace bench
