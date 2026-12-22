#pragma once
#include <charconv>
#include <stdexcept>
#include <string_view>

namespace bench {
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
