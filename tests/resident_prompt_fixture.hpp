#pragma once
#include <cstddef>
#include <stdexcept>
#include <string>

inline std::string long_prompt(std::size_t count) {
    if (count < 1 || count > 262144) throw std::invalid_argument("count");
    std::string out;
    for (std::size_t i = 0; i < count; ++i) {
        if (i != 0) out.push_back(' ');
        if (i % 16 == 15) out += std::to_string(262143);
        else if (i % 16 == 0) out += std::to_string(0);
        else out += std::to_string(i);
    }
    out.push_back('\n');
    return out;
}
