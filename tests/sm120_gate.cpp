#include "sm120.hpp"

#include <iostream>
#include <string_view>

namespace {
void expect_rejection(int major, int minor) {
    try {
        device::require_sm120(major, minor);
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()) != "requires SM120") throw;
        return;
    }
    throw std::runtime_error("unexpectedly accepted unsupported GPU");
}
} // namespace

int main() try {
    device::require_sm120(12, 0);
    expect_rejection(12, 1);
    expect_rejection(10, 0);
    expect_rejection(13, 0);
    expect_rejection(0, 0);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
