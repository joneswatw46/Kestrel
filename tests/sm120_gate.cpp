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

template<class Error>
void reject_shape(unsigned rows, unsigned groups) {
    try {
        device::mxfp4_launch(rows, groups);
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("unexpectedly accepted invalid MXFP4 shape");
}

void check_layout(unsigned rows, unsigned groups, unsigned values) {
    const auto launch = device::mxfp4_launch(rows, groups);
    const auto bytes = launch.blocks() * device::Mxfp4Launch::threads;
    if (launch.values != values || bytes != values / 2)
        throw std::runtime_error("incorrect MXFP4 launch coverage");

    // Traverse in physical tile order, independently of the kernel's formula.
    unsigned scale = 0;
    for (unsigned row = 0; row < rows; row += 128)
        for (unsigned group = 0; group < groups; group += 4)
            for (unsigned lane = 0; lane < 32; ++lane)
                for (unsigned stripe = 0; stripe < 128; stripe += 32)
                    for (unsigned g = group; g < group + 4; ++g, ++scale) {
                        const unsigned first = ((row + lane + stripe) * groups + g) * 16;
                        for (unsigned byte = first; byte < first + 16; ++byte)
                            if (byte >= bytes || device::mxfp4_scale_offset(byte, groups) != scale)
                                throw std::runtime_error("incorrect MXFP4 scale index");
                    }
    if (scale * 16 != bytes) throw std::runtime_error("incomplete MXFP4 scale coverage");
}
} // namespace

int main() try {
    device::require_sm120(12, 0);
    expect_rejection(12, 1);
    expect_rejection(10, 0);
    expect_rejection(13, 0);
    expect_rejection(0, 0);
    check_layout(128, 4, 16384);
    check_layout(4096, 24, 3145728);
    check_layout(768, 128, 3145728);
    reject_shape<std::invalid_argument>(0, 4);
    reject_shape<std::invalid_argument>(128, 0);
    reject_shape<std::invalid_argument>(127, 4);
    reject_shape<std::invalid_argument>(128, 5);
    // Largest whole tile count below 2^32 values, then one tile too many.
    const auto largest = device::mxfp4_launch((1u << 25) - 128, 4);
    if (largest.values != 0xffffc000u || largest.blocks() != 8388576)
        throw std::runtime_error("incorrect MXFP4 launch at limit");
    reject_shape<std::overflow_error>(1u << 25, 4);
    reject_shape<std::overflow_error>(1u << 31, 1u << 31);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
