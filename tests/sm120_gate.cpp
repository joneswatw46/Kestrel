#include "sm120.hpp"
#include "checkpoint.hpp"
#include "resident.hpp"

#include <cstring>
#include <iostream>
#include <limits>
#include <string_view>

namespace {
struct UploadFixture {
    std::map<std::string, kestrel::Tensor> table;
    std::uint64_t bytes = 12, start = 4, second = 4;
    std::uint8_t data[8]{};

    const auto& tensors() const { return table; }
    auto source_order() const { return std::vector<std::string>{table.begin()->first}; }
    std::uint64_t offset(const std::string&) const { return start; }
    void read_chunks(const std::string&, std::size_t chunk, auto sink) const {
        if (chunk != 4u << 20) throw std::logic_error("incorrect upload chunk size");
        sink(0, {data, 4});
        sink(second, {data + 4, 4});
    }
};

void check_upload() {
    auto run = [](std::string name, std::string dtype, float a, float b, int expected,
                  std::uint64_t start = 4, std::uint64_t second = 4, std::uint64_t size = 8) {
        UploadFixture f;
        auto& tensor = f.table[name];
        tensor.dtype = dtype;
        tensor.size = size;
        f.start = start;
        f.second = second;
        std::memcpy(f.data, &a, 4);
        std::memcpy(f.data + 4, &b, 4);
        int copied = 0;
        try {
            device::upload_resident(f, f, [&](std::uint64_t at, std::span<const std::uint8_t> raw) {
                if (at != 4u + copied || raw.size() != 4 || std::memcmp(raw.data(), f.data + copied, 4))
                    throw std::logic_error("incorrect native chunk bytes or offset");
                copied += 4;
            });
        } catch (const std::runtime_error&) {
            if (expected < 8 && copied == expected) return;
            throw;
        }
        if (expected != 8 || copied != 8) throw std::runtime_error("invalid upload accepted");
    };
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    run("layers.5.experts.0.w1.weight_scale", "U8", nan, -inf, 8);
    run("layers.5.router_biases", "F32", -1.5f, 0, 8);
    run("layers.5.router_biases", "F32", 1, nan, 4);
    run("layers.5.router_biases", "F32", inf, 1, 0);
    run("layers.5.router_biases", "BF16", 1, 1, 0);
    run("a.qscale_weight", "F32", .5f, 2, 8);
    run("a.qscale_weight", "F32", .5f, 3, 4);
    run("a.qscale_weight", "BF16", 1, 1, 0);
    run("a.weight", "BF16", 1, 2, 0, std::numeric_limits<std::uint64_t>::max());
    run("a.weight", "BF16", 1, 2, 0, 5);
    run("a.weight", "BF16", 1, 2, 4, 4, 3);
    run("a.weight", "BF16", 1, 2, 4, 4, 4, 7);
    UploadFixture f;
    f.table["a.weight"].size = 8;
    int calls = 0;
    struct CopyError {};
    try {
        device::upload_resident(f, f, [&](auto, auto) { ++calls; throw CopyError{}; });
    } catch (const CopyError&) {
        if (calls == 1) return;
    }
    throw std::runtime_error("copy failure did not abort upload");
}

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
    check_upload();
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
