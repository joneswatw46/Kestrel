#include "checkpoint.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>

using Clock = std::chrono::steady_clock;

static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static void emit(const kestrel::Bytes& bytes) {
    std::cout.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

int main(int argc, char** argv) try {
    if (argc == 3 && std::string_view(argv[2]) == "lora") {
        auto adapter = kestrel::read_lora(argv[1]);
        std::cout << "rank=" << adapter.rank << " scale=" << adapter.scale
                  << " device_bytes=" << adapter.device_bytes() << '\n';
        return 0;
    }
    std::string_view mode = argc > 2 ? argv[2] : "";
    if (!(argc == 3 && mode == "list") &&
        !(argc == 4 && (mode == "raw" || mode == "blocks" || mode == "check")))
        throw std::invalid_argument("usage: kestrel-inspect DIR list | DIR raw|blocks|check NAME | ADAPTER lora");

    std::cout.exceptions(std::ios::failbit | std::ios::badbit);
    const auto start = Clock::now();
    kestrel::Checkpoint model(argv[1]);
    const auto indexed = Clock::now();
    if (mode == "list") {
        for (const auto& [name, t] : model.tensors()) {
            std::cout << name << '\t' << t.shard << '\t' << t.dtype << '\t';
            for (std::size_t i = 0; i < t.shape.size(); ++i)
                std::cout << (i ? "," : "") << t.shape[i];
            std::cout << '\t' << t.offset << '\t' << t.size << '\t' << t.scale << '\n';
        }
    } else {
        const auto& t = model.at(argv[3]);
        bool packed = t.dtype == "U8" && !t.scale.empty();
        if (mode == "blocks" && !packed) throw std::invalid_argument("expected MXFP4 weight");
        auto values = model.read(argv[3]);
        if (mode == "raw") {
            emit(values);
        } else {
            kestrel::Bytes scales;
            if (!t.scale.empty()) scales = model.read(t.scale);
            const auto loaded = Clock::now();
            kestrel::Bytes blocks;
            if (packed) blocks = kestrel::interleave(values, scales);
            const auto reordered = Clock::now();
            if (packed) {
                auto [v, s] = kestrel::separate(blocks);
                if (values != v || scales != s) throw std::runtime_error("round trip failed");
            }
            const auto verified = Clock::now();
            if (mode == "blocks") {
                emit(blocks);
            } else {
                std::cout << "tensors=" << model.tensors().size()
                          << " value_bytes=" << values.size() << " scale_bytes=" << scales.size()
                          << " index_ms=" << ms(start, indexed) << " read_ms=" << ms(indexed, loaded)
                          << " reorder_ms=" << (packed ? ms(loaded, reordered) : 0)
                          << " inverse_check_ms=" << (packed ? ms(reordered, verified) : 0)
                          << " roundtrip=" << (packed ? "pass" : "n/a") << '\n';
            }
        }
    }
    std::cout.flush();
    return 0;
} catch (const std::exception& error) {
    std::cerr << "kestrel-inspect: " << error.what() << '\n';
    return 1;
}
