#include "plan.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sys/resource.h>

namespace bench {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

Bytes read_range(const fs::path& root, const Range& r) {
    std::ifstream f(root / r.shard, std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.seekg(r.start);
    Bytes data(r.bytes);
    f.read(reinterpret_cast<char*>(data.data()), r.bytes);
    return data;
}

// Physical CuTe order [N/128, G/4, 32, 4, 4], G = logical K/32.
// Leave the packed E2M1 byte stream untouched.
Bytes tile(const Bytes& linear, size_t groups) {
    Bytes result(linear.size());
    for (size_t i = 0; i < linear.size(); i += 4) {
        const auto row = i / groups;
        const auto group = i % groups;
        const auto out = (row / 128 * (groups / 4) + group / 4) * 512
                       + (row % 32) * 16 + (row % 128 / 32) * 4;
        std::copy_n(linear.data() + i, 4, result.data() + out);
    }
    return result;
}

uint64_t peak_rss() {
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) throw std::runtime_error("getrusage failed");
#ifdef __APPLE__
    return usage.ru_maxrss;
#else
    return uint64_t(usage.ru_maxrss) * 1024;
#endif
}

void run(const fs::path& root, const fs::path& cache, const string& mode,
         const string& revision, const std::vector<string>& names) {
    if (mode != "A" && mode != "B" && mode != "C") throw std::invalid_argument("invalid mode");
    const bool cached = mode != "A", prepack = mode == "C";
    const auto file = cache / (mode + ".kplan");
    const auto start = Clock::now();
    auto key = identity(root, mode, revision, names);
    Plan plan;
    uint64_t cache_read = 0, written = 0, payload = 0, linear_mx = 0;
    bool hit = cached && restore(file, key, root, names.size(), prepack, plan, cache_read);
    if (!hit) plan = select(root, names);
    double index_ms = ms(start), read_ms = 0, tile_ms = 0;
    std::vector<std::pair<Bytes, Bytes>> output;
    size_t cursor = 0;
    for (const auto& m : plan.matrices) {
        auto before = Clock::now();
        auto& [values, scales] = output.emplace_back();
        values = read_range(root, m.weight);
        payload += values.size();
        if (prepack && hit && m.mx) {
            auto first = plan.tiled.begin() + cursor;
            scales.assign(first, first + m.scale.bytes);
            cursor += m.scale.bytes;
        } else {
            scales = read_range(root, m.scale);
            payload += scales.size();
            if (m.mx) linear_mx += scales.size();
        }
        read_ms += ms(before);
        if (m.mx && !(prepack && hit)) {
            before = Clock::now();
            scales = tile(scales, m.groups);
            tile_ms += ms(before);
        }
    }
    if (identity(root, mode, revision, names) != key)
        throw std::runtime_error("source changed during load");
    auto before = Clock::now();
    if (cached && !hit) {
        if (prepack) {
            for (size_t i = 0; i < output.size(); ++i) {
                if (!plan.matrices[i].mx) continue;
                const auto& s = output[i].second;
                plan.tiled.insert(plan.tiled.end(), s.begin(), s.end());
            }
        }
        written = publish(file, key, plan);
    }
    const auto publish_ms = written ? ms(before) : 0;
    const auto ready_ms = ms(start);
    const auto rss = peak_rss();
    std::cout << "hit=" << hit << " index_ms=" << index_ms << " read_ms=" << read_ms
              << " tile_ms=" << tile_ms << " publish_ms=" << publish_ms
              << " ready_ms=" << ready_ms << " rss_bytes=" << rss
              << " source_payload=" << payload << " source_mx_scales=" << linear_mx
              << " cache_read=" << cache_read << " cache_write=" << written << std::endl;
    // Validation is deliberately outside the timed interval.
    for (size_t i = 0; i < output.size(); ++i)
        std::cout << " weight" << i << '=' << digest(output[i].first)
                  << " scale" << i << '=' << digest(output[i].second);
    std::cout << '\n';
}
} // namespace bench

int main(int argc, char** argv) try {
    if (argc < 6) throw std::invalid_argument("usage: kestrel-load ROOT CACHE_DIR A|B|C REV NAME...");
    bench::run(argv[1], argv[2], argv[3], argv[4], {argv + 5, argv + argc});
    return 0;
} catch (const std::exception& error) {
    std::cerr << "kestrel-load: " << error.what() << '\n';
    return 1;
}
