#include "kv_capacity.hpp"

#include <limits>

namespace {
void expect(const bench::KvCapacity& kv, int rows) {
    if (kv.rows() != rows) throw std::runtime_error("wrong KV capacity");
}

void reject(bench::KvCapacity& kv, std::size_t prompt, std::size_t predictions) {
    const int before = kv.rows();
    try {
        kv.include(prompt, predictions);
    } catch (const std::invalid_argument&) {
        expect(kv, before);
        return;
    }
    throw std::runtime_error("invalid KV request accepted");
}
} // namespace

int main() {
    bench::KvCapacity reset(2048);
    expect(reset, 1);
    reset.include(1024, 1024);
    reset.include(1000, 1024);
    expect(reset, 2047);
    reset.include(1025, 1024);
    expect(reset, 2048);
    reject(reset, 1026, 1024);

    bench::KvCapacity rewind(2048);
    rewind.include(512, 1537);
    rewind.include(1024, 8);
    expect(rewind, 2048);
    reject(rewind, 512, 1538);

    bench::KvCapacity boundary(2048);
    const auto maximum = std::numeric_limits<std::size_t>::max();
    reject(boundary, 0, 1);
    reject(boundary, 2049, 0);
    reject(boundary, 2048, 2);
    reject(boundary, maximum, 3);
    reject(boundary, 3, maximum);
    boundary.include(2048, 0);
    expect(boundary, 2048);
    boundary.include(2048, 1);
    expect(boundary, 2048);

    // Check every generation length at its last legal prompt and one beyond.
    for (int count = 1; count <= 2048; ++count) {
        bench::KvCapacity kv(2048);
        kv.include(2049 - count, count);
        expect(kv, 2048);
        reject(kv, 2050 - count, count);
    }
}
