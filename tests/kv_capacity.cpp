#include "kv_capacity.hpp"
#include "kv_prefill.hpp"
#include "resident_options.hpp"

#include <initializer_list>
#include <limits>

namespace {
void check_resident_options() {
    auto run = [](std::initializer_list<const char*> args, unsigned expected) {
        const int n = static_cast<int>(args.size());
        const auto argv = args.begin();
        unsigned reserve = 0;
        const int root = bench::resident_root(n, argv, reserve);
        if (root != n - 2) throw std::runtime_error("wrong root");
        if (reserve != expected) throw std::runtime_error("wrong reserve");
    };
    auto expect_reject = [](std::initializer_list<const char*> args) {
        const int n = static_cast<int>(args.size());
        const auto argv = args.begin();
        unsigned reserve = 0;
        try {
            bench::resident_root(n, argv, reserve);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("invalid request accepted");
    };
    run({"prog", "--resident-greedy", "4", "ckpt", "1"}, 256);
    run({"prog", "--resident-step", "4", "ckpt", "1"}, 256);
    run({"prog", "--resident-greedy", "4", "--reserve-mib", "512", "ckpt", "1"}, 512);
    run({"prog", "--resident-step", "4", "--reserve-mib", "256", "ckpt", "1"}, 256);
    expect_reject({"prog", "--resident-greedy", "4", "--reserve-mib", "abc", "ckpt", "1"});
    expect_reject({"prog", "--resident-greedy", "4", "--reserve-mib", "-1", "ckpt", "1"});
    expect_reject({"prog", "--resident-greedy", "4", "--reserve-mib", "", "ckpt", "1"});
    expect_reject({"prog", "--resident-greedy", "4", "--reserve-mib", "999999999999999999999", "ckpt", "1"});
    expect_reject({"prog", "--resident-greedy", "4", "--reserve-mib", "255", "ckpt", "1"});
    expect_reject({"prog", "--resident-greedy", "4", "--reserve-mib", "512", "--reserve-mib", "512", "ckpt", "1"});
    expect_reject({"prog", "--resident-greedy", "4", "--reserve-mib", "--reserve-mib", "512", "ckpt", "1"});
    expect_reject({"prog", "--resident-greedy", "4", "--bogus", "512", "ckpt", "1"});
    expect_reject({"prog", "--resident-greedy", "4", "", "1"});
    expect_reject({"prog", "--resident-greedy", "4"});
    expect_reject({"prog", "--resident-greedy", "4", "--reserve-mib", "512", "ckpt"});
}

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
// The final prediction is returned without feedback. It still occupies
// a logical position for admission, even when no new page is allocated.
void check_output_reservation() {
    for (int limit : {8192, 32768, 131072, 262144}) {
        for (int output : {1, 16, 17, 512, 2048, 2049}) {
            const int prompt = limit - output;
            bench::KvCapacity storage(limit);
            storage.include(prompt, output);
            expect(storage, limit - 1);
            // Reuse the storage for a shorter sequence after reset.
            storage.include(1, 1);
            expect(storage, limit - 1);
            std::size_t cursor = 0;
            auto visit = [&](kestrel::PrefillChunk chunk) {
                if (chunk.position != cursor || !chunk.count || chunk.count > 13)
                    throw std::runtime_error("noncontiguous long prefill");
                cursor += chunk.count;
                return true;
            };
            if (!kestrel::visit_prefill(0, prompt, output, 13, visit) ||
                cursor + output != static_cast<std::size_t>(limit))
                throw std::runtime_error("output reservation lost");
            storage.include(prompt + 1, output);
            expect(storage, limit);
            reject(storage, prompt + 2, output);
            if (limit != static_cast<int>(kestrel::kMaxTokens)) continue;
            cursor = 0;
            try {
                kestrel::visit_prefill(0, prompt + 1, output, 13, visit);
                throw std::runtime_error("accepted a logical position beyond 256K");
            } catch (const std::out_of_range&) {
                if (cursor) throw std::runtime_error("wrote before admission");
            }
        }
    }
}
} // namespace

int main() {
    check_resident_options();
    check_output_reservation();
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
