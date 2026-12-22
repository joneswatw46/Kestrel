#include "kv_capacity.hpp"
#include "kv_prefill.hpp"
#include "resident_options.hpp"
#include "resident_prompt_fixture.hpp"

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <sstream>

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

void check_prompt_failure() {
    struct FixedErrorBuf final : std::streambuf {
        std::string text;
        explicit FixedErrorBuf(std::string value) : text(value) {
            char* first = text.data();
            setg(first, first, first + text.size());
        }
        int_type underflow() override {
            throw std::runtime_error("underflow");
        }
    };

    auto expect_invalid_and_bad = [](auto read_function, std::string text) {
        FixedErrorBuf buf{text};
        std::istream input{&buf};
        try {
            read_function(input, true, 1, 262143, 262144);
        } catch (const std::invalid_argument&) {
            if (!input.bad())
                throw std::runtime_error("expected badbit");
            return;
        }
        throw std::runtime_error("expected invalid_argument");
    };

    expect_invalid_and_bad(bench::resident_stdin_ids, "1 23");
    expect_invalid_and_bad(bench::resident_stdin_prompt, "1 23");
    expect_invalid_and_bad(bench::resident_stdin_replay, "1 23");
    expect_invalid_and_bad(bench::resident_stdin_ids, "1 23\n");

    FixedErrorBuf single{"1 23\n"};
    std::istream prompt{&single};
    if (bench::resident_stdin_prompt(prompt, true, 1, 262143, 262144) != std::vector<int>{1, 23} ||
        !prompt.good())
        throw std::runtime_error("single prompt read past LF");

    FixedErrorBuf buf{"1 23\n"};
    std::istream input{&buf};
    const auto result =
        bench::resident_stdin_replay(input, true, 1, 262143, 262144);
    if (!input.good())
        throw std::runtime_error("expected good input");
    if (result != std::vector<int>{1, 23, -1, 1, 23})
        throw std::runtime_error("unexpected replay result");
}

void check_stdin_ids() {
    constexpr int limit = kestrel::kMaxTokens - 1;
    for (int count : {1, 2048, 8190, 32766, 131070, 262142, 262143}) {
        std::istringstream in(long_prompt(count));
        const auto ids = bench::resident_stdin_ids(in, true, 1, limit, 262144);
        if (ids.size() != std::size_t(count)) throw std::runtime_error("truncated prompt");
        for (int i = 0; i < count; ++i) {
            const int expected = i % 16 == 0 ? 0 : i % 16 == 15 ? 262143 : i;
            if (ids[i] != expected) throw std::runtime_error("prompt ID out of order");
        }
        std::istringstream single(long_prompt(count) + "next\ncancel\n");
        const auto prompt = bench::resident_stdin_prompt(single, true, 1, limit, 262144);
        if (prompt != ids)
            throw std::runtime_error("single prompt changed IDs or added a reset");
        std::string command;
        if (!std::getline(single, command) || command != "next" ||
            !std::getline(single, command) || command != "cancel" || single.get() != EOF)
            throw std::runtime_error("single prompt consumed step commands");
        std::istringstream stepped(long_prompt(count) + "cancel\nnext\n");
        const auto replay = bench::resident_stdin_replay(stepped, true, 1, limit, 262144);
        if (replay.size() != ids.size() * 2 + 1 || replay[count] != -1 ||
            !std::equal(ids.begin(), ids.end(), replay.begin()) ||
            !std::equal(ids.begin(), ids.end(), replay.begin() + count + 1))
            throw std::runtime_error("reset changed replay prompt");
        if (!std::getline(stepped, command) || command != "cancel" ||
            !std::getline(stepped, command) || command != "next" || stepped.get() != EOF)
            throw std::runtime_error("replay consumed step commands");
        bench::KvCapacity capacity(limit);
        capacity.include(ids.size(), count == limit ? 1 : 2);
        expect(capacity, std::min(limit, count + 1));
        capacity.include(replay.size() / 2, count == limit ? 1 : 2);
        expect(capacity, std::min(limit, count + 1));
        reject(capacity, ids.size(), limit - count + 2);
    }
    auto invalid = [&](const std::string& data, bool selected = true, int args = 1) {
        for (auto read : {bench::resident_stdin_ids, bench::resident_stdin_prompt,
                          bench::resident_stdin_replay}) {
            std::istringstream in(data);
            try {
                read(in, selected, args, limit, 262144);
            } catch (const std::invalid_argument&) {
                if ((!selected || args != 1) && in.tellg() != 0)
                    throw std::runtime_error("consumed step commands");
                continue;
            }
            throw std::runtime_error("accepted invalid resident input");
        }
    };
    invalid("next\n", false);
    invalid("1\n", true, 2);
    invalid(long_prompt(limit + 1));
    invalid(std::string("0\0\n", 3));
    for (auto text : {"", "\n", "1", " 1\n", "1 \n", "1  2\n", "1\t2\n", "1\r\n",
                      "00\n", "-0\n", "+1\n", "262144\n", "1234567\n",
                      "1 reset 2\n", "cancel\n"})
        invalid(text);
    for (auto text : {"0\n1\n", "1\n\n", "1\ncancel\n"}) {
        std::istringstream greedy(text);
        try {
            bench::resident_stdin_ids(greedy, true, 1, limit, 262144);
            throw std::runtime_error("greedy accepted trailing input");
        } catch (const std::invalid_argument&) {}
    }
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
    check_prompt_failure();
    check_stdin_ids();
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
