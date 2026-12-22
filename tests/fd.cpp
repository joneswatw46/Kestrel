#include "checkpoint.hpp"

#include <cerrno>
#include <iostream>
#include <sys/resource.h>
#include <system_error>

int main(int argc, char** argv) try {
    if (argc != 3) return 2;
    kestrel::Checkpoint model(argv[1]);
    const auto before = model.read(argv[2]);
    {
        kestrel::Bytes collected;
        std::vector<std::size_t> sizes;
        model.read_chunks(argv[2], 3, [&](std::uint64_t offset, std::span<const std::uint8_t> piece) {
            if (offset != collected.size()) throw std::runtime_error("bad offset");
            sizes.push_back(piece.size());
            collected.insert(collected.end(), piece.begin(), piece.end());
        });
        if (collected != before || sizes != std::vector<std::size_t>{3, 3, 2})
            throw std::runtime_error("bad chunk stream");
        bool zero_rejected = false;
        try {
            model.read_chunks(argv[2], 0, [](std::uint64_t, std::span<const std::uint8_t>) {});
        } catch (const std::runtime_error&) {
            zero_rejected = true;
        }
        if (!zero_rejected) throw std::runtime_error("zero chunk accepted");
        bool sink_threw = false;
        try {
            model.read_chunks(argv[2], 3, [](std::uint64_t offset, std::span<const std::uint8_t>) {
                if (offset == 3) throw 7;
            });
        } catch (int value) {
            sink_threw = value == 7;
        }
        if (!sink_threw) throw std::runtime_error("sink exception lost");
        kestrel::Bytes whole;
        model.read_chunks(argv[2], before.size() + 5, [&](std::uint64_t offset, std::span<const std::uint8_t> piece) {
            if (offset != whole.size()) throw std::runtime_error("bad whole offset");
            whole.insert(whole.end(), piece.begin(), piece.end());
        });
        if (whole != before) throw std::runtime_error("bad whole read");
    }
    rlimit limit{};
    if (getrlimit(RLIMIT_NOFILE, &limit)) return 3;
    // Change only the soft limit of this process after loading shared libraries.
    const rlimit exhausted{0, limit.rlim_max};
    if (setrlimit(RLIMIT_NOFILE, &exhausted)) return 4;
    int rejected = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        try {
            if (attempt == 0) {
                kestrel::Checkpoint retry(argv[1]);
            } else {
                (void)model.read(argv[2]);
            }
        } catch (const std::system_error& e) {
            if (e.code() != std::errc::too_many_files_open) throw;
            ++rejected;
        }
    }
    if (setrlimit(RLIMIT_NOFILE, &limit)) return 5;
    kestrel::Checkpoint restored(argv[1]);
    if (rejected != 2 || before.empty() || before != model.read(argv[2])
        || before != restored.read(argv[2])) return 6;
    std::cout << "EMFILE index/read rejected, same process recovered "
              << restored.tensors().size() << " tensors\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
