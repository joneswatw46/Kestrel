#include "checkpoint.hpp"

#include <cerrno>
#include <iostream>
#include <sys/resource.h>
#include <system_error>

int main(int argc, char** argv) try {
    if (argc != 3) return 2;
    kestrel::Checkpoint model(argv[1]);
    const auto before = model.read(argv[2]);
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
