#pragma once

#include <cstdio>
#include <stdexcept>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace exl3_test {
// One short write per record, including the newline. Do not let stdio
// buffer a partial line across a diagnostic written to stderr.
template<class... Args>
void report(const char* format, Args... args) {
    char line[2048];
    const int n = std::snprintf(line, sizeof(line), format, args...);
    if (n <= 0 || n >= int(sizeof(line)) || line[n - 1] != '\n')
        throw std::runtime_error("invalid EXL3 result line");
#ifdef _WIN32
    if (std::fwrite(line, 1, n, stdout) != size_t(n) || std::fflush(stdout))
#else
    if (::write(STDOUT_FILENO, line, n) != n)
#endif
        throw std::runtime_error("cannot write EXL3 result");
}
}  // namespace exl3_test
