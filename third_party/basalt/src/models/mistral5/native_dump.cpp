// Host-only KESTREL_NATIVE_DUMP writer. No CUDA, no kernel math.
#include "models/mistral5/native_dump.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5 {

const char* native_dump_dir() {
    const char* dir = std::getenv("KESTREL_NATIVE_DUMP");
    if (!dir || dir[0] == '\0') return nullptr;
    return dir;
}

bool native_dump_enabled() { return native_dump_dir() != nullptr; }

bool native_dump_write(const char* dir, const char* name, const void* data, std::size_t nbytes,
                       std::size_t expected) {
    if (!dir || dir[0] == '\0' || !name || name[0] == '\0') return false;
    if (std::strchr(name, '/') || std::strchr(name, '\\')) return false;
    if (!data || nbytes == 0) return false;
    if (expected != 0 && nbytes != expected) return false;

    char path[768];
    const int n = std::snprintf(path, sizeof path, "%s/%s", dir, name);
    if (n < 0 || (std::size_t) n >= sizeof path) return false;

    std::FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    const std::size_t wrote = std::fwrite(data, 1, nbytes, f);
    const int closed = std::fclose(f);
    if (wrote != nbytes || closed != 0) {
        std::remove(path);
        return false;
    }
    return true;
}

}  // namespace basalt::models::mistral5
