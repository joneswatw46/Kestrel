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

const char* native_dump_kv_suffix(int kv_fmt) {
    if (kv_fmt == 0) return "fp8";   // KvFmt::Fp8
    if (kv_fmt == 1) return "i8";    // KvFmt::Int8
    if (kv_fmt == 2) return "bf16";  // KvFmt::Bf16
    if (kv_fmt == 3) return "f32";   // KvFmt::Fp32
    return nullptr;
}

bool native_dump_dense_sel(std::int32_t* sel, int top_k, int pos) {
    if (!sel || top_k <= 0 || pos < 0) return false;
    const int n = pos + 1;
    if (n > top_k) return false;
    for (int i = 0; i < n; ++i) sel[i] = i;
    for (int i = n; i < top_k; ++i) sel[i] = -1;
    return true;
}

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
