// CPU contract for KESTREL_NATIVE_DUMP: off by default, writer rejects incomplete buffers.
#include "models/mistral5/native_dump.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#error "native dump CPU test is POSIX-only"
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

using namespace basalt::models::mistral5;

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "native dump contract: %s\n", what);
        std::exit(1);
    }
}

std::string make_tmpdir() {
    char tmpl[] = "/tmp/kestrel-native-dump-XXXXXX";
    char* dir = mkdtemp(tmpl);
    check(dir != nullptr, "mkdtemp");
    return dir;
}

std::size_t file_bytes(const std::string& path) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) return 0;
    return (std::size_t) st.st_size;
}

bool exists(const std::string& path) {
    struct stat st {};
    return stat(path.c_str(), &st) == 0;
}

}  // namespace

int main() {
    unsetenv("KESTREL_NATIVE_DUMP");
    check(!native_dump_enabled(), "dump stays off when KESTREL_NATIVE_DUMP is unset");
    check(native_dump_dir() == nullptr, "unset env yields no dump directory");

    setenv("KESTREL_NATIVE_DUMP", "", 1);
    check(!native_dump_enabled(), "empty KESTREL_NATIVE_DUMP stays off");
    check(native_dump_dir() == nullptr, "empty env yields no dump directory");

    const std::string dir = make_tmpdir();
    setenv("KESTREL_NATIVE_DUMP", dir.c_str(), 1);
    check(native_dump_enabled(), "non-empty KESTREL_NATIVE_DUMP enables dump");
    check(native_dump_dir() && std::strcmp(native_dump_dir(), dir.c_str()) == 0, "dump dir matches env");

    std::vector<float> xa((std::size_t) kNativeDumpE, 1.25f);
    const std::size_t xa_bytes = xa.size() * sizeof(float);
    check(xa_bytes == 12288, "Nano xa dump is 3072 FP32 values");
    check(native_dump_write(dir.c_str(), "t0_sdsa5_xa.f32", xa.data(), xa_bytes, xa_bytes),
          "complete xa buffer writes");
    check(file_bytes(dir + "/t0_sdsa5_xa.f32") == xa_bytes, "written xa size matches");

    std::vector<std::uint8_t> kv(kNativeDumpKvRowBytes, 0x3c);
    check(native_dump_write(dir.c_str(), "t1_sdsa5_kv.fp8", kv.data(), kv.size(), kNativeDumpKvRowBytes),
          "complete KV row writes");
    check(file_bytes(dir + "/t1_sdsa5_kv.fp8") == kNativeDumpKvRowBytes, "KV row is 528 bytes");

    std::vector<std::int32_t> sel((std::size_t) kNativeDumpTopK, 7);
    const std::size_t sel_bytes = sel.size() * sizeof(std::int32_t);
    check(sel_bytes == 8192, "Nano sel dump is 2048 INT32 values");
    check(native_dump_write(dir.c_str(), "t1_sdsa5_sel.i32", sel.data(), sel_bytes, sel_bytes),
          "complete sel buffer writes");

    check(native_dump_kv_suffix(0) && std::strcmp(native_dump_kv_suffix(0), "fp8") == 0,
          "FP8 KV dumps use the .fp8 suffix");
    check(native_dump_kv_suffix(1) && std::strcmp(native_dump_kv_suffix(1), "i8") == 0,
          "int8 KV dumps use the .i8 suffix");
    check(native_dump_kv_suffix(2) && std::strcmp(native_dump_kv_suffix(2), "bf16") == 0,
          "BF16 KV dumps use the .bf16 suffix");
    check(native_dump_kv_suffix(3) && std::strcmp(native_dump_kv_suffix(3), "f32") == 0,
          "FP32 KV dumps use the .f32 suffix");
    check(kNativeDumpKvBf16RowBytes == 1024, "Nano BF16 KV dump row is 1024 bytes");
    check(kNativeDumpKvFp32RowBytes == 2048, "Nano FP32 KV dump row is 2048 bytes");
    std::vector<std::uint8_t> kv_fp32(kNativeDumpKvFp32RowBytes, 0x3c);
    check(native_dump_write(dir.c_str(), "t0_sdsa5_kv.f32", kv_fp32.data(), kv_fp32.size(),
                            kNativeDumpKvFp32RowBytes),
          "complete FP32 KV row writes");
    check(file_bytes(dir + "/t0_sdsa5_kv.f32") == kNativeDumpKvFp32RowBytes, "FP32 KV row is 2048 bytes");

    std::vector<std::int32_t> dense((std::size_t) kNativeDumpTopK, 7);
    check(native_dump_dense_sel(dense.data(), kNativeDumpTopK, 1), "token1 dense sel fills");
    check(dense[0] == 0 && dense[1] == 1 && dense[2] == -1 && dense[(std::size_t) kNativeDumpTopK - 1] == -1,
          "short prefix sel is 0..pos then -1");
    check(!native_dump_dense_sel(dense.data(), kNativeDumpTopK, kNativeDumpTopK),
          "dense sel rejects pos+1 past top_k");
    check(!native_dump_dense_sel(nullptr, kNativeDumpTopK, 0), "dense sel rejects a null buffer");

    check(!native_dump_write(dir.c_str(), "t0_sdsa5_qkv.f32", nullptr, 18432, 18432),
          "null buffer is rejected");
    check(!exists(dir + "/t0_sdsa5_qkv.f32"), "null buffer writes no file");

    check(!native_dump_write(dir.c_str(), "t0_sdsa5_att.f32", xa.data(), 0, 16384),
          "empty buffer is rejected");
    check(!exists(dir + "/t0_sdsa5_att.f32"), "empty buffer writes no file");

    check(!native_dump_write(dir.c_str(), "t0_sdsa5_upd.f32", xa.data(), xa_bytes - 4, 12288),
          "short buffer is rejected");
    check(!exists(dir + "/t0_sdsa5_upd.f32"), "short buffer writes no file");

    check(!native_dump_write(dir.c_str(), "t0_sdsa5_k.f32", xa.data(), xa_bytes, 1024),
          "size mismatch is rejected");
    check(!exists(dir + "/t0_sdsa5_k.f32"), "size mismatch writes no file");

    check(!native_dump_write(nullptr, "t0_sdsa5_xa.f32", xa.data(), xa_bytes, xa_bytes),
          "missing directory is rejected");
    check(!native_dump_write(dir.c_str(), "../escape.f32", xa.data(), xa_bytes, xa_bytes),
          "path separator in the name is rejected");

    unsetenv("KESTREL_NATIVE_DUMP");
    check(!native_dump_enabled(), "dump returns to off after the env is cleared");

    std::remove((dir + "/t0_sdsa5_xa.f32").c_str());
    std::remove((dir + "/t1_sdsa5_kv.fp8").c_str());
    std::remove((dir + "/t0_sdsa5_kv.f32").c_str());
    std::remove((dir + "/t1_sdsa5_sel.i32").c_str());
    rmdir(dir.c_str());
    return 0;
}
