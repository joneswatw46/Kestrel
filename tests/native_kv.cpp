// CPU contract: native official mode does not select FP8 SDSA KV.
#include "models/mistral5/native_kv.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace basalt::models::mistral5;

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "native KV contract: %s\n", what);
        std::exit(1);
    }
}

}  // namespace

int main() {
    check(sdsa_kv_fmt(true, "fp8") == kSdsaKvBf16, "native official mode ignores --kv fp8");
    check(sdsa_kv_fmt(true, "int8") == kSdsaKvBf16, "native official mode ignores --kv int8");
    check(sdsa_kv_fmt(true, "") == kSdsaKvBf16, "native official mode defaults to BF16 KV");
    check(!sdsa_kv_is_fp8(sdsa_kv_fmt(true, "fp8")), "native official mode does not select FP8 KV");
    check(std::strcmp(sdsa_kv_name(sdsa_kv_fmt(true, "fp8")), "bf16") == 0,
          "native official KV name is bf16");
    check(kSdsaKvBf16RowBytes == 1024, "Nano BF16 KV row is 1024 bytes");

    check(sdsa_kv_fmt(false, "fp8") == kSdsaKvFp8, "pack path keeps --kv fp8");
    check(sdsa_kv_fmt(false, "") == kSdsaKvFp8, "pack path defaults to FP8 KV");
    check(sdsa_kv_fmt(false, "int8") == kSdsaKvInt8, "pack path keeps --kv int8");
    check(sdsa_kv_is_fp8(sdsa_kv_fmt(false, "fp8")), "pack path still selects FP8 KV");
    check(std::strcmp(sdsa_kv_name(kSdsaKvFp8), "fp8") == 0, "pack FP8 name stays fp8");
    check(std::strcmp(sdsa_kv_name(kSdsaKvInt8), "int8") == 0, "pack int8 name stays int8");
    return 0;
}
