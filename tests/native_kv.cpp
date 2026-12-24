// CPU contract: native official product generate uses FP8 SDSA KV; pack path stays fp8/int8.
#include "basalt/models/mistral5/kernels.hpp"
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
    check((int) KvFmt::Fp32 == kSdsaKvFp32, "KvFmt::Fp32 matches the host selector");
    check(sdsa_kv_fmt(true, "fp8") == kSdsaKvFp8, "native official mode selects FP8 KV");
    check(sdsa_kv_fmt(true, "int8") == kSdsaKvFp8, "native official mode ignores --kv int8 and stays FP8");
    check(sdsa_kv_fmt(true, "") == kSdsaKvFp8, "native official mode defaults to FP8 KV");
    check(sdsa_kv_is_fp8(sdsa_kv_fmt(true, "fp8")), "native official mode selects FP8 KV");
    check(std::strcmp(sdsa_kv_name(sdsa_kv_fmt(true, "fp8")), "fp8") == 0,
          "native official KV name is fp8");
    check(kSdsaKvFp32RowBytes == 2048, "Nano FP32 KV row is 2048 bytes");
    check(kv_row_bytes(KvFmt::Fp32) == 2048, "kv_row_bytes(Fp32) is 2048");
    check(kv_row_bytes(KvFmt::Bf16) == 1024, "MTP BF16 KV row stays 1024 bytes");
    check(kv_row_bytes(KvFmt::Fp8) == 528, "pack FP8 KV row stays 528 bytes");

    check(sdsa_kv_fmt(false, "fp8") == kSdsaKvFp8, "pack path keeps --kv fp8");
    check(sdsa_kv_fmt(false, "") == kSdsaKvFp8, "pack path defaults to FP8 KV");
    check(sdsa_kv_fmt(false, "int8") == kSdsaKvInt8, "pack path keeps --kv int8");
    check(sdsa_kv_is_fp8(sdsa_kv_fmt(false, "fp8")), "pack path still selects FP8 KV");
    check(std::strcmp(sdsa_kv_name(kSdsaKvFp8), "fp8") == 0, "pack FP8 name stays fp8");
    check(std::strcmp(sdsa_kv_name(kSdsaKvInt8), "int8") == 0, "pack int8 name stays int8");
    return 0;
}
