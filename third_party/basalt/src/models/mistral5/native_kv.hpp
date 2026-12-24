// Host-only SDSA KV format selection. No CUDA.
//
// Official native directories keep K/V as FP32 cache rows (KvFmt::Fp32): the
// projection outputs are stored without BF16 rounding or E4M3/int8 group
// quantization, matching official Attention12 K/V lists. The unmodified
// .basalt / MXFP8 pack path still uses --kv fp8 (default) or int8.
#pragma once

#include <string_view>

namespace basalt::models::mistral5 {

/// Integer values match KvFmt in kernels.hpp.
constexpr int kSdsaKvFp8 = 0;
constexpr int kSdsaKvInt8 = 1;
constexpr int kSdsaKvBf16 = 2;
constexpr int kSdsaKvFp32 = 3;

/// Nano BF16 KV row: 256 key + 256 value BF16 values, no scales (MTP).
constexpr int kSdsaKvBf16RowBytes = 1024;
/// Nano FP32 KV row: 256 key + 256 value FP32 values, no scales (native official).
constexpr int kSdsaKvFp32RowBytes = 2048;

/// Native official loads ignore --kv and keep FP32 SDSA rows. Pack loads keep
/// the requested fp8/int8 format; anything other than "int8" stays fp8.
inline int sdsa_kv_fmt(bool native_official, std::string_view kv) {
    if (native_official) return kSdsaKvFp32;
    return kv == "int8" ? kSdsaKvInt8 : kSdsaKvFp8;
}

inline const char* sdsa_kv_name(int fmt) {
    if (fmt == kSdsaKvInt8) return "int8";
    if (fmt == kSdsaKvBf16) return "bf16";
    if (fmt == kSdsaKvFp32) return "fp32";
    return "fp8";
}

inline bool sdsa_kv_is_fp8(int fmt) { return fmt == kSdsaKvFp8; }

}  // namespace basalt::models::mistral5
