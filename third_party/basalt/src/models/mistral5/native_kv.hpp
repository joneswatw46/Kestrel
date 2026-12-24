// Host-only SDSA KV format selection. No CUDA.
//
// Official native directories load restored BF16 projections and MXFP4 experts,
// then run Basalt's fast SDSA path with FP8 KV. The unmodified .basalt / MXFP8
// pack path still uses --kv fp8 (default) or int8. FP32 KV remains available
// for dump/debug of the old native attend kernels, not for product generate.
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
/// Nano FP32 KV row: 256 key + 256 value FP32 values, no scales.
constexpr int kSdsaKvFp32RowBytes = 2048;

/// Native official product generate uses FP8 KV so the card runs Basalt's
/// fast attend kernels. Pack loads keep the requested fp8/int8 format;
/// anything other than "int8" stays fp8.
inline int sdsa_kv_fmt(bool native_official, std::string_view kv) {
    if (native_official) return kSdsaKvFp8;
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
