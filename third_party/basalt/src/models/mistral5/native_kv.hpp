// Host-only SDSA KV format selection. No CUDA.
//
// Official native directories keep K/V as BF16 cache rows (KvFmt::Bf16): the
// projection outputs are stored without E4M3/int8 group quantization. The
// unmodified .basalt / MXFP8 pack path still uses --kv fp8 (default) or int8.
#pragma once

#include <string_view>

namespace basalt::models::mistral5 {

/// Integer values match KvFmt in kernels.hpp.
constexpr int kSdsaKvFp8 = 0;
constexpr int kSdsaKvInt8 = 1;
constexpr int kSdsaKvBf16 = 2;

/// Nano BF16 KV row: 256 key + 256 value BF16 values, no scales.
constexpr int kSdsaKvBf16RowBytes = 1024;

/// Native official loads ignore --kv and keep BF16 SDSA rows. Pack loads keep
/// the requested fp8/int8 format; anything other than "int8" stays fp8.
inline int sdsa_kv_fmt(bool native_official, std::string_view kv) {
    if (native_official) return kSdsaKvBf16;
    return kv == "int8" ? kSdsaKvInt8 : kSdsaKvFp8;
}

inline const char* sdsa_kv_name(int fmt) {
    if (fmt == kSdsaKvInt8) return "int8";
    if (fmt == kSdsaKvBf16) return "bf16";
    return "fp8";
}

inline bool sdsa_kv_is_fp8(int fmt) { return fmt == kSdsaKvFp8; }

}  // namespace basalt::models::mistral5
