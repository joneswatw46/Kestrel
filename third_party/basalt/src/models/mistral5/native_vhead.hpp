// Host-only native official verify-head selection. No CUDA.
//
// Official native directories keep the output head BF16. Greedy decode may score
// with a derived 2-bit proxy built from those BF16 rows, then exactly rescore
// candidate rows with the BF16 head. The pack path still uses MXFP8 mx_vhead.
// Full logits, --diag-logits, and non-greedy sampling that needs exact scores
// stay on the exact head.
#pragma once

namespace basalt::models::mistral5 {

enum NativeHeadPath {
    kHeadExactBf16 = 0,         ///< native official exact BF16 GEMV over the full head
    kHeadNativeBf16Verify = 1,  ///< native official 2-bit proxy + BF16 candidate rescoring
    kHeadPackExactMxfp8 = 2,    ///< pack exact MXFP8 head
    kHeadPackMxfp8Verify = 3,   ///< pack MXFP8 mx_vhead
};

/// Product decode head. `full_logits` covers --diag-logits, returned logits, and
/// any request that currently requires exact full-vocab scores.
inline int native_decode_head_path(bool native_official, bool proxy_present, bool greedy, bool full_logits) {
    const bool use_verify = proxy_present && greedy && !full_logits;
    if (native_official) return use_verify ? kHeadNativeBf16Verify : kHeadExactBf16;
    return use_verify ? kHeadPackMxfp8Verify : kHeadPackExactMxfp8;
}

inline const char* native_decode_head_path_name(int path) {
    if (path == kHeadNativeBf16Verify) return "native-bf16-verify";
    if (path == kHeadPackMxfp8Verify) return "pack-mxfp8-verify";
    if (path == kHeadPackExactMxfp8) return "pack-mxfp8-exact";
    return "native-bf16-exact";
}

/// Native official builds the verify proxy from restored BF16 head rows.
inline bool native_verify_head_packs_bf16(bool native_official) { return native_official; }

/// The MXFP8 proxy packer is pack-only. Native official never feeds BF16 rows to it.
inline bool native_verify_head_uses_mxfp8_packer(bool native_official) { return !native_official; }

inline bool native_decode_uses_bf16_verify_head(bool native_official, bool proxy_present, bool greedy, bool full_logits) {
    return native_decode_head_path(native_official, proxy_present, greedy, full_logits) == kHeadNativeBf16Verify;
}

inline bool native_decode_keeps_exact_bf16_head(bool native_official, bool proxy_present, bool greedy, bool full_logits) {
    return native_decode_head_path(native_official, proxy_present, greedy, full_logits) == kHeadExactBf16;
}

inline bool pack_decode_uses_mxfp8_verify_head(bool native_official, bool proxy_present, bool greedy, bool full_logits) {
    return native_decode_head_path(native_official, proxy_present, greedy, full_logits) == kHeadPackMxfp8Verify;
}

/// Official native load still refuses MXFP8 rewrite of projections, GDP, and the output head.
inline bool native_official_refuses_mxfp8_rewrite() { return true; }

/// Official native load still refuses a .basalt pack.
inline bool native_official_refuses_basalt_pack() { return true; }

}  // namespace basalt::models::mistral5
