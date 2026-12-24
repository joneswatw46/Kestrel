// Host-only native official prefill/generate path selection. No CUDA.
//
// Official native directories keep product prefill and generate on the native
// path: restored BF16 projections, MXFP4 experts, FP32 expert activations and
// FP32 KV. Prompt chunks stay batched. The pack / .basalt path still uses
// MXFP8 quantize_tokens and the W4A8 expert products for chunks wider than a
// decode window.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/native_expert_act.hpp"
#include "models/mistral5/native_kv.hpp"

namespace basalt::models::mistral5 {

enum NativePrefillPath {
    kPrefillPackWindow = 0,     ///< pack decode window: q8_1 / MXFP8 mmvq
    kPrefillPackMxfp8 = 1,      ///< pack prompt chunk: MXFP8 quantize_tokens + W4A8
    kPrefillNativeWindow = 2,   ///< native official window: FP32 experts, BF16 projections
    kPrefillNativePrompt = 3,   ///< native official batched prompt: same numeric contract
};

/// Product generate/prefill path. Native official never selects MXFP8.
/// `rows > kRows` is a batched prompt chunk; smaller reads stay on the window kernels.
inline int native_prefill_path(bool native_official, int rows) {
    const bool prompt = rows > kRows;
    if (native_official) return prompt ? kPrefillNativePrompt : kPrefillNativeWindow;
    return prompt ? kPrefillPackMxfp8 : kPrefillPackWindow;
}

inline const char* native_prefill_path_name(int path) {
    if (path == kPrefillPackMxfp8) return "pack-mxfp8";
    if (path == kPrefillNativeWindow) return "native-window";
    if (path == kPrefillNativePrompt) return "native-prompt";
    return "pack-window";
}

inline bool native_prefill_uses_mxfp8(bool native_official, int rows) {
    return native_prefill_path(native_official, rows) == kPrefillPackMxfp8;
}

inline bool native_prefill_is_batched(int path) {
    return path == kPrefillPackMxfp8 || path == kPrefillNativePrompt;
}

inline bool native_prefill_keeps_fp32_experts(bool native_official) {
    return native_expert_act_fmt(native_official) == kExpertActFp32;
}

inline bool native_prefill_keeps_fp32_kv(bool native_official) {
    return sdsa_kv_fmt(native_official, "fp8") == kSdsaKvFp32;
}

}  // namespace basalt::models::mistral5
