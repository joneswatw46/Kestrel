// Host-only native official prefill/generate path selection. No CUDA.
//
// Official native directories still load restored BF16 projections and MXFP4
// experts, with no MXFP8 rewrite of those weights. Product compute then uses
// Basalt's fast kernels: BF16 GEMM, FP8 KV, q8_1 window experts, and batched
// W4A8 prompt experts. The pack / .basalt path still uses MXFP8 projections
// and the same W4A8 expert products for chunks wider than a decode window.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/native_expert_act.hpp"
#include "models/mistral5/native_kv.hpp"

#include <cstdint>

namespace basalt::models::mistral5 {

enum NativePrefillPath {
    kPrefillPackWindow = 0,     ///< pack decode window: q8_1 / MXFP8 mmvq
    kPrefillPackMxfp8 = 1,      ///< pack prompt chunk: MXFP8 projections + W4A8
    kPrefillNativeWindow = 2,   ///< native official window: BF16 GEMM, q8_1 MXFP4, FP8 KV
    kPrefillNativePrompt = 3,   ///< native official batched prompt: BF16 GEMM, W4A8, FP8 KV
};

/// Product generate/prefill path. Native official never rewrites projections to MXFP8.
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

/// MXFP8 projection / MLP products. Native official keeps restored BF16 GEMM.
inline bool native_prefill_uses_mxfp8(bool native_official, int rows) {
    return native_prefill_path(native_official, rows) == kPrefillPackMxfp8;
}

inline bool native_prefill_is_batched(int path) {
    return path == kPrefillPackMxfp8 || path == kPrefillNativePrompt;
}

/// Prompt chunks use Basalt W4A8 over MXFP4 expert weights.
inline bool native_prefill_uses_w4a8(bool native_official, int rows) {
    return native_prefill_is_batched(native_prefill_path(native_official, rows));
}

inline bool native_prefill_keeps_fp32_experts(bool native_official) {
    return native_expert_act_fmt(native_official) == kExpertActFp32;
}

inline bool native_prefill_keeps_fp32_kv(bool native_official) {
    return sdsa_kv_fmt(native_official, "fp8") == kSdsaKvFp32;
}

inline bool native_prefill_uses_fp8_kv(bool native_official) {
    return sdsa_kv_is_fp8(sdsa_kv_fmt(native_official, "fp8"));
}

inline bool native_prefill_uses_q8_1_experts(bool native_official) {
    return native_expert_act_is_q8_1(native_expert_act_fmt(native_official));
}

/// Native official prompt GEMM. Window rows stay on BF16 MMVF. Prompt chunks of
/// 17..64 rows, including chat32's 31-row prefill, use the small BF16 tensor-core
/// path over restored BF16 weights. Wider native chunks keep cuBLAS BF16.
/// Neither native path rewrites projections to MXFP8.
enum NativePromptGemm {
    kPromptGemmWindowBf16 = 0,  ///< native window: BF16 MMVF
    kPromptGemmSmallBf16 = 1,   ///< native prompt 17..64: BF16 tensor-core window GEMM
    kPromptGemmCublasBf16 = 2,  ///< native prompt rows>64: cuBLAS BF16
    kPromptGemmPackWindow = 3,  ///< pack window: MXFP8 MMVQ
    kPromptGemmPackMxfp8 = 4,   ///< pack prompt: MXFP8 dense
};

constexpr int kNativeSmallPromptRowsMin = 17;
constexpr int kNativeSmallPromptRowsMax = 64;

inline int native_prompt_gemm(bool native_official, int rows) {
    if (!native_official) return rows > kRows ? kPromptGemmPackMxfp8 : kPromptGemmPackWindow;
    if (rows <= kRows) return kPromptGemmWindowBf16;
    if (rows >= kNativeSmallPromptRowsMin && rows <= kNativeSmallPromptRowsMax) return kPromptGemmSmallBf16;
    return kPromptGemmCublasBf16;
}

inline const char* native_prompt_gemm_name(int gemm) {
    if (gemm == kPromptGemmSmallBf16) return "native-small-bf16";
    if (gemm == kPromptGemmCublasBf16) return "native-cublas-bf16";
    if (gemm == kPromptGemmPackMxfp8) return "pack-mxfp8";
    if (gemm == kPromptGemmPackWindow) return "pack-window";
    return "native-window-bf16";
}

inline bool native_prompt_uses_small_bf16_gemm(bool native_official, int rows) {
    return native_prompt_gemm(native_official, rows) == kPromptGemmSmallBf16;
}

inline bool native_prompt_uses_mxfp8_gemm(bool native_official, int rows) {
    return native_prompt_gemm(native_official, rows) == kPromptGemmPackMxfp8;
}

/// Split-K workspace for the native small-prompt BF16 GEMM. Pack prompt buffers
/// never allocate it, so pack placement and expert residency stay unchanged.
inline uint64_t native_small_bf16_workspace_bytes(bool native_official, int64_t max_out) {
    if (!native_official || max_out <= 0) return 0;
    return 64ull * 64ull * (uint64_t) max_out * sizeof(float) +
           ((uint64_t) max_out + 63ull) / 64ull * sizeof(int32_t);
}

}  // namespace basalt::models::mistral5
