// CPU contract: native official product prefill/generate loads official weights
// and runs Basalt's fast compute path. Pack prompt chunks still use MXFP8
// projections. Native chunks stay batched and do not rewrite weights to MXFP8.
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/native_expert_act.hpp"
#include "models/mistral5/native_kv.hpp"
#include "models/mistral5/native_prefill.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace basalt::models::mistral5;

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "native prefill contract: %s\n", what);
        std::exit(1);
    }
}

}  // namespace

int main() {
    check(kRows == 16, "decode window stays 16 rows");

    check(native_prefill_path(true, 1) == kPrefillNativeWindow, "native official decode stays on the native window path");
    check(native_prefill_path(true, 7) == kPrefillNativeWindow, "native official 7-token prefill stays on the native window path");
    check(native_prefill_path(true, 16) == kPrefillNativeWindow, "native official 16-row window stays native");
    check(native_prefill_path(true, 17) == kPrefillNativePrompt, "native official rows>16 use the batched native prompt path");
    check(native_prefill_path(true, 31) == kPrefillNativePrompt, "native official 31-row chat prefill stays on the native prompt path");
    check(native_prefill_path(true, 512) == kPrefillNativePrompt, "native official 512-token prefill stays batched native");
    check(!native_prefill_uses_mxfp8(true, 7), "native official 7-token prefill does not rewrite projections to MXFP8");
    check(!native_prefill_uses_mxfp8(true, 17), "native official rows>16 do not rewrite projections to MXFP8");
    check(!native_prefill_uses_mxfp8(true, 31), "native official 31-row prompt does not rewrite projections to MXFP8");
    check(!native_prefill_uses_mxfp8(true, 512), "native official 512-token prefill does not rewrite projections to MXFP8");
    check(native_prompt_uses_small_bf16_gemm(true, 17), "native official 17-row prompt uses the small BF16 GEMM");
    check(native_prompt_uses_small_bf16_gemm(true, 31), "native official 31-row prompt uses the small BF16 GEMM");
    check(native_prompt_uses_small_bf16_gemm(true, 64), "native official 64-row prompt uses the small BF16 GEMM");
    check(!native_prompt_uses_small_bf16_gemm(true, 16), "native official 16-row window stays on BF16 MMVF");
    check(!native_prompt_uses_small_bf16_gemm(true, 65), "native official rows>64 stay on cuBLAS BF16");
    check(native_prompt_gemm(true, 31) == kPromptGemmSmallBf16, "native 31-row prompt GEMM is the new BF16 path");
    check(!native_prompt_uses_mxfp8_gemm(true, 31), "native 31-row prompt GEMM is not MXFP8");
    check(native_prompt_gemm(true, 512) == kPromptGemmCublasBf16, "native 512-row prompt stays on cuBLAS BF16");
    check(native_prompt_gemm(false, 31) == kPromptGemmPackMxfp8, "pack 31-row prompt still uses MXFP8 projections");

    // Runtime chunking. off_card()/experts_off stays true with every expert in VRAM, so native official
    // uses all_on_card. With every expert resident the native threshold is kRows, not 32 and not 320.
    const bool resident = true;
    const bool doorbell_up = true;
    check(native_prompt_chunk_from(true, resident, doorbell_up) == kRows,
          "native official with every expert on the card chunks above the 16-row window");
    check(native_prompt_chunk_from(true, false, doorbell_up) == kNativeCopiedFrom,
          "native official keeps the 320-row threshold when experts are missing from the card");
    check(native_prompt_chunk_from(false, resident, doorbell_up) == kNativeCopiedFrom,
          "pack keeps the 320-row threshold while experts_off stays true");
    check(native_prompt_chunk_from(false, false, false) == 2 * kRows, "pack with experts_off false still chunks from 32 rows");

    check(!native_prefill_selects_prompt_chunk(true, 7, resident, doorbell_up),
          "native official 7-row short8 stays a window even with every expert on the card");
    check(native_prefill_runtime_gemm(true, 7, resident, doorbell_up) == kPromptGemmWindowBf16,
          "native official 7-row short8 stays on window BF16 GEMV");
    check(native_prefill_selects_prompt_chunk(true, 31, resident, doorbell_up),
          "native official chat32 31-row prefill selects a prompt chunk when every expert is on the card");
    check(native_prefill_runtime_gemm(true, 31, resident, doorbell_up) == kPromptGemmSmallBf16,
          "native official chat32 31-row prefill selects the small BF16 GEMM");
    check(native_prefill_selects_prompt_chunk(true, 47, resident, doorbell_up),
          "native official 47-row prefill selects a prompt chunk");
    check(native_prefill_runtime_gemm(true, 47, resident, doorbell_up) == kPromptGemmSmallBf16,
          "native official 47-row prefill selects the small BF16 GEMM");
    check(native_prefill_selects_prompt_chunk(true, 64, resident, doorbell_up),
          "native official 64-row prefill selects a prompt chunk");
    check(native_prefill_runtime_gemm(true, 64, resident, doorbell_up) == kPromptGemmSmallBf16,
          "native official 64-row prefill selects the small BF16 GEMM");
    check(native_prefill_selects_prompt_chunk(true, 511, resident, doorbell_up),
          "native official 511-row prefill selects a prompt chunk");
    check(native_prefill_runtime_gemm(true, 511, resident, doorbell_up) == kPromptGemmCublasBf16,
          "native official 511-row prefill selects cuBLAS BF16");
    check(!native_prefill_selects_prompt_chunk(true, 31, false, doorbell_up),
          "native official 31-row prefill stays a window tail when experts are missing from the card");
    check(native_prefill_runtime_gemm(true, 31, false, doorbell_up) == kPromptGemmWindowBf16,
          "native official 31-row prefill with missing experts stays on window BF16 GEMV");
    check(!native_prefill_selects_prompt_chunk(false, 31, resident, doorbell_up),
          "pack 31-row prefill stays a window tail under the unchanged 320-row threshold");
    check(native_prefill_runtime_gemm(false, 31, resident, doorbell_up) == kPromptGemmPackWindow,
          "pack 31-row prefill stays on the pack window path");
    check(native_prefill_runtime_gemm(false, 511, resident, doorbell_up) == kPromptGemmPackMxfp8,
          "pack 511-row prompt still uses MXFP8 projections");
    check(native_small_bf16_workspace_bytes(true, 12288) > 0, "native prompt placement reserves the small BF16 GEMM workspace");
    check(native_small_bf16_workspace_bytes(false, 12288) == 0, "pack prompt placement does not reserve native small BF16 workspace");
    check(native_prefill_is_batched(native_prefill_path(true, 512)), "native official 512-token prefill stays batched");
    check(native_prefill_uses_w4a8(true, 512), "native official 512-token prefill uses W4A8 MXFP4 experts");
    check(!native_prefill_uses_w4a8(true, 7), "native official short window does not use W4A8 prompt experts");
    check(!native_prefill_is_batched(native_prefill_path(true, 7)), "native official short window is not a prompt chunk");
    check(std::strcmp(native_prefill_path_name(kPrefillNativePrompt), "native-prompt") == 0,
          "native prompt path name is native-prompt");

    check(!native_prefill_keeps_fp32_experts(true), "native official prefill does not keep FP32 expert activations");
    check(native_prefill_uses_q8_1_experts(true), "native official prefill selects q8_1 experts");
    check(native_expert_act_is_q8_1(native_expert_act_fmt(true)), "native official prefill selects q8_1 experts");
    check(!native_prefill_keeps_fp32_kv(true), "native official prefill does not keep FP32 KV");
    check(native_prefill_uses_fp8_kv(true), "native official prefill selects FP8 KV");
    check(sdsa_kv_is_fp8(sdsa_kv_fmt(true, "fp8")), "native official prefill selects FP8 KV");

    check(native_prefill_path(false, 1) == kPrefillPackWindow, "pack decode stays on the pack window path");
    check(native_prefill_path(false, 16) == kPrefillPackWindow, "pack 16-row window stays pack");
    check(native_prefill_path(false, 17) == kPrefillPackMxfp8, "pack rows>16 still use MXFP8 prompt projections");
    check(native_prefill_path(false, 512) == kPrefillPackMxfp8, "pack 512-token prefill still uses MXFP8");
    check(native_prefill_uses_mxfp8(false, 512), "pack 512-token prefill selects MXFP8");
    check(native_prefill_is_batched(native_prefill_path(false, 512)), "pack 512-token prefill stays batched");
    check(native_prefill_uses_w4a8(false, 512), "pack 512-token prefill still uses W4A8 experts");
    check(native_expert_act_fmt(false) == kExpertActQ8_1, "pack path keeps q8_1 expert activations");
    check(sdsa_kv_fmt(false, "fp8") == kSdsaKvFp8, "pack path keeps FP8 KV");
    check(std::strcmp(native_prefill_path_name(kPrefillPackMxfp8), "pack-mxfp8") == 0, "pack MXFP8 path name stays pack-mxfp8");
    return 0;
}
