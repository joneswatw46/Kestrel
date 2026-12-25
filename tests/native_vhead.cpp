// CPU contract: native official greedy decode may use a derived BF16 verify head.
// Full-logit / diag-logits paths stay on the exact BF16 head. Pack decode still
// uses MXFP8 mx_vhead. Official weights stay BF16 / MXFP4; native load still
// refuses MXFP8 rewrite and .basalt.
#include "models/mistral5/native_prefill.hpp"
#include "models/mistral5/native_vhead.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace basalt::models::mistral5;

namespace {

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "native verify-head contract: %s\n", what);
        std::exit(1);
    }
}

}  // namespace

int main() {
    check(native_official_refuses_mxfp8_rewrite(), "native official still refuses MXFP8 rewrite of official weights");
    check(native_official_refuses_basalt_pack(), "native official still refuses a .basalt pack");

    check(native_verify_head_packs_bf16(true), "native official packs the verify proxy from restored BF16 head rows");
    check(!native_verify_head_uses_mxfp8_packer(true), "native official does not pack the BF16 head through the MXFP8 packer");
    check(!native_verify_head_packs_bf16(false), "pack path does not use the BF16 verify-head packer");
    check(native_verify_head_uses_mxfp8_packer(false), "pack path still packs mx_vhead from MXFP8 head rows");

    check(native_decode_uses_bf16_verify_head(true, true, true, false),
          "native official greedy decode selects the BF16 verify head");
    check(native_decode_head_path(true, true, true, false) == kHeadNativeBf16Verify,
          "native official greedy decode path is native-bf16-verify");
    check(std::strcmp(native_decode_head_path_name(kHeadNativeBf16Verify), "native-bf16-verify") == 0,
          "native BF16 verify-head path name");

    check(native_decode_keeps_exact_bf16_head(true, true, true, true),
          "native official diag-logits / full-logit paths stay on the exact BF16 head");
    check(native_decode_keeps_exact_bf16_head(true, true, false, false),
          "native official non-greedy sampling that needs exact scores stays on the exact BF16 head");
    check(native_decode_keeps_exact_bf16_head(true, false, true, false),
          "native official greedy decode without a proxy stays on the exact BF16 head");
    check(!native_decode_uses_bf16_verify_head(true, true, true, true),
          "native official full logits do not use the verify head");

    check(pack_decode_uses_mxfp8_verify_head(false, true, true, false), "pack greedy decode still uses MXFP8 mx_vhead");
    check(native_decode_head_path(false, true, true, false) == kHeadPackMxfp8Verify,
          "pack greedy decode path is pack-mxfp8-verify");
    check(native_decode_head_path(false, true, true, true) == kHeadPackExactMxfp8,
          "pack full-logit paths stay on the exact MXFP8 head");
    check(!pack_decode_uses_mxfp8_verify_head(true, true, true, false),
          "native official greedy decode does not select pack MXFP8 mx_vhead");

    check(native_prefill_path(true, 31) == kPrefillNativePrompt, "native official 31-row chat prefill stays on the native prompt path");
    check(!native_prefill_uses_mxfp8(true, 31), "native official 31-row prompt does not use MXFP8 projections");
    check(native_prompt_uses_small_bf16_gemm(true, 31), "native small-prompt GEMM for 31 rows is the BF16 path");
    check(native_prompt_gemm(true, 31) == kPromptGemmSmallBf16, "native 31-row prompt GEMM is native-small-bf16");
    check(!native_prompt_uses_mxfp8_gemm(true, 31), "native 31-row prompt GEMM is not MXFP8");
    check(std::strcmp(native_prompt_gemm_name(kPromptGemmSmallBf16), "native-small-bf16") == 0,
          "native small-prompt GEMM name is native-small-bf16");
    return 0;
}
