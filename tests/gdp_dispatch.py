"""Execute pinned upstream dispatch predicates with synthetic metadata only.

No torch/vLLM installation or GPU arithmetic is emulated. Supply the official
gdp.py at revision 16916ca8 and its SHA-256 must match before AST extraction.
"""
import ast
import hashlib
import itertools
import json
from pathlib import Path
from types import SimpleNamespace as NS
import sys


SHA256 = '9ebe8e459f49a91a97efcae263511f48df8dcc3a25cf14b0d84a7f399059f3b9'


def audit(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError('upstream gdp.py digest mismatch')
    tree = ast.parse(raw)
    methods = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
               and n.name == '_use_fused_decode_prep']
    assert len(methods) == 1
    method = methods[0]
    # Retain upstream control flow verbatim; annotations need no runtime imports.
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    class LoRA:
        pass
    envs = NS(VLLM_BATCH_INVARIANT=False)
    context = NS(cudagraph_runtime_mode='none')
    scope = dict(get_forward_context=lambda: context,
                 CUDAGraphMode=NS(PIECEWISE='piecewise'),
                 BaseLayerWithLoRA=LoRA, envs=envs, MAX_NUM_LOGITS=128)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 str(path), 'exec'), scope)
    select = scope['_use_fused_decode_prep']
    checked = selected = 0
    # Independent oracle: enumerate admissible metadata tuples, then require
    # all vetoes absent. Includes prefill/decode mixtures and spec mismatches.
    admitted = {(0, 0, 1, 0), (0, 3, 0, 1), (0, 3, 1, 1)}
    for prefills, spec, decodes, spec_decodes in itertools.product((0, 1), (0, 3), (0, 1), (0, 1)):
        metadata = NS(num_prefills=prefills, num_decodes=decodes,
                      num_spec_decodes=spec_decodes)
        for piecewise, invariant, lora, kernel, window, heads in itertools.product(
                (False, True), (False, True), (False, True), (3, 4),
                (False, True), (24, 32, 33)):
            context.cudagraph_runtime_mode = 'piecewise' if piecewise else 'none'
            envs.VLLM_BATCH_INVARIANT = invariant
            layer = NS(num_spec=spec, conv_kernel_size=kernel,
                       cake_windows={1 + spec} if window else set(),
                       local_v_heads=heads, num_householder=3,
                       w_decay_beta=LoRA() if lora else object(),
                       _metadata=lambda: metadata)
            expected = ((prefills, spec, decodes, spec_decodes) in admitted
                        and not any((piecewise, invariant, lora))
                        and kernel == 4 and window and heads in (24, 32))
            assert select(layer, metadata) == expected
            assert select(layer) == expected  # runtime metadata lookup path
            checked += 2
            selected += int(expected) * 2
    context.cudagraph_runtime_mode = 'none'
    layer._metadata = lambda: None
    assert select(layer) is False

    # Execute the upstream constructor's ll_bf16 eligibility expression.
    assignments = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Attribute) and t.attr == 'll_bf16_decay_beta'
                           for t in n.targets)]
    assert len(assignments) == 1
    expr = compile(ast.Expression(assignments[0].value), str(path), 'eval')
    helper_cases = 0
    for capability, invariant, available, dtype, hidden in itertools.product(
            (90, 100, 103, 120), (False, True), (False, True), ('bf16', 'fp32'), (3072, 3073)):
        platform = NS(is_cuda=lambda: True,
                      is_device_capability=lambda pair: capability == pair[0] * 10 + pair[1],
                      is_device_capability_family=lambda family: capability // 10 == family // 10)
        envs.VLLM_BATCH_INVARIANT = invariant
        eligible = eval(expr, dict(LL_BF16_DISPATCH_MAX_TOKENS=32, envs=envs,
                        current_platform=platform,
                        is_ll_bf16_gemm_available=lambda: available,
                        self=NS(w_decay_beta=NS(weight=NS(dtype=dtype))),
                        torch=NS(bfloat16='bf16'), hidden_size=hidden))
        expected = (capability in (90, 100, 103) and not invariant
                    and available and dtype == 'bf16' and hidden == 3072)
        assert eligible == expected
        helper_cases += 1
    return dict(upstream_sha256=SHA256, dispatch_cases=checked + 1,
                fused_selected=selected, helper_cases=helper_cases,
                sm120_ll_bf16=False, actual_runtime='not_executed',
                numerical_acceptance='not_tested')


if __name__ == '__main__':
    print(json.dumps(audit(sys.argv[1]), sort_keys=True))
