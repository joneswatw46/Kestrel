## Summary

<!-- What changed and why. Do not print IPs, SSH users, key paths, or full weight paths. -->

## Development and evidence

- Development platform (Cursor Cloud Agent or Codex Cloud) —
- Base SHA —
- Tested HEAD SHA (or docs-only exemption) —
- Evidence (commands and results for this HEAD, or exemption reason, without secrets) —

## Documentation-only exception

Documentation-only changes are prose, rules, and process text. They do not require verification: no CPU unit-test gate, no Mac integration retest, no RTX5000 GPU receipts, and no exclusive GPU lock. Files under `docs/` that are test fixtures, receipts used by tests, or machine-readable inputs are not documentation-only. Those files still run the CPU suite. A change to `docs/results/t37-sm120.csv` still runs `ctest -L tp1`. Code changes still follow the normal cloud unit-test / Mac integration / RTX5000 GPU flow. Bugbot comments on a docs PR still get read; a docs finding can be fixed in docs without code or test evidence.

## Checklist

- [ ] CPU unit tests passed on this HEAD, or this PR is documentation-only prose, rules, or process text and does not change a docs fixture, receipt used by tests, or machine-readable input
- [ ] No secrets, weights, `.basalt` packs, SSH material, or GPU credentials are in this PR
- [ ] Every Bugbot bug comment was read; each was fixed with matching evidence or declined with a written reason. A docs finding can be fixed in docs without code or test evidence
- [ ] Bugbot reviewed this HEAD (a skip, pending review, or auto-mode skip is not a review)
- [ ] GPU results are not claimed from cloud or Mac tests
- [ ] C1–C4 and V1 complete are not claimed without RTX5000 receipts

## Three-end pipeline

- [ ] Cloud changed product/kernel code, CPU unit tests, or secret-free docs/rules only
- [ ] If this change is code, it follows the normal cloud unit-test / Mac integration / RTX5000 GPU flow
- [ ] Product, kernel, engine-build, CMake, pack, deploy, GPU-bench, or GPU-test changes still require Mac pack, deploy, and RTX5000 receipts after merge. GPU tests include `tests/*.cu` and CUDA test sources such as `tests/vision_weights.cpp`, `tests/vision_patch.cpp`, and `tests/vision_text.cpp`
- [ ] If this change can affect the RTX5000 build, pack, deploy, or GPU tests, Mac pack, deploy, and RTX5000 receipts are still required
- [ ] If this change is documentation-only prose, rules, or process text, it does not require verification: no CPU unit-test gate, no Mac integration retest, no RTX5000 GPU receipts, and no exclusive GPU lock
- [ ] Docs fixtures, receipts used by tests, and machine-readable inputs under `docs/` still run the CPU suite
- [ ] Cloud or Mac green does not replace RTX5000 receipts for product, kernel, build, pack, deploy, GPU tests, or other real-machine GPU work
- [ ] Once this PR's CPU unit tests all pass (`ctest -L tp1`, or the documentation-only exemption) and Bugbot has reviewed the current HEAD with no unresolved findings (each finding fixed or declined with a written reason), the PR is merged automatically. Owner manual approval is not required
- [ ] Deploy to the RTX5000 stays automatic. GPU testing on the RTX5000 starts only when the owner explicitly says to run it
- [ ] After a PR is merged, delete that PR branch locally and on the remote. Keep `main`. Never delete `main`. Do not delete a branch that still has an open PR or unmerged unique work. After a PR is merged, the Mac assembly/integration step pulls the latest `main`

## Test plan

- [ ] CPU: `ctest --test-dir build -L tp1 --output-on-failure` unless this PR is documentation-only prose, rules, or process text. Changes to tests, CMake, tools, or docs fixtures, receipts used by tests, and machine-readable inputs still run this suite
- [ ] Remaining Mac / RTX5000 work listed below

## Remaining Mac / RTX5000 work

<!-- List integration, pack, deploy, and GPU receipts still outstanding. Write none when the change is documentation-only prose, rules, or process text. -->
