## Summary

<!-- What changed and why. Do not print IPs, SSH users, key paths, or full weight paths. -->

## Documentation-only exception

Documentation-only changes, including rules, docs, and process text, do not require verification. Docs-only changes have no CPU unit-test gate, no Mac integration retest, no RTX5000 GPU receipts, and no exclusive GPU lock. Code changes still follow the normal cloud unit-test / Mac integration / RTX5000 GPU flow. Bugbot comments on a docs PR still get read; a docs finding can be fixed in docs without code or test evidence.

## Checklist

- [ ] CPU unit tests passed on this HEAD, or this PR is documentation-only
- [ ] No secrets, weights, `.basalt` packs, SSH material, or GPU credentials are in this PR
- [ ] Every Bugbot bug comment was read; each was fixed with matching evidence or declined with a written reason. A docs finding can be fixed in docs without code or test evidence
- [ ] Bugbot reviewed this HEAD (a skip, pending review, or auto-mode skip is not a review)
- [ ] GPU results are not claimed from cloud or Mac tests
- [ ] C1–C4 and V1 complete are not claimed without RTX5000 receipts

## Three-end pipeline

- [ ] Cloud changed product/kernel code, CPU unit tests, or secret-free docs/rules only
- [ ] If this change is code, it follows the normal cloud unit-test / Mac integration / RTX5000 GPU flow
- [ ] Product, kernel, or engine-build changes still require Mac pack, deploy, and RTX5000 receipts after merge
- [ ] If this change is documentation-only, it does not require verification: no CPU unit-test gate, no Mac integration retest, no RTX5000 GPU receipts, and no exclusive GPU lock
- [ ] Cloud or Mac green does not replace RTX5000 receipts for product, kernel, or other real-machine GPU work

## Test plan

- [ ] CPU: `ctest --test-dir build -L tp1 --output-on-failure` unless this PR is documentation-only. Changes to tests, CMake, or tools still run this suite
- [ ] Remaining Mac / RTX5000 work listed below

## Remaining Mac / RTX5000 work

<!-- List integration, pack, deploy, and GPU receipts still outstanding. Write none when the change is documentation-only. -->
