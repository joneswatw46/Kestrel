## Summary

<!-- What changed and why. Do not print IPs, SSH users, key paths, or full weight paths. -->

## Checklist

- [ ] CPU unit tests passed on this HEAD
- [ ] No secrets, weights, `.basalt` packs, SSH material, or GPU credentials are in this PR
- [ ] Every Bugbot bug comment was read; each was fixed with evidence or declined with a written reason
- [ ] Bugbot reviewed this HEAD (a skip, pending review, or auto-mode skip is not a review)
- [ ] GPU results are not claimed from cloud or Mac tests
- [ ] C1–C4 and V1 complete are not claimed without RTX5000 receipts

## Three-end pipeline

- [ ] Cloud changed product/kernel code, CPU unit tests, or secret-free docs/rules only
- [ ] Mac integration, weight-free pack, deploy, and receipt collection are still required after merge
- [ ] RTX5000 locked GPU receipts are still required; cloud or Mac green does not replace them

## Test plan

- [ ] CPU: `ctest --test-dir build -L tp1 --output-on-failure`
- [ ] Remaining Mac / RTX5000 work listed below

## Remaining Mac / RTX5000 work

<!-- List integration, pack, deploy, and GPU receipts still outstanding. -->
