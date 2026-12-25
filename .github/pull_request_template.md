## Summary

<!-- What changed and why. Do not print IPs, SSH users, key paths, or full weight paths. -->

## Checklist

- [ ] CPU unit tests passed on this HEAD, or this PR is docs/rules-only
- [ ] No secrets, weights, `.basalt` packs, SSH material, or GPU credentials are in this PR
- [ ] Every Bugbot bug comment was read; each was fixed with matching evidence or declined with a written reason
- [ ] Bugbot reviewed this HEAD (a skip, pending review, or auto-mode skip is not a review)
- [ ] GPU results are not claimed from cloud or Mac tests
- [ ] C1–C4 and V1 complete are not claimed without RTX5000 receipts

## Three-end pipeline

- [ ] Cloud changed product/kernel code, CPU unit tests, or secret-free docs/rules only
- [ ] If this change needs real-machine GPU work, Mac pack, deploy, and RTX5000 receipts are still required after merge
- [ ] If this change is docs/rules-only, it does not take the exclusive RTX5000 lock and does not need GPU receipts
- [ ] Cloud or Mac green does not replace RTX5000 receipts when GPU work is required

## Test plan

- [ ] CPU: `ctest --test-dir build -L tp1 --output-on-failure` when product or kernel code changed
- [ ] Remaining Mac / RTX5000 work listed below

## Remaining Mac / RTX5000 work

<!-- List integration, pack, deploy, and GPU receipts still outstanding. Write none when the change is docs/rules-only. -->
