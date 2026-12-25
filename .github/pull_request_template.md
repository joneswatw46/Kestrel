## Summary

<!-- What changed and why. -->

## Three-end pipeline

- [ ] Cloud changed product code and CPU unit tests only
- [ ] Cloud did not use weights, SSH, or GPU
- [ ] Every Bugbot bug comment was read; each was fixed with evidence or declined with a written reason
- [ ] CPU unit tests passed on this HEAD
- [ ] Bugbot reviewed this HEAD and is clean (a skip or pending review is not clean)
- [ ] Mac integration, pack, deploy, and receipt collection are still required after merge
- [ ] RTX5000 locked GPU receipts are still required; cloud or Mac green does not replace them

## Test plan

- [ ] CPU: `ctest --test-dir build -L tp1 --output-on-failure`
- [ ] Remaining Mac / RTX5000 work listed below

## Remaining Mac / RTX5000 work

<!-- List integration, pack, deploy, and GPU receipts still outstanding. -->
