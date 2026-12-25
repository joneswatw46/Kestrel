# Kestrel agent instructions

This repository uses a frozen three-end pipeline. Follow it on every task.

## Roles

- **Cloud** writes product code and CPU unit tests, opens and updates PRs, and merges only after the gates below. Cloud gets no weights, SSH, or GPU.
- **Mac** integrates the candidate, packs source, deploys, and collects receipts. Mac does not edit product or kernel code.
- **RTX5000** runs locked GPU tests and produces the receipts that close a GPU claim.

Cloud or Mac green does not replace RTX5000 receipts.

## Gates

1. Read every Bugbot bug comment on the PR, one by one, before Mac integration or GPU tests.
2. Fix each finding with code and test evidence, or decline it with a written PR reason.
3. Re-run CPU unit tests after the fix. Re-check Bugbot on the new HEAD.
4. Do not treat a Bugbot skip, pending review, or auto-mode skip as a clean review.
5. Do not claim GPU re-verification from the cloud.

## Cloud limits

- No official weights, `.basalt` packs, SSH keys, RTX5000 connection settings, lock files, or GPU credentials.
- No deploy, no SSH to RTX5000, no GPU tests.
- Do not restore `.mirasim/`.
- Do not force-push `main`.
- Do not skip git hooks.

Pipeline steps: [docs/phase0-pipeline.md](docs/phase0-pipeline.md).
