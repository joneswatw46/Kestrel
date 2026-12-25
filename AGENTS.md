# Kestrel agent instructions

This repository uses a frozen three-end pipeline. Agents that do not read `.cursor/rules` must still follow this file.

## Cloud agents

Cloud agents develop product and kernel code, write CPU unit tests, and write secret-free docs and rules. Hand off a pull request.

Cloud agents get:

- no official weights
- no `.basalt` packs
- no SSH
- no GPU
- no deploy
- no RTX5000 lock

Cloud agents do not claim C1–C4 or V1 complete. Official weights stay off Git and off cloud agents.

Do not print IPs, SSH users, key paths, or full weight paths.

## Mac

After every Bugbot bug comment is fixed with evidence or declined with a written reason, Mac:

1. Integrates the candidate.
2. Re-runs CPU and integration checks.
3. Packs weight-free source.
4. Deploys to RTX5000.
5. Collects receipts.

Mac does not edit product or kernel code, including `third_party/basalt`.

## RTX5000

RTX5000 runs locked GPU build, load, generate, serve, and bench only. Receipts are required.

## Gates

- Cloud or Mac green tests do not replace RTX5000 receipts.
- Read every Bugbot bug comment, one by one, before Mac integration or GPU tests.
- Fix each finding with code and test evidence, or decline it with a written PR reason.
- Re-run CPU unit tests after a fix. Re-check Bugbot on the new HEAD.
- A Bugbot skip, pending review, or auto-mode skip is not a clean review.
- Merge product work only after Bugbot is clean on the HEAD under review and CPU unit tests pass on that tree.
- Do not claim GPU re-verification from the cloud.

## Cloud limits

- No official weights, `.basalt` packs, SSH keys, RTX5000 connection settings, lock files, or GPU credentials.
- No deploy, no SSH to RTX5000, no GPU tests.
- Do not restore `.mirasim/`.
- Do not force-push `main`.
- Do not skip git hooks.
- Do not commit directly to `main`.

Pipeline steps: [docs/phase0-pipeline.md](docs/phase0-pipeline.md).
