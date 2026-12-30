# Kestrel agent instructions

This repository uses a frozen three-end pipeline. Agents that do not read `.cursor/rules` must still follow this file.

## Documentation-only exception

Documentation-only changes are prose, rules, and process text. They do not require verification: no CPU unit-test gate, no Mac integration retest, no RTX5000 GPU receipts, and no exclusive GPU lock. Files under `docs/` that are test fixtures, receipts used by tests, or machine-readable inputs are not documentation-only. Those files still run the CPU suite. A change to `docs/results/t37-sm120.csv` still runs `ctest -L tp1` because `weight-plan` and `weight-benchmark` read it. Code changes still follow the normal cloud unit-test / Mac integration / RTX5000 GPU flow. Bugbot comments on a docs PR still get read; a docs finding can be fixed in docs without code or test evidence.

## Cloud agents

**Route product and kernel work**

- Before every Grok Build dispatch, run `git status --porcelain=v1 --untracked-files=all` in the sending Mac checkout. Require success and empty output (no tracked changes, staged changes or untracked files). Verify `origin` is `joneswatw46/Kestrel` on GitHub and the current branch is published there with local HEAD equal to its live remote tip and the agreed baseline SHA.
- Stop on any failed or uncertain check, mismatch, or private files (including ignored weights, packs, receipts, locks or secrets). Preserve existing changes. If dirty, use a separate worktree for the published baseline branch. If that branch is already checked out or missing locally, clone it from the verified origin into a new directory. Repeat all checks in the new checkout.
- Only then may Grok Build use Cursor Cloud Agent (`cursor-agent cloud send`). Never use `--push` or send a full conversation. Codex Desktop/CLI uses Codex Cloud (`codex exec --cloud --env <verified-environment-ID> --json` on supported clients). See `docs/phase0-pipeline.md` for environment and CLI checks.
- In the target cloud, work directly. Never dispatch recursively, fall back automatically to another account or platform, or edit product or kernel code on Mac. Report access blockers.
- Use an isolated Git worktree, one unique branch and one PR per task. Send fixes back to the original task on the same platform first. Keep the Bugbot, Mac and RTX5000 gates and the documentation-only exception unchanged.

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

After every Bugbot bug comment is read and either fixed with matching evidence or declined with a written reason, Mac integrates the candidate. Documentation-only prose, rules, and process text do not require Mac integration retest.

Real-machine GPU work includes product, kernel, and engine-build changes, including `third_party/basalt`. If a change can affect the RTX5000 build, pack, deploy, or GPU tests, it also needs that work. That includes `CMakeLists.txt`, `tools/source_pack.py`, `tools/rtx5000_deploy.py`, GPU benches, `tests/*.cu`, and CUDA/GPU test sources such as `tests/vision_weights.cpp`, `tests/vision_patch.cpp`, and `tests/vision_text.cpp`. For those changes Mac packs weight-free source, deploys to RTX5000, and collects receipts. Cloud cannot finish the Basalt engine build. Documentation-only prose, rules, and process text do not take the exclusive RTX5000 lock and do not need GPU receipts.

Mac does not edit product or kernel code, including `third_party/basalt`.

## RTX5000

RTX5000 runs locked GPU build, load, generate, serve, and bench only. Receipts are required for that GPU work.

## Gates

- Cloud or Mac green tests do not replace RTX5000 receipts for product, kernel, build, pack, deploy, GPU tests, or other real-machine GPU work.
- Run the CPU suite unless the change is documentation-only prose, rules, or process text. Changes to tests, CMake, tools, or docs fixtures, receipts used by tests, and machine-readable inputs still run `ctest -L tp1`.
- Read every Bugbot bug comment, one by one, before Mac integration or GPU tests. Bugbot comments on a docs PR still get read.
- Fix a code finding with code and test evidence. Fix a docs, rule, or process finding in the docs or rules. A docs finding can be fixed in docs without code or test evidence.
- Decline a finding only when it is wrong, and write the reason on the PR. A decline is not a fix.
- Re-run the checks that match the change. Documentation-only prose, rules, and process text do not require verification, so they have no CPU unit-test gate and no Mac integration retest. Docs fixtures, receipts used by tests, and machine-readable inputs still run the CPU suite. Re-check Bugbot on the new HEAD.
- A Bugbot skip, pending review, or auto-mode skip is not a clean review.
- Merge product work only after Bugbot is clean on the HEAD under review and CPU unit tests pass on that tree. Documentation-only prose, rules, and process text do not require the CPU unit-test gate.
- After a PR is merged, delete that PR branch locally and on the remote. Keep `main`. Never delete `main`. Do not delete a branch that still has an open PR or unmerged unique work. After merge, local checkout should return to `main` and sync with `origin/main`.
- Do not claim GPU re-verification from the cloud.

## Cloud limits

- No official weights, `.basalt` packs, SSH keys, RTX5000 connection settings, lock files, or GPU credentials.
- No deploy, no SSH to RTX5000, no GPU tests.
- Do not restore `.mirasim/`.
- Do not force-push `main`.
- Do not skip git hooks.
- Do not commit directly to `main`.

## After merge

After a PR is merged, delete that PR branch locally and on the remote. Keep `main`. Never delete `main`. Do not delete a branch that still has an open PR or unmerged unique work. After merge, local checkout should return to `main` and sync with `origin/main`.

Pipeline steps: [docs/phase0-pipeline.md](docs/phase0-pipeline.md).
