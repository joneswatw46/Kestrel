# Later-load hash verification

Placeholder for this PR. Product code is unchanged on this HEAD.

Goal: shorten later `--check`, CLI ready, and HTTP ready. Restore identity-bound `hash.receipt` reuse. Verify once per process. Keep fail-closed identity and layout checks. After load-time verification, if weight identity is unchanged, the same process should not keep verifying.
