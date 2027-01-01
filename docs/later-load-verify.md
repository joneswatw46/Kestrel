# Later-load hash verification

Later `--check`, CLI ready, and HTTP ready reuse a stored hash when the official files are unchanged. The same process verifies once. Fail-closed identity and layout checks stay in place.

Nano EXL3 uses the same receipt rule. `hash.receipt` records each EXL3 file's identity and SHA-256. A later load rehashes only when size, mtime, inode, or the file set changes. The engine cache file names include the verified `content_id`, so an EXL3 directory and an official Nano directory do not overwrite each other's `~/.kestrel` images.

A `.kestrel` pack verifies `kestrel.manifest` and the recorded content hashes the same way. Format version 2 packs contain converted weight images and no original safetensors; the loader indexes those images. Format version 1 packs still load and keep their copied shards. Later pack loads reuse `hash.receipt` when pack file identity is unchanged. A missing file, tampered file, wrong format version, or hash mismatch fails closed before GPU. If the original source directory is still present, its hashes must still match the source identity recorded at conversion.

## Receipt reuse

`hash.receipt` records schema, resolved roots, the official file set, SHA-256, and `dev` / `ino` / `size` / `mtime_ns` / `ctime_ns`. Later load reuses those hashes only when every recorded field still matches the live files.

Reuse is skipped, and the official bytes are hashed again, when:

- the receipt is missing or corrupt
- schema, roots, or the file set differ
- any identity field changed
- timestamps are coarse (second-or-worse ticks)

After a receipt reuse, pin, `model.lock`, layout, KIR, and assistant checks still run. A receipt cannot override `model.lock`. A reused hash that disagrees with the lock fails before GPU.

## One verify per process

The launcher, `text/server.py`, and Basalt each verify once in their own process. A later call in that same process re-stats the official files, the EXL3 files, or the `.kestrel` pack files. If identity is unchanged and timestamps are fine-grained, it does not hash and does not fork verify again. Coarse timestamps refuse same-process reuse and rehash or full-verify. If identity changed, the process runs a full verify and fails closed. A verified flag is not shared across processes. Later Muse verify still refuses a `.basalt` pack in the plan directory, including a separate cache.

After load-time verification, same-process generate, HTTP, and `open_native` do not re-verify while identity is unchanged.

## Logs

Verify logs phase timestamps and whether the receipt was reused or the files were rehashed. Logs do not print weight paths.

## Fail-closed gates

Missing files, `.basalt`, pin mismatch, lock / KIR / kplan mismatch, layout / content / kernel mismatch, a missing or wrong assistant, a target-only silent upgrade, and a source change during verify still fail before GPU.
