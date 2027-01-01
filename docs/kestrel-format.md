# `.kestrel` model format

A `.kestrel` directory is Kestrel's standalone product format. It extends the idea of a Basalt `.basalt` pack: after conversion the pack is complete on its own. The difference is precision and verification. `.kestrel` keeps official precision (BF16 dense, MXFP4 / EXL3 / NVFP4 as in the source) and does not rewrite weights to MXFP8. Conversion runs automatically on first load, and later loads verify the pack itself.

The official or source directory is optional after a verified conversion. `.kestrel` is the verified standalone product. After the first successful conversion, the original weights directory is no longer needed at all.

## What a pack contains

Format version 2 stores converted weights only. The original safetensors shards and their index files are not copied.

- realized weight images: `native-dense.bin` plus `native-experts.bin` for Nano, or `muse-native-dense.bin` for Muse, and `native-assistant.bin` when an assistant is packed. Each image has a `kestrel-weights-v2` index with tensor name, offset, size, dtype, and shape
- plan files: `model.lock`, `model.kir`, `execution.kplan`, and `hash.receipt`
- tokenizer, config, and chat-template files copied from the source
- vision settings and processor config when the source has them. Vision and MTP tensors live in the realized images
- `generation_config.json` copied verbatim when the source has that file
- packed Muse assistant config under `assistant/` when conversion was given `--assistant`. Assistant tensors live in `native-assistant.bin`
- `kestrel.manifest` with format version, source identity (original file hashes recorded at conversion), content hashes of every pack file, and a normalized `sampling` section

The engine indexes those realized images and reads tensor bytes from them. Load does not need the original-format shards.

Expected pack size is about the source weight size, because each tensor is stored once. Owner measurements of the previous double-size packs were Nano 59G to 118G, Muse 17G to 36G, and EXL3 38G to 76G. A version 2 pack should land near 59G, 17G, and 38G plus the small config, tokenizer, plan, and manifest files.

## Older double-size packs

Format version 1 packs copied the original shards and also wrote realized images, so they are about twice the source size. Those packs still load. `--model-dir DIR.kestrel` verifies the version 1 manifest and hashes, and the engine keeps indexing the copied shards. To get the smaller pack, convert again from the original source into a new `.kestrel` directory. A version 1 pack is not rewritten in place.

The `sampling` section records the source file name and content hash. Defaults are copied only from official files. If the source has `generation_config.json`, that file is kept verbatim. If it does not, the converter looks for `kestrel-source.json`, a sidecar that records the upstream official repo chain and official sampling params with provenance, and writes those official values into the package as `generation_config.json`. If neither file exists, or the files contain no sampling values, sampling is recorded as absent and serve keeps the current family defaults. The converter never invents values. Documented thinking / non-thinking presets are copied only when a README or chat template actually names those values.

## Convert

First load from an official or source directory writes a complete pack when `--cache` names a `.kestrel` directory, or when `--convert-kestrel` is set:

```sh
kestrel --model-dir SOURCE --cache MODEL.kestrel --check
kestrel --convert-kestrel --model-dir SOURCE --cache MODEL.kestrel
```

Conversion is atomic: files are written to `MODEL.kestrel.partial` and published only when the manifest verifies. A finished pack is idempotent. Partial output with a matching source identity resumes; any other partial output is refused.

`--unpinned-weights` still requires `--cache` and records an unpinned pack. Muse conversion with `--assistant` packs the assistant, so later loads do not need `--assistant`.

## Load and verify

```sh
kestrel --model-dir MODEL.kestrel --check
kestrel --cache MODEL.kestrel --check
```

Load verifies the manifest, format version, required files, and content hashes before GPU work. Later loads reuse `hash.receipt` when file identity is unchanged, the same way official receipts reuse hashes today. A missing file, tampered file, wrong version, or hash mismatch fails closed.

If the original source directory is still present, load also checks that those files still match the hashes recorded at conversion. A changed source is refused and does not serve a stale pack.

Serve uses packed sampling defaults when a request omits a value. Explicit request values still override. The process logs which defaults were applied.

## Acceptance gate

After the first conversion, the original weights directory is no longer needed.

1. Convert a source directory to `MODEL.kestrel`.
2. Move or delete the original directory entirely.
3. Load and serve from `MODEL.kestrel` alone. The pack must supply weight images, plan files, tokenizer, chat template, config, vision/processor config, MTP or assistant pieces when present, and sampling params. The pack self-verifies.
4. Corrupt one pack file and confirm load fails before GPU.

CPU acceptance covers this gate with a tiny fixture: convert, delete the source, encode a chat turn from the packed tokenizer and template, serve a mock request with packed sampling defaults, then tamper one file and refuse the load.

The same CPU test also checks three pack requirements. The manifest and the file listing contain no `.safetensors` file and no safetensors index. Packed weight image bytes stay within 1.1 times the converted tensor bytes, and each tensor occupies one non-overlapping range. Load with `--model-dir DIR.kestrel --check` succeeds after the original model directory is deleted.

## Delete originals safely

1. Convert and confirm `--check` accepts the `.kestrel` pack.
2. Load the pack once with `--model-dir MODEL.kestrel --check` after moving the source aside.
3. Keep the pack as the master copy. Delete the original directory only after that standalone check passes.

`.basalt` packs remain refused on the product path.
