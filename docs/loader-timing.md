# Native service startup timing

Each `kestrel-startup ` line on service stderr carries a JSON object. Strip the prefix before parsing. For example, a dense cache hit might produce

```json
{"stage":"dense_cache","start_us":12000000,"duration_us":281,"detail":"reuse"}
```

On Linux, `start_us` is a system monotonic timestamp in microseconds shared across the launcher, Python service and native engine. Sort by timestamp because the engine uses a separate stderr pipe. Intervals include their children and may overlap. To measure startup through HTTP readiness, subtract the start of `launcher` from `ready.start_us + ready.duration_us`. Direct Python starts use the duration of `ready` alone.

| Stage | What it measures |
| --- | --- |
| `launcher`, `launcher_verify` | Launcher entry through handoff to Python, including initial plan creation or verification |
| `ready`, `python_verify` | Python service entry through listener setup, including pack preparation and startup plan verification. Verification identifies `raw` or `v2`. |
| `engine_ready` | Engine startup through READY and service-side checks. Auto-tune trials carry `trial`. |
| `native_open` | Inclusive native verification, parsing and recipe binding, before GPU planning |
| `native_verify`, `native_parse_bind` | Verification and subsequent indexing and binding within the open. Binding identifies Nano MXFP4, unpinned Nano, Muse, uniform EXL3 or mixed EXL3. |
| `dense_cache`, `expert_cache` | Native image preparation, with `build` or `reuse` |
| `file_reads` | Startup read round through worker stream synchronization and completion drain. The mode is `direct`, `buffered` or `mixed` based on actual fallback bytes. |
| `dense_read`, `expert_ram_read`, `expert_vram_read` | Wall intervals from first worker task to last placement or copy enqueue for each destination. Mirrored reads count in both expert intervals. |
| `parallel_read` | Wall interval from the first split host read to the last half landing. Included in `file_reads`, even when a direct read falls back to buffered I/O. |
| `w_down_permute`, `vram_seed` | Preparing sparse MXFP4 down projections and seeding expert slots from RAM |

Only stages that run produce events. For example, Muse has no expert tier. Device reads can overlap RAM reads and seeding from RAM is separate from reading experts straight to a device. No additional synchronization is required for timing.

### Layer pipeline

On Linux, a hit on the private column layout lets the loader hand off a
complete RAM layer to one worker for parallel SHA-256 verification, repair
if needed, registration and ordered seeding. The queue holds callbacks for
already allocated layers. If the worker cannot start, the last reader runs
the callback inline. A miss keeps the concurrent inline conversion and write
path. Seeding on the tier's copy stream includes synchronization.

For direct reads, the existing three early RAM readers may continue into
independent cache hits while the other readers finish dense device transfers.
They stop at the first intervening dependent or buffered host range. The
loader still selects the file descriptors and handles short reads as before.
Layers needing registration alone (including native EXL3) register as they
land, then seed in one batch at attach. Bounded registration, shared mappings
and mixed RAM/device homes retain their barriers. Muse has no expert tier.

| Stage | Interval |
| --- | --- |
| `w_down_cache` | Selecting the native engine layout for the tier. `reuse` is provisional until verification. |
| `w_down_verify` | Checking the SHA-256 of each landed expert before registration. `build` indicates a mismatch. |
| `expert_pin` | An inline or background attempt to register a completed RAM layer. |
| `layer_drain` | Time from the last reader joining until the completion worker joins, including any remaining verification, registration and seed work. |
| `w_down_repair` | Regenerating a failed layer from the verified source tensors. |
| `w_down_permute` | CPU conversion on a miss (`build`) or a `reuse` marker without conversion. |
| `w_down_write` | Hashing a completed layer and writing its final bytes into the private temporary. |
| `w_down_publish` | Publishing the completed image and its receipt after the readers and seeds finish. |
| `w_down_readback` | Checking the synced temporary against every SHA-256 digest before replacement. Also used to prove a legacy orphan matches, or verify a row hit before cleanup. |
| `w_down_cleanup` | Retiring obsolete engine files for this content ID after successful verification. |
| `vram_seed` | One per pipelined layer, otherwise the original whole-tier interval. |

Use the union of repeated intervals for wall time. Intersect those intervals
with `expert_ram_read` to see work done during the read sweep. An earlier
start for expert reads can lengthen that window while overlapping `dense_read`.
Compare the union and `file_reads`, including `layer_drain`, before attributing
a change to storage or to layer work. Even on a read error, all queued work
joins before returning. Publication and attach finish before READY.

The native MXFP4 engine cache holds one image per content ID. Its v2
mapping records the packing rules, geometry, row or column layout, file
identity, ordered SHA-256 digests (32 bytes per expert) and a checksum of
the receipt. A column hit checks the bytes in RAM before registration.
The CPU row exporter, file-backed, shared, tensor and mixed placements
request rows. Switching incompatible layouts rebuilds the same path.
Only the private complete-RAM path requests the final up and column-major
down bytes and marks them as transformed before attach. EXL3 retains its
own existing image format.

A legacy, damaged or mismatched mapping triggers regeneration from the
verified model. A single temporary holds the newly packed rows. Each
completed layer replaces its own temporary range with the final layout.
After the worker join, sync and rename publish the data followed by its
inode-bound receipt. An interruption between renames yields a cache miss.
Open readers retain their own descriptor across concurrent replacements.
A same-size mutation after opening a column hit is detected by hashing
the landed experts. Repair uses the model tensors and republishes from
verified RAM before readiness. Use a private cache directory as for other
engine receipts. A writer controlling both the data and its trust records
can forge a new receipt.

On Linux the engine resolves ancestor symlinks and parent references,
then pins the configured cache directory and checks its identity. A symlink
at the cache leaf or in place of a data file is refused. The engine checks
that directory, the new file and its receipt again before retiring older
files. A reader of a replaced inode can finish with its verified bytes
and leaves cleanup to the current generation. A previous layer receipt must identify this
model, layer and inode. An orphan layer needs matching verified bytes.
The sweep accepts only private, single-link regular files with the exact
engine names for this model, including the inactive drafter. It skips
source aliases, active writers and unrecognized names. Cleanup can retry
on a verified hit after interruption. Arbitrary CPU exports have no
permission to sweep their parent directory.

For RTX comparisons keep the same model, placement, request and service
options on both revisions. Record the one-time upgrade separately. With
persistent images in place, run cold and warm starts for every raw and v2
case. Measure from launch to the first successful health response and from
the first identical streaming request to its first token. Also record
launch-to-first-token and the stage intervals above.
