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
| `file_reads` | Startup read round through worker stream synchronization. The mode is `direct`, `buffered` or `mixed` based on actual fallback bytes. |
| `dense_read`, `expert_ram_read`, `expert_vram_read` | Wall intervals from first worker task to last placement or copy enqueue for each destination. Mirrored reads count in both expert intervals. |
| `parallel_read` | Wall interval from the first split host read to the last half landing. Included in `file_reads`, even when a direct read falls back to buffered I/O. |
| `w_down_permute`, `vram_seed` | Preparing sparse MXFP4 down projections and seeding expert slots from RAM |

Only stages that run produce events. For example, Muse has no expert tier. Device reads can overlap RAM reads and seeding from RAM is separate from reading experts straight to a device. No additional synchronization is required for timing.

### Layer pipeline

On Linux the native loader can place a complete private RAM layer and seed
VRAM copies while other workers read subsequent layers. Registration and
seeding still require every piece of the layer. Seeding is serialized in
layer order on the tier's copy stream and includes synchronization. Bounded
registration, shared mappings and mixed RAM/device homes retain their existing
barriers. Muse has no experts. EXL3 can seed complete layers without a down
transform.

| Stage | Interval |
| --- | --- |
| `w_down_cache` | Selecting the read source for a layer. `reuse` is provisional until verification. |
| `w_down_verify` | Checking the SHA-256 of each landed expert before registration. `build` indicates a mismatch. |
| `w_down_repair` | Rereading an entire failed layer from the canonical engine image. |
| `w_down_permute` | CPU conversion on a miss (`build`) or a `reuse` marker without conversion. |
| `w_down_write` | Hashing and atomically publishing a newly prepared layer and its receipt. `failed` keeps the computed RAM copy. |
| `vram_seed` | One per pipelined layer, otherwise the original whole-tier interval. |

Use the union of repeated intervals for wall time. Intersect those intervals
with `expert_ram_read` to see work done during the read sweep. The last
layer's tail is visible past the end of that sweep. `file_reads` includes
the worker join and nested completion work. All work finishes before READY.

The derived cache sits beside the native engine expert image. Each layer
keeps both the up plane and the column-major down plane together so cache hits
can issue the same aligned reads as misses. This costs one additional expert
image plus a receipt per layer (32 bytes per expert plus metadata). The receipt
binds the verified model identity, packing rules, layout version, geometry,
layer, source and derived file identities to the ordered digests. As with
other engine receipts, use a private, trusted cache directory. These checks
do not authenticate a malicious replacement of both data and trust records
by someone controlling the engine account. A temporary file or an image
without a matching receipt is never a hit.

For RTX comparisons keep the same model, placement, request and service
options on both revisions. Record the one-time upgrade separately. With
persistent images in place, run cold and warm starts for every raw and v2
case. Measure from launch to the first successful health response and from
the first identical streaming request to its first token. Also record
launch-to-first-token and the stage intervals above.
