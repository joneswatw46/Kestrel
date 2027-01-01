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
