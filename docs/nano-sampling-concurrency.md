# Nano official sampling and HTTP concurrency

HTTP serve accepts client sampling and can run more than one request at a time. Live serve keeps `--max-context 262144 --vision --spec 2`. Nano MTP `--spec 2` does not need DFlash or `--assistant`.

## Sampling

OpenAI Chat Completions clients may send sampling fields. Client values override server defaults. Nano omitted fields use the official NemoChonk Nano recommended defaults:

- temperature 1.0
- top_p 1.0
- min_p 0.005

Muse omitted fields keep the previous greedy default, temperature 0. A Muse request that sends sampling uses those client values. Muse does not inherit Nano `top_p` or `min_p` unless the client sends them.

Temperature 0 remains valid when the client sends it and stays greedy. Serve no longer rejects temperature other than 0. Invalid client values fail closed with HTTP 400.

The serve path also accepts `top_k` and `seed` when the client sends them, and forwards `temperature`, `top_p`, `min_p`, `top_k`, and `seed` on the engine `GEN` / `BGEN` line.

## Concurrency

`--slots N` sets HTTP serve concurrency. The default stays 1 so single-slot behavior remains available. `--slots 6` runs 6 concurrent requests. The launcher forwards `--slots`. ProcessEngine starts the official engine with `--max-running N` when N is greater than 1. If the engine grants fewer `batch_slots` on its `INFO` line, serve uses that granted count and does not send `BGEN` to a slot the engine did not create. `/v1/cancel` stops one in-flight request. Concurrent vision encodes keep separate embedding files until each request finishes.

## Keep

Keep 256k context (`--max-context 262144`), vision, and Nano MTP `--spec 2`. Kestrel does not adaptively obtain the context window; serve uses explicit `--max-context`.

## Pipeline

CPU tests cover client override, omitted-field defaults, temperature 0, invalid sampling, `--slots 6`, Muse greedy omitted sampling, concurrent vision embeddings, engine restart, encode and slot errors, per-request cancel, granted `batch_slots`, admission that does not hold its lock across token yields, deferred admission close that BSTOPs only the admitted slot, cancel that does not stop a reused slot, admission cancel that BSTOPs a continued slot, and admission ERR that ends without DONE or BADM so a later slot can still admit. GPU verification stays on RTX5000 after Bugbot is clean. Cloud does not claim C1–C4 or V1 complete.
