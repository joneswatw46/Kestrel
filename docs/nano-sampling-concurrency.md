# Nano official sampling and HTTP concurrency

HTTP serve accepts client sampling and can run more than one request at a time. Live serve keeps `--max-context 262144 --vision --spec 2`. Nano MTP `--spec 2` does not need DFlash or `--assistant`.

## Sampling

OpenAI Chat Completions clients may send sampling fields. Client values override server defaults. At startup the HTTP server loads the active model's default sampling and uses those values for omitted request fields.

Nano official recommended defaults, used when `generation_config.json` is absent:

- temperature 1.0
- top_p 1.0
- min_p 0.005

Muse (Meta Muse Glimmer 1.5) official recommended defaults, used when `generation_config.json` is absent:

- temperature 1.0
- top_p 0.95
- top_k 64

When `model_dir/generation_config.json` is present and valid JSON, serve extracts supported sampling fields (`temperature`, `top_p`, `min_p`, `top_k`, `seed`) and overlays them on the family defaults. Unrelated Hugging Face fields such as `bos_token_id`, `eos_token_id`, `pad_token_id`, and `transformers_version` are ignored. Explicit `do_sample: false` loads greedy `temperature` 0. Invalid extracted sampling values fail closed at startup.

A Muse request that sends sampling uses those client values. Muse does not inherit Nano `min_p` unless the client or `generation_config.json` sends it.

Temperature 0 remains valid when the client sends it and stays greedy. Serve no longer rejects temperature other than 0. Invalid client values fail closed with HTTP 400.

The serve path also accepts `top_k` and `seed` when the client sends them, and forwards `temperature`, `top_p`, `min_p`, `top_k`, and `seed` on the engine `GEN` / `BGEN` line. The startup banner and `/health` / `/v1/health` report the resolved sampling defaults.

## Concurrency

`--slots N` sets HTTP serve concurrency. The default stays 1 so single-slot behavior remains available. `--slots 6` runs 6 concurrent requests. The launcher forwards `--slots`. ProcessEngine starts the official engine with `--max-running N` when N is greater than 1. If the engine grants fewer `batch_slots` on its `INFO` line, serve uses that granted count and does not send `BGEN` to a slot the engine did not create. `/v1/cancel` stops one in-flight request. Concurrent vision encodes keep separate embedding files until each request finishes.

## Keep

Keep 256k context (`--max-context 262144`), vision, and Nano MTP `--spec 2`. Kestrel does not adaptively obtain the context window; serve uses explicit `--max-context`.

## Pipeline

CPU tests cover client override, omitted-field defaults, temperature 0, invalid sampling, `--slots 6`, Muse official omitted sampling, `generation_config.json` startup defaults, concurrent vision embeddings, engine restart, encode and slot errors, per-request cancel, granted `batch_slots`, admission that does not hold its lock across token yields, deferred admission close that BSTOPs only the admitted slot, cancel that does not stop a reused slot, admission cancel that BSTOPs a continued slot, and admission ERR that ends without DONE or BADM so a later slot can still admit. GPU verification stays on RTX5000 after Bugbot is clean. Cloud does not claim C1–C4 or V1 complete.
