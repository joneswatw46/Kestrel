# Nano official sampling and HTTP concurrency

HTTP serve accepts client sampling and can run more than one request at a time. Live serve keeps `--max-context 262144 --vision --spec 2`. Nano MTP `--spec 2` does not need DFlash or `--assistant`.

## Sampling

OpenAI Chat Completions clients may send sampling fields. Client values override server defaults. Omitted fields use the official NemoChonk Nano recommended defaults:

- temperature 1.0
- top_p 1.0
- min_p 0.005

Temperature 0 remains valid when the client sends it and stays greedy. Serve no longer rejects temperature other than 0. Invalid client values fail closed with HTTP 400.

The serve path also accepts `top_k` and `seed` when the client sends them, and forwards `temperature`, `top_p`, `min_p`, `top_k`, and `seed` on the engine `GEN` / `BGEN` line.

## Concurrency

`--slots N` sets HTTP serve concurrency. The default stays 1 so single-slot behavior remains available. `--slots 6` runs 6 concurrent requests. The launcher forwards `--slots`. ProcessEngine starts the official engine with `--max-running N` when N is greater than 1.

## Keep

Keep 256k context (`--max-context 262144`), vision, and Nano MTP `--spec 2`. Kestrel does not adaptively obtain the context window; serve uses explicit `--max-context`.

## Pipeline

CPU tests cover client override, omitted-field defaults, temperature 0, invalid sampling, and `--slots 6`. GPU verification stays on RTX5000 after Bugbot is clean. Cloud does not claim C1–C4 or V1 complete.
