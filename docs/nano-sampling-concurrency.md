# Nano official sampling and HTTP concurrency

Placeholder for product gaps on `378fc254537b009f7f9b7bd211decef8a0959dc2`. Live serve already uses `--max-context 262144 --vision --spec 2`. Two HTTP product gaps remain.

## Sampling

`text/server.py` rejects any temperature other than 0 with `Phase 4 replay uses temperature 0`. Official NemoChonk Nano sampling is temperature 1.0, top_p 1.0, min_p 0.005. OMP and gateway requests with those values return HTTP 400.

Cloud will accept official sampling: temperature, top_p, and min_p. HTTP serve will stop rejecting temperature != 0.

## Concurrency

HTTP serve has one Slot and no concurrent flag, so 6 concurrent requests are unavailable.

Cloud will add HTTP serve 6 concurrent slots.

## Keep

Keep 256k context (`--max-context 262144`), vision, and Nano MTP `--spec 2`. Kestrel does not adaptively obtain the context window; serve uses `--max-context`. Recording that live 262144 setting is optional unless the implementation naturally records it.

## Pipeline

This PR is opened first so cloud can write the product fix. Mac does not edit product or kernel code. CPU tests are required after the product change. GPU verification is later on RTX5000 after Bugbot is clean. This placeholder does not change product behavior.
