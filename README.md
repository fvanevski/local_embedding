# local_embedding

OpenAI-compatible loopback proxy for local embeddings and reranking plus an
optional remote generation backend.

The production service binds to `127.0.0.1:8004`. An unauthenticated
non-loopback bind is rejected at startup; set `LOCAL_PROXY_API_KEY` only when a
non-loopback deployment is intentionally required.

Reranking uses a pinned quantized Jina ONNX model with
`CPUExecutionProvider`. Bounded admission limits work before it reaches the
in-process runtime:

- `RERANKER_PROXY_MAX_CONCURRENCY` limits active public rerank requests.
- `RERANKER_PROXY_MAX_WAITERS` bounds callers waiting for a slot.
- `RERANKER_PROXY_ACQUIRE_TIMEOUT_SECONDS` returns `429` instead of waiting
  indefinitely.
- `RERANKER_REQUEST_TIMEOUT_SECONDS` is the total request deadline.
- `RERANKER_BATCH_DOCUMENTS` bounds sequential batches when the optional
  llama.cpp fallback backend is selected.

`GET /health` reports backend status and current admission counters. Keep the
proxy timeout below its caller's timeout so failures propagate at one layer.

Run focused tests with:

```sh
HOST=127.0.0.1 uv run --locked --with pytest pytest -q test_local_embedding.py
```
