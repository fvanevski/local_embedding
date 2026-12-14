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
- `RERANKER_REQUEST_TIMEOUT_SECONDS` bounds the caller's execution wait after
  admission (separate from the queue acquisition budget). A running native
  ONNX call cannot be killed by cancelling its Python await. On timeout or
  handler cancellation its admission slot stays occupied until that call
  finishes, and remaining batches are skipped.
- `RERANKER_BATCH_DOCUMENTS` bounds sequential native batches for both backends.
  Scores are collected before global ranking and top_n selection.
- `RERANKER_MAX_DOCUMENTS` (default 512) rejects larger nonempty inference
  requests with HTTP 413 before admission; it is not a transport body-size cap.
- `RERANKER_ONNX_CPU_MEM_ARENA` defaults to true (the prior ORT policy).
  Set false only after comparing memory retention and latency on the pinned model.
  Batch size and token length bound work per native call, not a hard byte budget.

`GET /health` reports backend status and current admission counters. Keep the
proxy timeout below its caller's timeout so failures propagate at one layer.

Run focused tests with:

```sh
HOST=127.0.0.1 uv run --locked --with pytest pytest -q test_local_embedding.py
```

Host qualification: see `docs/reranker-resource-qualification.md`.
