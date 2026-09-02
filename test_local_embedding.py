import asyncio
import json

import httpx
import pytest
from fastapi import HTTPException

import local_embedding as service


def test_production_topology_is_tei_plus_cpu_onnx():
    assert service.EMBEDDING_MODEL_ID == "Qwen/Qwen3-Embedding-0.6B"
    assert service.EMBEDDING_MODEL_NAME == "embed"
    assert service.EMBEDDING_EXPECTED_DIMENSIONS == 1024
    assert service.LLAMA_SERVER_BASE_URL == "http://127.0.0.1:8005"
    assert service.LLAMA_SERVER_EMBEDDINGS_PATH == "/v1/embeddings"
    assert service.LLAMA_SERVER_MODEL_NAME == "embed"
    assert service.RERANKER_BACKEND == "onnx"
    assert service.RERANKER_ONNX_PROVIDER == "CPUExecutionProvider"
    assert service.RERANKER_ONNX_MODEL_FILE == "onnx/model_quantized.onnx"
    assert service.RERANKER_PROXY_MAX_CONCURRENCY == 1


def test_admission_rejects_excess_waiters():
    asyncio.run(_test_admission_rejects_excess_waiters())


async def _test_admission_rejects_excess_waiters():
    admission = service.RerankerAdmission(1, 0, 0.1)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def holder():
        async with admission.slot():
            entered.set()
            await release.wait()

    task = asyncio.create_task(holder())
    await entered.wait()
    with pytest.raises(HTTPException) as exc_info:
        async with admission.slot():
            pass
    assert exc_info.value.status_code == 429
    assert admission.snapshot()["rejected"] == 1
    release.set()
    await task


def test_admission_waits_for_capacity_within_budget():
    asyncio.run(_test_admission_waits_for_capacity_within_budget())


async def _test_admission_waits_for_capacity_within_budget():
    admission = service.RerankerAdmission(1, 2, 1.0)
    entered = asyncio.Event()
    release = asyncio.Event()
    waiter_entered = asyncio.Event()

    async def holder():
        async with admission.slot():
            entered.set()
            await release.wait()

    async def waiter():
        async with admission.slot():
            waiter_entered.set()

    holder_task = asyncio.create_task(holder())
    await entered.wait()
    waiter_task = asyncio.create_task(waiter())
    await asyncio.sleep(0.05)
    assert admission.snapshot()["waiting"] == 1
    release.set()
    await holder_task
    await waiter_task
    assert waiter_entered.is_set()
    assert admission.snapshot()["timed_out"] == 0


def test_llama_rerank_batches_and_reindexes(monkeypatch):
    asyncio.run(_test_llama_rerank_batches_and_reindexes(monkeypatch))


async def _test_llama_rerank_batches_and_reindexes(monkeypatch):
    requests = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": index, "relevance_score": float(index)}
                    for index, _ in enumerate(body["documents"])
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    old_client = getattr(service.app.state, "http", None)
    service.app.state.http = client
    monkeypatch.setattr(service, "RERANKER_BACKEND", "llama-server")
    monkeypatch.setattr(service, "RERANKER_BATCH_DOCUMENTS", 2)
    monkeypatch.setattr(service, "RERANKER_REQUEST_TIMEOUT_SECONDS", 5.0)
    monkeypatch.setattr(service, "reranker_admission", service.RerankerAdmission(1, 2, 1.0))

    try:
        response = await service._run_rerank(
            service.CohereRerankRequest(
                query="query", documents=["a", "b", "c", "d", "e"], top_n=5
            )
        )
        payload = json.loads(response.body)
    finally:
        await client.aclose()
        if old_client is not None:
            service.app.state.http = old_client

    assert [len(item["documents"]) for item in requests] == [2, 2, 1]
    assert sorted(item["index"] for item in payload["results"]) == [0, 1, 2, 3, 4]


def test_nonloopback_requires_auth():
    assert service._is_loopback_host("127.0.0.1")
    assert service._is_loopback_host("::1")
    assert not service._is_loopback_host("0.0.0.0")
