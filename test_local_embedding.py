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


# Test the actual production batch loop with a small deterministic native-call
# stand-in, then exercise the async request lifecycle independently.
def _fake_engine(monkeypatch, compute):
    engine = service.OnnxRerankerEngine("test", "test", "test")
    engine.loaded = True
    monkeypatch.setattr(engine, "compute", compute)
    monkeypatch.setattr(service.app.state, "reranker", engine, raising=False)
    monkeypatch.setattr(service, "RERANKER_ENABLED", True)
    monkeypatch.setattr(service, "RERANKER_BACKEND", "onnx")
    monkeypatch.setattr(service, "RERANKER_BATCH_DOCUMENTS", 2)
    monkeypatch.setattr(service, "RERANKER_MAX_DOCUMENTS", 512)
    monkeypatch.setattr(service, "reranker_admission", service.RerankerAdmission(1, 0, 0.1))
    return engine


def _request(docs, top_n=None):
    return service.CohereRerankRequest(query="query", documents=docs, top_n=top_n)


def test_onnx_batches_global_ranking_and_ties(monkeypatch):
    calls = []

    def compute(query, documents):
        calls.append(list(documents))
        return [float(d) / 10 for d in documents]

    _fake_engine(monkeypatch, compute)
    response = asyncio.run(service._run_rerank(_request(["1", "9", "5", "9", "0"], 3)))
    assert calls == [["1", "9"], ["5", "9"], ["0"]]
    assert json.loads(response.body)["results"] == [
        {"index": 1, "relevance_score": 0.9},
        {"index": 3, "relevance_score": 0.9},
        {"index": 2, "relevance_score": 0.5},
    ]


def test_onnx_rejects_oversize_without_execution(monkeypatch):
    _fake_engine(monkeypatch, lambda *args: pytest.fail("unexpected native call"))
    monkeypatch.setattr(service, "RERANKER_MAX_DOCUMENTS", 2)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(service._run_rerank(_request(["a", "b", "c"])))
    assert exc.value.status_code == 413
    assert "at most 2 documents" in exc.value.detail
    assert service.reranker_admission.active == 0


@pytest.mark.parametrize("values", [[0.5], [0.5, float("nan")]])
def test_onnx_invalid_batch_scores_fail_closed(monkeypatch, values):
    _fake_engine(monkeypatch, lambda *args: values)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(service._run_rerank(_request(["a", "b"])))
    assert exc.value.status_code == 500


@pytest.mark.parametrize("caller_exit", ["timeout", "cancel"])
def test_native_capacity_survives_caller_exit(monkeypatch, caller_exit):
    import threading

    async def scenario():
        entered = threading.Event()
        release = threading.Event()
        calls = []

        def compute(query, documents):
            calls.append(list(documents))
            entered.set()
            assert release.wait(5), "test did not release native work"
            return [0.5] * len(documents)

        _fake_engine(monkeypatch, compute)
        monkeypatch.setattr(service, "RERANKER_REQUEST_TIMEOUT_SECONDS", 0.2)
        first = asyncio.create_task(service._run_rerank(_request(["a", "b", "c"])))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            if caller_exit == "timeout":
                with pytest.raises(HTTPException) as exc:
                    await first
                assert exc.value.status_code == 504
            else:
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
            assert service.reranker_admission.active == 1
            with pytest.raises(HTTPException) as exc:
                await service._run_rerank(_request(["d"]))
            assert exc.value.status_code == 429
            assert calls == [["a", "b"]]
        finally:
            release.set()
            await asyncio.gather(first, return_exceptions=True)
            await asyncio.gather(*tuple(service._onnx_jobs), return_exceptions=True)
        assert service.reranker_admission.active == 0
        assert calls == [["a", "b"]]  # no further batch after timeout/cancel
        response = await service._run_rerank(_request(["d"]))
        assert json.loads(response.body)["results"] == [{"index": 0, "relevance_score": 0.5}]

    asyncio.run(scenario())


def test_queued_cancellation_does_not_submit_native_work(monkeypatch):
    import threading

    async def scenario():
        entered = threading.Event()
        release = threading.Event()
        calls = []

        def compute(query, documents):
            calls.append(list(documents))
            entered.set()
            assert release.wait(5)
            return [0.5] * len(documents)

        _fake_engine(monkeypatch, compute)
        monkeypatch.setattr(service, "reranker_admission", service.RerankerAdmission(1, 1, 2))
        monkeypatch.setattr(service, "RERANKER_REQUEST_TIMEOUT_SECONDS", 10)
        first = asyncio.create_task(service._run_rerank(_request(["first"])))
        queued = None
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            queued = asyncio.create_task(service._run_rerank(_request(["queued"])))
            async with asyncio.timeout(2):
                while service.reranker_admission.waiting != 1:
                    await asyncio.sleep(0.001)
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
            async with asyncio.timeout(2):
                while service.reranker_admission.waiting:
                    await asyncio.sleep(0.001)
            assert service.reranker_admission.active == 1
        finally:
            release.set()
            if queued is not None:
                await asyncio.gather(queued, return_exceptions=True)
            await asyncio.gather(first, return_exceptions=True)
            await asyncio.gather(*tuple(service._onnx_jobs), return_exceptions=True)
        assert calls == [["first"]]
        assert service.reranker_admission.active == 0

    asyncio.run(scenario())


def test_admission_burst_and_queue_timeout():
    async def scenario():
        admission = service.RerankerAdmission(1, 1, 0.1)
        release = asyncio.Event()

        async def hold():
            async with admission.slot():
                await release.wait()

        first = asyncio.create_task(hold())
        try:
            async with asyncio.timeout(2):
                while admission.active != 1:
                    await asyncio.sleep(0.001)
            waiter = asyncio.create_task(hold())
            async with asyncio.timeout(2):
                while admission.waiting != 1:
                    await asyncio.sleep(0.001)
            with pytest.raises(HTTPException) as exc:
                async with admission.slot():
                    pytest.fail("unexpected admission")
            assert exc.value.status_code == 429
            with pytest.raises(HTTPException) as exc:
                await waiter
            assert exc.value.status_code == 429
            assert admission.waiting == 0
            assert admission.timed_out == 1
        finally:
            release.set()
            await first
        assert admission.active == 0
    asyncio.run(scenario())
