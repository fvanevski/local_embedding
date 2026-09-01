#!/usr/bin/env python3
"""OpenAI-compatible embedding/rerank server and chat-model proxy.

Architecture
------------
- ``/v1/embeddings`` proxies to a CUDA-enabled ``llama-server`` listening on
  ``127.0.0.1:8005`` and serving Qwen3-Embedding-0.6B Q8_0.
- ``/v1/rerank`` and ``/v2/rerank`` use an in-process ONNX reranker with a configurable
  CPU or CUDA execution provider.
- ``/v1/chat/completions``, ``/v1/completions``, and ``/v1/responses`` proxy to
  the configured remote/OpenAI-compatible generation server.
- This FastAPI service listens on port 8004 by default.

Required packages
-----------------
    pip install fastapi uvicorn httpx python-dotenv numpy onnxruntime-gpu tokenizers

The embedding model is not loaded by Python. It must already be served by a separate
llama-server process:

- Embedding: http://127.0.0.1:8005

Important environment variables
-------------------------------
    HOST=0.0.0.0
    PORT=8004

    EMBEDDING_MODEL_ID=mradermacher/Qwen3-Embedding-0.6B-GGUF
    EMBEDDING_MODEL_NAME=embed
    EMBEDDING_EXPECTED_DIMENSIONS=1024
    EMBEDDING_PREFIX=
    EMBEDDING_RENORMALIZE_TRUNCATED=true

    LLAMA_SERVER_BASE_URL=http://127.0.0.1:8005
    LLAMA_SERVER_EMBEDDINGS_PATH=/v1/embeddings
    LLAMA_SERVER_HEALTH_PATH=/health
    LLAMA_SERVER_MODEL_NAME=embed
    LLAMA_SERVER_API_KEY=
    LLAMA_SERVER_TIMEOUT_SECONDS=120

    RERANKER_ENABLED=true
    RERANKER_MODEL_ID=mradermacher/Qwen3-Reranker-0.6B-GGUF
    RERANKER_MODEL_NAME=rerank
    RERANKER_SERVER_BASE_URL=http://127.0.0.1:8003
    RERANKER_SERVER_RERANK_PATH=/v1/rerank
    RERANKER_SERVER_HEALTH_PATH=/health
    RERANKER_SERVER_MODEL_NAME=rerank
    RERANKER_SERVER_API_KEY=
    RERANKER_SERVER_TIMEOUT_SECONDS=120
    RERANKER_PROXY_MAX_CONCURRENCY=1

    REMOTE_MODEL_BASE_URL=https://ai.garion.us/v1
    REMOTE_MODEL_API_KEY=dummy
    REMOTE_MODEL_NAME=chat
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, List, Literal, Optional, Union

import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

load_dotenv()

try:
    from logging.config import dictConfig
    from log_config import LOGGING_CONFIG

    dictConfig(LOGGING_CONFIG)
except Exception:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

logger = logging.getLogger("local_embedding_service")



# -----------------------------------------------------------------------------
# Configuration helpers
# -----------------------------------------------------------------------------


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _join_url(base: str, path: str) -> str:
    return f"{base.rstrip('/')}/{path.lstrip('/')}"


def _bearer_headers(api_key: str) -> dict[str, str]:
    if not api_key:
        return {}
    return {"Authorization": f"Bearer {api_key}"}


# Public embedding-model identity.
EMBEDDING_MODEL_ID = os.environ.get(
    "EMBEDDING_MODEL_ID", "mradermacher/Qwen3-Embedding-0.6B-GGUF"
)
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "embed")
EMBEDDING_EXPECTED_DIMENSIONS = int(
    os.environ.get("EMBEDDING_EXPECTED_DIMENSIONS", "1024")
)
EMBEDDING_PREFIX = os.environ.get("EMBEDDING_PREFIX", "")
EMBEDDING_MAX_CHARS = int(os.environ.get("EMBEDDING_MAX_CHARS", "4000"))
EMBEDDING_RENORMALIZE_TRUNCATED = _env_bool(
    "EMBEDDING_RENORMALIZE_TRUNCATED", True
)

# Native llama-server embedding backend.
LLAMA_SERVER_BASE_URL = os.environ.get(
    "LLAMA_SERVER_BASE_URL", "http://127.0.0.1:8005"
)
LLAMA_SERVER_EMBEDDINGS_PATH = os.environ.get(
    "LLAMA_SERVER_EMBEDDINGS_PATH", "/v1/embeddings"
)
LLAMA_SERVER_HEALTH_PATH = os.environ.get("LLAMA_SERVER_HEALTH_PATH", "/health")
LLAMA_SERVER_MODEL_NAME = os.environ.get("LLAMA_SERVER_MODEL_NAME", "embed")
LLAMA_SERVER_API_KEY = os.environ.get("LLAMA_SERVER_API_KEY", "")
LLAMA_SERVER_TIMEOUT_SECONDS = float(
    os.environ.get("LLAMA_SERVER_TIMEOUT_SECONDS", "120")
)
LLAMA_SERVER_HEALTH_TIMEOUT_SECONDS = float(
    os.environ.get("LLAMA_SERVER_HEALTH_TIMEOUT_SECONDS", "3")
)

# Native llama-server reranker backend / In-process ONNX CPU reranker.
# LOAD_RERANKER is retained as a backward-compatible alias for older service
# environment files; RERANKER_ENABLED takes precedence when set.
RERANKER_ENABLED = _env_bool(
    "RERANKER_ENABLED",
    _env_bool("LOAD_RERANKER", True),
)
RERANKER_BACKEND = os.environ.get("RERANKER_BACKEND", "onnx").lower()
RERANKER_ONNX_REPO_ID = os.environ.get(
    "RERANKER_ONNX_REPO_ID", "onnx-community/bge-reranker-v2-m3-ONNX"
)
RERANKER_ONNX_MODEL_FILE = os.environ.get(
    "RERANKER_ONNX_MODEL_FILE", "onnx/model_quantized.onnx"
)
RERANKER_ONNX_TOKENIZER_FILE = os.environ.get(
    "RERANKER_ONNX_TOKENIZER_FILE", "tokenizer.json"
)
RERANKER_ONNX_MAX_LENGTH = int(os.environ.get("RERANKER_ONNX_MAX_LENGTH", "8192"))

RERANKER_ONNX_PROVIDER = os.environ.get(
    "RERANKER_ONNX_PROVIDER",
    "CPUExecutionProvider",
)
RERANKER_ONNX_DEVICE_ID = int(
    os.environ.get("RERANKER_ONNX_DEVICE_ID", "0")
)

RERANKER_CPU_THREADS = int(os.environ.get("RERANKER_CPU_THREADS", "8"))

RERANKER_MODEL_ID = os.environ.get(
    "RERANKER_MODEL_ID", RERANKER_ONNX_REPO_ID if RERANKER_BACKEND == "onnx" else "magicunicorn/bge-reranker-base-Q4_K_M-GGUF"
)
RERANKER_MODEL_NAME = os.environ.get("RERANKER_MODEL_NAME", "rerank")
RERANKER_SERVER_BASE_URL = os.environ.get(
    "RERANKER_SERVER_BASE_URL", "http://127.0.0.1:8003"
)
RERANKER_SERVER_RERANK_PATH = os.environ.get(
    "RERANKER_SERVER_RERANK_PATH", "/v1/rerank"
)
RERANKER_SERVER_HEALTH_PATH = os.environ.get(
    "RERANKER_SERVER_HEALTH_PATH", "/health"
)
RERANKER_SERVER_MODEL_NAME = os.environ.get(
    "RERANKER_SERVER_MODEL_NAME", "rerank"
)
RERANKER_SERVER_API_KEY = os.environ.get("RERANKER_SERVER_API_KEY", "")
RERANKER_SERVER_TIMEOUT_SECONDS = float(
    os.environ.get("RERANKER_SERVER_TIMEOUT_SECONDS", "120")
)
RERANKER_SERVER_HEALTH_TIMEOUT_SECONDS = float(
    os.environ.get("RERANKER_SERVER_HEALTH_TIMEOUT_SECONDS", "3")
)
RERANKER_PROXY_MAX_CONCURRENCY = max(
    1,
    int(
        os.environ.get(
            "RERANKER_PROXY_MAX_CONCURRENCY",
            os.environ.get("RERANKER_MAX_CONCURRENCY", "4"),
        )
    ),
)
RERANKER_MAX_DOC_CHARS = int(os.environ.get("RERANKER_MAX_DOC_CHARS", "3000"))
RERANKER_MAX_QUERY_CHARS = int(os.environ.get("RERANKER_MAX_QUERY_CHARS", "800"))

# Generation-model proxy.
REMOTE_MODEL_BASE_URL = os.environ.get(
    "REMOTE_MODEL_BASE_URL", "https://ai.garion.us/v1"
)
REMOTE_MODEL_API_KEY = os.environ.get("REMOTE_MODEL_API_KEY", "dummy")
REMOTE_MODEL_NAME = os.environ.get("REMOTE_MODEL_NAME", "chat")
REMOTE_MODELS_TIMEOUT_SECONDS = float(
    os.environ.get("REMOTE_MODELS_TIMEOUT_SECONDS", "10")
)

HTTP_MAX_CONNECTIONS = max(8, int(os.environ.get("HTTP_MAX_CONNECTIONS", "100")))
HTTP_MAX_KEEPALIVE_CONNECTIONS = max(
    4, int(os.environ.get("HTTP_MAX_KEEPALIVE_CONNECTIONS", "20"))
)


# -----------------------------------------------------------------------------
# In-process ONNX Runtime CPU Reranker Engine
# -----------------------------------------------------------------------------


class OnnxRerankerEngine:
    """High-performance CPU reranker engine powered by ONNX Runtime."""

    def __init__(
        self,
        repo_id: str,
        model_file: str,
        tokenizer_file: str,
        max_length: int = 4096,
        threads: int = 8,
        provider: str = "CPUExecutionProvider",
        device_id: int = 0,
    ) -> None:
        self.repo_id = repo_id
        self.model_file = model_file
        self.tokenizer_file = tokenizer_file
        self.max_length = max_length
        self.threads = threads
        self.provider = provider
        self.device_id = device_id
        self.session = None
        self.tokenizer = None
        self.loaded = False

    def load(self) -> None:
        import os
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        available_providers = ort.get_available_providers()
        if self.provider not in available_providers:
            raise RuntimeError(f"Configured provider '{self.provider}' is not available. Available: {available_providers}")

        tok_path = hf_hub_download(repo_id=self.repo_id, filename=self.tokenizer_file)
        model_path = hf_hub_download(repo_id=self.repo_id, filename=self.model_file)

        tokenizer = Tokenizer.from_file(tok_path)
        tokenizer.enable_truncation(max_length=self.max_length)
        tokenizer.enable_padding(pad_to_multiple_of=8)

        sess_opts = ort.SessionOptions()
        
        if self.provider == "CPUExecutionProvider":
            os.environ["OMP_NUM_THREADS"] = str(self.threads)
            os.environ["MKL_NUM_THREADS"] = str(self.threads)
            sess_opts.intra_op_num_threads = self.threads
            sess_opts.inter_op_num_threads = 4
            sess_opts.execution_mode = ort.ExecutionMode.ORT_PARALLEL
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "1")
            providers = ["CPUExecutionProvider"]
        elif self.provider == "CUDAExecutionProvider":
            providers = [
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": self.device_id,
                    },
                )
            ]
        else:
            providers = [self.provider]

        session = ort.InferenceSession(
            model_path, sess_opts, providers=providers
        )
        
        active_providers = session.get_providers()
        if self.provider not in active_providers:
            raise RuntimeError(f"Requested provider '{self.provider}' is not in active providers: {active_providers}")

        self.tokenizer = tokenizer
        self.session = session
        self.loaded = True

        # Warmup execution
        self.compute("warmup query", ["warmup document"])
        logger.info(
            "In-process ONNX reranker engine loaded successfully from %s (model_file=%s, provider=%s, active_providers=%s, device_id=%d, max_length=%d, threads=%d)",
            self.repo_id,
            self.model_file,
            self.provider,
            active_providers,
            self.device_id,
            self.max_length,
            self.threads,
        )

    def compute(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        if not self.loaded or self.session is None or self.tokenizer is None:
            raise RuntimeError("ONNX reranker engine is not loaded")

        pairs = [(query, doc) for doc in documents]
        encoded = self.tokenizer.encode_batch(pairs)

        input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        
        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        
        expected_inputs = [i.name for i in self.session.get_inputs()]
        if "token_type_ids" in expected_inputs:
            inputs["token_type_ids"] = np.array([e.type_ids for e in encoded], dtype=np.int64)
            
        for i_name in expected_inputs:
            if i_name not in inputs:
                raise RuntimeError(f"Unsupported graph input required by ONNX model: {i_name}")

        outputs = self.session.run(
            None,
            inputs,
        )
        logits = outputs[0].squeeze(-1)
        if logits.ndim == 0:
            logits = np.array([float(logits)])

        # Sigmoid normalization into [0.0, 1.0]
        probs = 1.0 / (1.0 + np.exp(-logits))
        return probs.tolist()


# -----------------------------------------------------------------------------
# Runtime state and lifespan
# -----------------------------------------------------------------------------

reranker_semaphore = asyncio.Semaphore(RERANKER_PROXY_MAX_CONCURRENCY)


@asynccontextmanager
async def lifespan(app: FastAPI):
    limits = httpx.Limits(
        max_connections=HTTP_MAX_CONNECTIONS,
        max_keepalive_connections=HTTP_MAX_KEEPALIVE_CONNECTIONS,
    )
    app.state.http = httpx.AsyncClient(limits=limits, timeout=None)
    app.state.reranker = None

    try:
        embedding_health = await _get_embedding_health(app.state.http)
        if embedding_health["healthy"]:
            logger.info(
                "llama-server embedding backend ready at %s",
                LLAMA_SERVER_BASE_URL,
            )
        else:
            logger.warning(
                "llama-server embedding backend is not ready: %s",
                embedding_health.get("detail"),
            )

        if RERANKER_ENABLED:
            if RERANKER_BACKEND == "onnx":
                try:
                    engine = OnnxRerankerEngine(
                        repo_id=RERANKER_ONNX_REPO_ID,
                        model_file=RERANKER_ONNX_MODEL_FILE,
                        tokenizer_file=RERANKER_ONNX_TOKENIZER_FILE,
                        max_length=RERANKER_ONNX_MAX_LENGTH,
                        threads=RERANKER_CPU_THREADS,
                        provider=RERANKER_ONNX_PROVIDER,
                        device_id=RERANKER_ONNX_DEVICE_ID,
                    )
                    engine.load()
                    app.state.reranker = engine
                except Exception as exc:
                    logger.exception("Failed to load in-process ONNX reranker: %s", exc)
                    app.state.reranker = None
            else:
                reranker_health = await _get_reranker_health(app.state.http, app)
                if reranker_health["healthy"]:
                    logger.info(
                        "llama-server reranker backend ready at %s",
                        RERANKER_SERVER_BASE_URL,
                    )
                else:
                    logger.warning(
                        "llama-server reranker backend is not ready: %s",
                        reranker_health.get("detail"),
                    )
        else:
            logger.info("Reranker disabled by RERANKER_ENABLED=false")
    except Exception:
        logger.exception("Initial backend health checks failed")

    try:
        yield
    finally:
        await app.state.http.aclose()


app = FastAPI(
    title="Local CUDA Embedding + CUDA Rerank + Generation Proxy",
    version="3.0.0",
    lifespan=lifespan,
)


# -----------------------------------------------------------------------------
# API request/response models
# -----------------------------------------------------------------------------


class OpenAIEmbeddingRequest(BaseModel):
    input: Union[str, List[str]]
    model: Optional[str] = Field(default=None)
    encoding_format: Literal["float", "base64"] = "float"
    dimensions: Optional[int] = Field(default=None, gt=0)


class CohereRerankRequest(BaseModel):
    query: str
    documents: List[str]
    top_n: Optional[int] = Field(default=None, ge=0)
    model: Optional[str] = Field(default=RERANKER_MODEL_NAME)


class RerankResult(BaseModel):
    index: int
    relevance_score: float


class CohereRerankResponse(BaseModel):
    results: List[RerankResult]


# -----------------------------------------------------------------------------
# Shared proxy utilities
# -----------------------------------------------------------------------------

_HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


def _forward_request_headers(request: Request, api_key: str) -> dict[str, str]:
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in _HOP_BY_HOP_HEADERS
    }
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    else:
        headers.pop("authorization", None)
    return headers


def _forward_response_headers(response: httpx.Response) -> dict[str, str]:
    return {
        key: value
        for key, value in response.headers.items()
        if key.lower() not in _HOP_BY_HOP_HEADERS
    }


async def proxy_generation_request(request: Request, path: str) -> StreamingResponse:
    """Stream an OpenAI-compatible generation request to the configured backend."""
    client: httpx.AsyncClient = request.app.state.http
    target_url = _join_url(REMOTE_MODEL_BASE_URL, path)
    body = await request.body()

    upstream_request = client.build_request(
        method=request.method,
        url=target_url,
        params=request.query_params,
        headers=_forward_request_headers(request, REMOTE_MODEL_API_KEY),
        content=body,
    )

    try:
        upstream = await client.send(upstream_request, stream=True)
    except httpx.RequestError as exc:
        logger.error("Generation backend request failed: %s", exc)
        raise HTTPException(
            status_code=502,
            detail=f"Generation backend unavailable: {exc}",
        ) from exc

    async def body_iterator():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()

    return StreamingResponse(
        body_iterator(),
        status_code=upstream.status_code,
        headers=_forward_response_headers(upstream),
        media_type=upstream.headers.get("content-type"),
    )


# -----------------------------------------------------------------------------
# Embedding proxy and compatibility transforms
# -----------------------------------------------------------------------------


def _validate_embedding_model_name(model: Optional[str]) -> None:
    accepted = {
        "",
        EMBEDDING_MODEL_NAME,
        EMBEDDING_MODEL_ID,
        LLAMA_SERVER_MODEL_NAME,
    }
    if model is None or model in accepted:
        return
    raise HTTPException(
        status_code=404,
        detail=(
            f"Embedding model '{model}' not found. "
            f"Available model: '{EMBEDDING_MODEL_NAME}'."
        ),
    )


def _truncate_input_text(text: str) -> str:
    if EMBEDDING_MAX_CHARS > 0 and len(text) > EMBEDDING_MAX_CHARS:
        return text[:EMBEDDING_MAX_CHARS]
    return text


def _prepare_embedding_inputs(value: Union[str, List[str]]) -> Union[str, List[str]]:
    if isinstance(value, str):
        text = _truncate_input_text(value)
        return f"{EMBEDDING_PREFIX}{text}" if EMBEDDING_PREFIX else text

    if not value:
        raise HTTPException(status_code=400, detail="input must not be empty")
    if not all(isinstance(item, str) for item in value):
        raise HTTPException(
            status_code=400,
            detail="input must be a string or a list of strings",
        )
    truncated_items = [_truncate_input_text(item) for item in value]
    if not EMBEDDING_PREFIX:
        return truncated_items
    return [f"{EMBEDDING_PREFIX}{item}" for item in truncated_items]


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector, ord=2))
    if norm <= 1e-12:
        return vector
    return vector / norm


def _transform_embedding_response(
    upstream_payload: dict[str, Any],
    *,
    requested_model: str,
    encoding_format: str,
    dimensions: Optional[int],
) -> dict[str, Any]:
    raw_data = upstream_payload.get("data")
    if not isinstance(raw_data, list):
        raise RuntimeError("llama-server response has no valid 'data' list")

    transformed: list[dict[str, Any]] = []
    observed_dimensions: Optional[int] = None

    for position, item in enumerate(raw_data):
        if not isinstance(item, dict):
            raise RuntimeError(f"Invalid embedding item at position {position}")

        raw_vector = item.get("embedding")
        if not isinstance(raw_vector, list):
            raise RuntimeError(
                f"llama-server returned a non-float embedding at position {position}"
            )

        vector = np.asarray(raw_vector, dtype=np.float32)
        if vector.ndim != 1:
            raise RuntimeError(
                f"Expected a 1D pooled embedding, got shape={vector.shape}"
            )

        if observed_dimensions is None:
            observed_dimensions = int(vector.size)
        elif vector.size != observed_dimensions:
            raise RuntimeError("llama-server returned inconsistent embedding dimensions")

        if (
            EMBEDDING_EXPECTED_DIMENSIONS > 0
            and vector.size != EMBEDDING_EXPECTED_DIMENSIONS
        ):
            raise RuntimeError(
                "Unexpected embedding dimension from llama-server: "
                f"expected={EMBEDDING_EXPECTED_DIMENSIONS}, actual={vector.size}. "
                "Verify that Qwen3-Embedding-0.6B and --pooling last are active."
            )

        if dimensions is not None:
            if dimensions > vector.size:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Requested dimensions={dimensions}, but the model outputs "
                        f"only {vector.size} dimensions"
                    ),
                )
            if dimensions < vector.size:
                vector = vector[:dimensions]
                if EMBEDDING_RENORMALIZE_TRUNCATED:
                    vector = _l2_normalize(vector)

        if encoding_format == "base64":
            embedding: Union[str, list[float]] = base64.b64encode(
                vector.astype("<f4", copy=False).tobytes()
            ).decode("ascii")
        else:
            embedding = vector.astype(float).tolist()

        transformed.append(
            {
                "object": "embedding",
                "embedding": embedding,
                "index": int(item.get("index", position)),
            }
        )

    usage = upstream_payload.get("usage")
    if not isinstance(usage, dict):
        usage = {"prompt_tokens": 0, "total_tokens": 0}

    return {
        "object": "list",
        "data": transformed,
        "model": requested_model,
        "usage": usage,
    }


@app.post("/v1/embeddings")
async def create_embeddings(request: OpenAIEmbeddingRequest):
    _validate_embedding_model_name(request.model)
    prepared_input = _prepare_embedding_inputs(request.input)

    upstream_payload = {
        "model": LLAMA_SERVER_MODEL_NAME,
        "input": prepared_input,
        # llama-server returns float embeddings by default. We intentionally
        # omit optional client-only fields such as ``dimensions`` and
        # ``encoding_format`` and implement them in this compatibility layer.
    }

    client: httpx.AsyncClient = app.state.http
    target_url = _join_url(
        LLAMA_SERVER_BASE_URL,
        LLAMA_SERVER_EMBEDDINGS_PATH,
    )

    try:
        upstream = await client.post(
            target_url,
            json=upstream_payload,
            headers={
                "Content-Type": "application/json",
                **_bearer_headers(LLAMA_SERVER_API_KEY),
            },
            timeout=LLAMA_SERVER_TIMEOUT_SECONDS,
        )
    except httpx.RequestError as exc:
        logger.error("llama-server embedding request failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail=f"llama-server embedding backend unavailable: {exc}",
        ) from exc

    if upstream.status_code >= 400:
        logger.warning(
            "llama-server embedding request returned status=%d body=%s",
            upstream.status_code,
            upstream.text[:1000],
        )
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            headers=_forward_response_headers(upstream),
            media_type=upstream.headers.get("content-type", "application/json"),
        )

    try:
        payload = upstream.json()
        if not isinstance(payload, dict):
            raise RuntimeError("llama-server returned a non-object JSON response")
        transformed = _transform_embedding_response(
            payload,
            requested_model=request.model or EMBEDDING_MODEL_NAME,
            encoding_format=request.encoding_format,
            dimensions=request.dimensions,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Invalid response from llama-server embedding backend")
        raise HTTPException(
            status_code=502,
            detail=f"Invalid llama-server embedding response: {exc}",
        ) from exc

    return JSONResponse(content=transformed)


# -----------------------------------------------------------------------------
# Reranker proxy and compatibility transforms
# -----------------------------------------------------------------------------


def _validate_reranker_model_name(model: Optional[str]) -> None:
    accepted = {
        "",
        RERANKER_MODEL_NAME,
        RERANKER_MODEL_ID,
        RERANKER_ONNX_REPO_ID,
        RERANKER_SERVER_MODEL_NAME,
    }
    if model is None or model in accepted:
        return
    raise HTTPException(
        status_code=404,
        detail=(
            f"Reranker model '{model}' not found. "
            f"Available model: '{RERANKER_MODEL_NAME}'."
        ),
    )


def _normalize_reranker_response(
    upstream_payload: dict[str, Any],
    *,
    document_count: int,
    top_n: Optional[int],
) -> dict[str, Any]:
    """Normalize llama-server's Jina-style response to the existing public schema."""
    raw_results = upstream_payload.get("results")
    if not isinstance(raw_results, list):
        raise RuntimeError("llama-server reranker response has no valid 'results' list")

    normalized: list[dict[str, Union[int, float]]] = []
    seen_indexes: set[int] = set()

    for position, item in enumerate(raw_results):
        if not isinstance(item, dict):
            raise RuntimeError(f"Invalid reranker result at position {position}")

        try:
            index = int(item["index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Reranker result at position {position} has no valid index"
            ) from exc

        if not 0 <= index < document_count:
            raise RuntimeError(
                f"Reranker returned out-of-range document index={index}; "
                f"document_count={document_count}"
            )
        if index in seen_indexes:
            raise RuntimeError(f"Reranker returned duplicate document index={index}")
        seen_indexes.add(index)

        raw_score = item.get("relevance_score", item.get("score"))
        try:
            score = float(raw_score)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Reranker result at position {position} has no valid relevance score"
            ) from exc
        if not np.isfinite(score):
            raise RuntimeError(
                f"Reranker returned a non-finite score for document index={index}"
            )

        # llama.cpp BGE reranker returns unnormalized logits. Normalize to [0, 1] via sigmoid.
        normalized_score = float(1.0 / (1.0 + np.exp(-score)))

        normalized.append(
            {
                "index": index,
                "relevance_score": normalized_score,
            }
        )

    # Preserve explicit descending-score ordering
    normalized.sort(key=lambda item: float(item["relevance_score"]), reverse=True)

    limit = len(normalized) if top_n is None else min(top_n, len(normalized))
    return {"results": normalized[:limit]}


async def _run_rerank(request: CohereRerankRequest) -> Response:
    _validate_reranker_model_name(request.model)

    if not RERANKER_ENABLED:
        raise HTTPException(status_code=503, detail="Reranker proxy is disabled")
    if not request.documents or request.top_n == 0:
        return JSONResponse(content={"results": []})

    query = (
        request.query[:RERANKER_MAX_QUERY_CHARS]
        if RERANKER_MAX_QUERY_CHARS > 0 and len(request.query) > RERANKER_MAX_QUERY_CHARS
        else request.query
    )
    documents = [
        (doc[:RERANKER_MAX_DOC_CHARS] if RERANKER_MAX_DOC_CHARS > 0 and len(doc) > RERANKER_MAX_DOC_CHARS else doc)
        for doc in request.documents
    ]

    # In-process ONNX Runtime CPU execution
    if RERANKER_BACKEND == "onnx":
        engine = getattr(app.state, "reranker", None)
        if engine is None or not getattr(engine, "loaded", False):
            raise HTTPException(
                status_code=503,
                detail="In-process ONNX reranker engine is not ready",
            )
        try:
            async with reranker_semaphore:
                probs = await asyncio.to_thread(engine.compute, query, documents)
            results = [
                {"index": idx, "relevance_score": float(prob)}
                for idx, prob in enumerate(probs)
            ]
            results.sort(key=lambda item: item["relevance_score"], reverse=True)
            limit = len(results) if request.top_n is None else min(request.top_n, len(results))
            return JSONResponse(content={"results": results[:limit]})
        except Exception as exc:
            logger.exception("In-process ONNX reranker computation failed")
            raise HTTPException(
                status_code=500,
                detail=f"ONNX reranker error: {exc}",
            ) from exc

    # Native llama-server fallback
    upstream_payload: dict[str, Any] = {
        "model": RERANKER_SERVER_MODEL_NAME,
        "query": query,
        "documents": documents,
    }
    if request.top_n is not None:
        upstream_payload["top_n"] = request.top_n

    client: httpx.AsyncClient = app.state.http
    target_url = _join_url(
        RERANKER_SERVER_BASE_URL,
        RERANKER_SERVER_RERANK_PATH,
    )

    async with reranker_semaphore:
        try:
            upstream = await client.post(
                target_url,
                json=upstream_payload,
                headers={
                    "Content-Type": "application/json",
                    **_bearer_headers(RERANKER_SERVER_API_KEY),
                },
                timeout=RERANKER_SERVER_TIMEOUT_SECONDS,
            )
        except httpx.RequestError as exc:
            logger.error("llama-server reranker request failed: %s", exc)
            raise HTTPException(
                status_code=503,
                detail=f"llama-server reranker backend unavailable: {exc}",
            ) from exc

    if upstream.status_code >= 400:
        logger.warning(
            "llama-server reranker request returned status=%d body=%s",
            upstream.status_code,
            upstream.text[:1000],
        )
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            headers=_forward_response_headers(upstream),
            media_type=upstream.headers.get("content-type", "application/json"),
        )

    try:
        payload = upstream.json()
        if not isinstance(payload, dict):
            raise RuntimeError("llama-server returned a non-object JSON response")
        normalized = _normalize_reranker_response(
            payload,
            document_count=len(request.documents),
            top_n=request.top_n,
        )
    except Exception as exc:
        logger.exception("Invalid response from llama-server reranker backend")
        raise HTTPException(
            status_code=502,
            detail=f"Invalid llama-server reranker response: {exc}",
        ) from exc

    return JSONResponse(content=normalized)


@app.post("/v1/rerank", response_model=CohereRerankResponse)
@app.post("/v1/reranking", response_model=CohereRerankResponse)
@app.post("/v2/rerank", response_model=CohereRerankResponse)
@app.post("/rerank", response_model=CohereRerankResponse)
@app.post("/reranking", response_model=CohereRerankResponse)
async def rerank(request: CohereRerankRequest):
    return await _run_rerank(request)


# -----------------------------------------------------------------------------
# Generation proxy endpoints
# -----------------------------------------------------------------------------


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    return await proxy_generation_request(request, "chat/completions")


@app.post("/v1/completions")
async def completions(request: Request):
    return await proxy_generation_request(request, "completions")


@app.post("/v1/responses")
async def responses(request: Request):
    return await proxy_generation_request(request, "responses")


# -----------------------------------------------------------------------------
# Discovery and health
# -----------------------------------------------------------------------------


async def _get_backend_health(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    health_path: str,
    api_key: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    url = _join_url(base_url, health_path)
    try:
        response = await client.get(
            url,
            headers=_bearer_headers(api_key),
            timeout=timeout_seconds,
        )
        try:
            body: Any = response.json()
        except Exception:
            body = response.text[:1000]
        return {
            "healthy": response.status_code == 200,
            "status_code": response.status_code,
            "url": url,
            "body": body,
            "detail": None if response.status_code == 200 else body,
        }
    except httpx.RequestError as exc:
        return {
            "healthy": False,
            "status_code": None,
            "url": url,
            "body": None,
            "detail": str(exc),
        }


async def _get_embedding_health(client: httpx.AsyncClient) -> dict[str, Any]:
    return await _get_backend_health(
        client,
        base_url=LLAMA_SERVER_BASE_URL,
        health_path=LLAMA_SERVER_HEALTH_PATH,
        api_key=LLAMA_SERVER_API_KEY,
        timeout_seconds=LLAMA_SERVER_HEALTH_TIMEOUT_SECONDS,
    )


async def _get_reranker_health(
    client: httpx.AsyncClient,
    app_instance: Optional[FastAPI] = None,
) -> dict[str, Any]:
    if not RERANKER_ENABLED:
        return {
            "healthy": False,
            "status_code": None,
            "url": None,
            "body": None,
            "detail": "disabled",
        }
    if RERANKER_BACKEND == "onnx":
        target_app = app_instance or app
        engine = getattr(target_app.state if target_app else None, "reranker", None)
        is_ready = engine is not None and getattr(engine, "loaded", False)
        
        provider = engine.provider if engine else "CPUExecutionProvider"
        active_providers = engine.session.get_providers() if engine and getattr(engine, "session", None) else []
        backend_str = "onnxruntime-cuda" if provider == "CUDAExecutionProvider" else "onnxruntime-cpu"

        return {
            "healthy": is_ready,
            "status_code": 200 if is_ready else 503,
            "url": f"in-process://{backend_str}",
            "body": {"status": "ok" if is_ready else "not_loaded"},
            "detail": None if is_ready else "ONNX reranker engine is not loaded",
            "reranker_backend": backend_str,
            "reranker_provider": provider,
            "reranker_active_providers": active_providers,
        }
    return await _get_backend_health(
        client,
        base_url=RERANKER_SERVER_BASE_URL,
        health_path=RERANKER_SERVER_HEALTH_PATH,
        api_key=RERANKER_SERVER_API_KEY,
        timeout_seconds=RERANKER_SERVER_HEALTH_TIMEOUT_SECONDS,
    )


@app.get("/v1/models")
async def list_models(request: Request):
    local_models: list[dict[str, Any]] = [
        {
            "id": EMBEDDING_MODEL_NAME,
            "object": "model",
            "created": 0,
            "owned_by": "local-llama-server",
            "root": EMBEDDING_MODEL_ID,
        }
    ]
    if RERANKER_ENABLED:
        local_models.append(
            {
                "id": RERANKER_MODEL_NAME,
                "object": "model",
                "created": 0,
                "owned_by": "in-process-onnx" if RERANKER_BACKEND == "onnx" else "local-llama-server",
                "root": RERANKER_ONNX_REPO_ID if RERANKER_BACKEND == "onnx" else RERANKER_MODEL_ID,
            }
        )

    # Keep the configured chat alias discoverable even if the remote /models
    # endpoint is temporarily unavailable.
    remote_models: list[dict[str, Any]] = [
        {
            "id": REMOTE_MODEL_NAME,
            "object": "model",
            "created": 0,
            "owned_by": "remote-proxy",
            "root": REMOTE_MODEL_NAME,
        }
    ]

    client: httpx.AsyncClient = request.app.state.http
    try:
        response = await client.get(
            _join_url(REMOTE_MODEL_BASE_URL, "models"),
            headers=_bearer_headers(REMOTE_MODEL_API_KEY),
            timeout=REMOTE_MODELS_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
        fetched = payload.get("data", []) if isinstance(payload, dict) else []
        if isinstance(fetched, list):
            remote_models.extend(item for item in fetched if isinstance(item, dict))
        else:
            logger.warning("Remote models response 'data' is not a list")
    except Exception as exc:
        logger.warning("Could not fetch remote models: %s", exc)

    # Preserve order while preventing duplicate model IDs.
    merged: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in local_models + remote_models:
        model_id = str(item.get("id", ""))
        if not model_id or model_id in seen_ids:
            continue
        seen_ids.add(model_id)
        merged.append(item)

    return {"object": "list", "data": merged}


@app.get("/health")
@app.get("/v1/health")
async def health_check(request: Request):
    embedding_health, reranker_health = await asyncio.gather(
        _get_embedding_health(request.app.state.http),
        _get_reranker_health(request.app.state.http, request.app),
    )

    if not embedding_health["healthy"]:
        overall_status = "error"
        http_status = 503
    elif RERANKER_ENABLED and not reranker_health["healthy"]:
        overall_status = "degraded"
        http_status = 200
    else:
        overall_status = "ok"
        http_status = 200

    backend_type = (
        reranker_health.get("reranker_backend", "onnxruntime-cpu")
        if (RERANKER_ENABLED and RERANKER_BACKEND == "onnx")
        else ("llama-server" if RERANKER_ENABLED else None)
    )
    active_reranker_model = (
        RERANKER_ONNX_REPO_ID
        if (RERANKER_ENABLED and RERANKER_BACKEND == "onnx")
        else (RERANKER_MODEL_ID if RERANKER_ENABLED else None)
    )

    return JSONResponse(
        status_code=http_status,
        content={
            "status": overall_status,
            "embedding_backend": "llama-server",
            "embedding_model_loaded": bool(embedding_health["healthy"]),
            "embedding_model_id": EMBEDDING_MODEL_ID,
            "embedding_model_name": EMBEDDING_MODEL_NAME,
            "embedding_expected_dimensions": EMBEDDING_EXPECTED_DIMENSIONS,
            "llama_server_base_url": LLAMA_SERVER_BASE_URL,
            "llama_server_model_name": LLAMA_SERVER_MODEL_NAME,
            "llama_server": embedding_health,
            "reranker_backend": backend_type,
            "reranker_enabled": RERANKER_ENABLED,
            "reranker_model_loaded": bool(reranker_health["healthy"]),
            "reranker_model_id": active_reranker_model,
            "reranker_model_name": RERANKER_MODEL_NAME if RERANKER_ENABLED else None,
            "reranker_server_base_url": (
                "in-process" if RERANKER_BACKEND == "onnx" else (RERANKER_SERVER_BASE_URL if RERANKER_ENABLED else None)
            ),
            "reranker_server_model_name": (
                RERANKER_MODEL_NAME if RERANKER_BACKEND == "onnx" else (RERANKER_SERVER_MODEL_NAME if RERANKER_ENABLED else None)
            ),
            "reranker_server": reranker_health,
            "generation_backend": REMOTE_MODEL_BASE_URL,
            "generation_model_name": REMOTE_MODEL_NAME,
        },
    )


@app.get("/")
async def root():
    return {
        "service": "local CUDA embedding/rerank/generation proxy",
        "status_endpoint": "/health",
        "embedding_endpoint": "/v1/embeddings",
        "rerank_endpoints": ["/v1/rerank", "/v2/rerank"],
        "generation_endpoints": [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
        ],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8004")),
        log_level=os.environ.get("UVICORN_LOG_LEVEL", "info"),
    )
