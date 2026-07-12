"""Local OpenAI-compatible proxy + ONNX embedding/rerank service.

Refactor of local_embedding.py:
- /v1/chat/completions, /v1/completions, /v1/responses still proxy to REMOTE_MODEL_BASE_URL.
- /v1/embeddings is served locally with onnx-community/Qwen3-Embedding-0.6B-ONNX.
- /v1/rerank and /v2/rerank remain local CrossEncoder rerank endpoints.

Required embedding deps:
    pip install onnxruntime transformers huggingface_hub numpy

Optional rerank deps:
    pip install sentence-transformers

Useful env vars:
    EMBEDDING_MODEL_ID=onnx-community/Qwen3-Embedding-0.6B-ONNX
    EMBEDDING_MODEL_NAME=embed
    ONNX_MODEL_FILE=onnx/model.onnx            # optional; relative to HF snapshot or absolute path
    ONNX_PROVIDER=CPUExecutionProvider         # or CUDAExecutionProvider if desired
    ONNX_INTRA_OP_NUM_THREADS=0                # 0 lets ORT decide
    ONNX_INTER_OP_NUM_THREADS=0
    EMBEDDING_MAX_LENGTH=8192
    EMBEDDING_BATCH_SIZE=8
    EMBEDDING_NORMALIZE=true
    EMBEDDING_PREFIX=                          # optional text prepended to every input
    LOAD_RERANKER=true
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
from functools import partial
from pathlib import Path
from typing import Any, Iterable, List, Optional, Union

import httpx
import numpy as np
import onnxruntime as ort
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from huggingface_hub import snapshot_download
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from transformers import AutoTokenizer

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

try:
    from sentence_transformers import CrossEncoder
except Exception:  # sentence-transformers is optional if reranking is disabled
    CrossEncoder = None  # type: ignore[assignment]


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

EMBEDDING_MODEL_ID = os.environ.get("EMBEDDING_MODEL_ID", "janni-t/qwen3-embedding-0.6b-tei-onnx")
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "embed")
ONNX_MODEL_FILE = os.environ.get("ONNX_MODEL_FILE", "")
ONNX_PROVIDER = os.environ.get("ONNX_PROVIDER", "CPUExecutionProvider")
ONNX_INTRA_OP_NUM_THREADS = int(os.environ.get("ONNX_INTRA_OP_NUM_THREADS", "0"))
ONNX_INTER_OP_NUM_THREADS = int(os.environ.get("ONNX_INTER_OP_NUM_THREADS", "0"))
EMBEDDING_MAX_LENGTH = int(os.environ.get("EMBEDDING_MAX_LENGTH", "8192"))
EMBEDDING_BATCH_SIZE = int(os.environ.get("EMBEDDING_BATCH_SIZE", "8"))
EMBEDDING_NORMALIZE = os.environ.get("EMBEDDING_NORMALIZE", "true").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
EMBEDDING_PREFIX = os.environ.get("EMBEDDING_PREFIX", "")
HF_CACHE_DIR = os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE") or None


# Backing model actually loaded by SentenceTransformers
RERANKER_MODEL_ID = os.environ.get("RERANKER_MODEL_ID", "mixedbread-ai/mxbai-rerank-xsmall-v1")
RERANKER_MODEL_NAME = os.environ.get("RERANKER_MODEL_NAME", "rerank")
LOAD_RERANKER = os.environ.get("LOAD_RERANKER", "true").lower() in {
    "1",
    "true",
    "yes",
    "on",
}

REMOTE_MODEL_BASE_URL = os.environ.get("REMOTE_MODEL_BASE_URL", "https://ai.garion.us/v1")
REMOTE_MODEL_API_KEY = os.environ.get("REMOTE_MODEL_API_KEY", "dummy")
REMOTE_MODEL_NAME = os.environ.get("REMOTE_MODEL_NAME", "chat")


# -----------------------------------------------------------------------------
# Embedding backend
# -----------------------------------------------------------------------------


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, ord=2, axis=1, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return x / denom


def _last_token_pool(last_hidden_state: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Pool the final non-padding token for decoder-style embedding models."""
    if last_hidden_state.ndim != 3:
        raise ValueError(f"Expected 3D hidden states, got shape={last_hidden_state.shape}")
    sequence_lengths = attention_mask.astype(np.int64).sum(axis=1) - 1
    sequence_lengths = np.clip(sequence_lengths, 0, last_hidden_state.shape[1] - 1)
    batch_indices = np.arange(last_hidden_state.shape[0])
    return last_hidden_state[batch_indices, sequence_lengths]


class ONNXEmbeddingBackend:
    def __init__(self) -> None:
        self.model_id = EMBEDDING_MODEL_ID
        self.model_name = EMBEDDING_MODEL_NAME
        self.max_length = EMBEDDING_MAX_LENGTH
        self.batch_size = max(1, EMBEDDING_BATCH_SIZE)
        self.normalize = EMBEDDING_NORMALIZE
        self.prefix = EMBEDDING_PREFIX

        logger.info("Loading tokenizer for %s", self.model_id)
        self.model_dir = Path(
            snapshot_download(
                repo_id=self.model_id,
                cache_dir=HF_CACHE_DIR,
                token=os.environ.get("HF_TOKEN"),
                allow_patterns=[
                    "*.json",
                    "*.txt",
                    "tokenizer*",
                    "sentencepiece*",
                    "onnx/*.onnx",
                    "*.onnx",
                ],
            )
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=True)
        self.onnx_path = self._resolve_onnx_path()

        logger.info("Loading ONNX embedding model from %s", self.onnx_path)
        sess_options = ort.SessionOptions()
        if ONNX_INTRA_OP_NUM_THREADS > 0:
            sess_options.intra_op_num_threads = ONNX_INTRA_OP_NUM_THREADS
        if ONNX_INTER_OP_NUM_THREADS > 0:
            sess_options.inter_op_num_threads = ONNX_INTER_OP_NUM_THREADS

        available = ort.get_available_providers()
        providers = [ONNX_PROVIDER] if ONNX_PROVIDER in available else ["CPUExecutionProvider"]
        if ONNX_PROVIDER not in available:
            logger.warning(
                "Requested ONNX provider %s is unavailable; using CPUExecutionProvider. Available=%s",
                ONNX_PROVIDER,
                available,
            )

        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=sess_options, providers=providers
        )
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.output_names = [o.name for o in self.session.get_outputs()]
        logger.info(
            "Embedding model loaded. provider=%s inputs=%s outputs=%s",
            self.session.get_providers(),
            sorted(self.input_names),
            self.output_names,
        )

    def _resolve_onnx_path(self) -> Path:
        if ONNX_MODEL_FILE:
            path = Path(ONNX_MODEL_FILE)
            if not path.is_absolute():
                path = self.model_dir / path
            if not path.exists():
                raise FileNotFoundError(f"ONNX_MODEL_FILE does not exist: {path}")
            return path

        candidates = list((self.model_dir / "onnx").glob("*.onnx")) + list(
            self.model_dir.glob("*.onnx")
        )
        if not candidates:
            raise FileNotFoundError(f"No ONNX files found under {self.model_dir}")

        preferred_names = [
            "model.onnx",
            "model_quantized.onnx",
            "model_fp16.onnx",
            "model_int8.onnx",
        ]
        by_name = {p.name: p for p in candidates}
        for name in preferred_names:
            if name in by_name:
                return by_name[name]
        return sorted(candidates, key=lambda p: str(p))[0]

    def _prepare_inputs(self, texts: list[str]) -> dict[str, np.ndarray]:
        prepared = [f"{self.prefix}{text}" if self.prefix else text for text in texts]
        encoded = self.tokenizer(
            prepared,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )

        ort_inputs: dict[str, np.ndarray] = {}
        for key, value in encoded.items():
            if key in self.input_names:
                ort_inputs[key] = value.astype(np.int64, copy=False)
        if "input_ids" not in ort_inputs:
            raise RuntimeError(
                f"Tokenizer did not produce required input_ids. ORT input names={self.input_names}"
            )
        return ort_inputs

    def _pool_outputs(
        self, outputs: list[np.ndarray], attention_mask: np.ndarray, dimensions: Optional[int]
    ) -> np.ndarray:
        # Prefer a direct 2D embedding output if the ONNX graph provides one.
        output_by_name = dict(zip(self.output_names, outputs))
        for key in ("sentence_embedding", "embeddings", "embedding", "pooler_output"):
            value = output_by_name.get(key)
            if isinstance(value, np.ndarray) and value.ndim == 2:
                emb = value
                break
        else:
            first = outputs[0]
            if first.ndim == 2:
                emb = first
            elif first.ndim == 3:
                emb = _last_token_pool(first, attention_mask)
            else:
                raise RuntimeError(
                    f"Cannot infer embedding output from shape={first.shape}; outputs={self.output_names}"
                )

        emb = emb.astype(np.float32, copy=False)
        if dimensions is not None:
            if dimensions <= 0:
                raise ValueError("dimensions must be positive")
            if dimensions > emb.shape[1]:
                raise ValueError(
                    f"Requested dimensions={dimensions}, but model output has only {emb.shape[1]} dimensions"
                )
            emb = emb[:, :dimensions]
        if self.normalize:
            emb = _l2_normalize(emb)
        return emb

    def encode(self, texts: list[str], dimensions: Optional[int] = None) -> tuple[np.ndarray, int]:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32), 0

        all_embeddings: list[np.ndarray] = []
        prompt_tokens = 0
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            ort_inputs = self._prepare_inputs(batch)
            attention_mask = ort_inputs.get("attention_mask")
            if attention_mask is None:
                attention_mask = np.ones_like(ort_inputs["input_ids"], dtype=np.int64)
            prompt_tokens += int(attention_mask.sum())
            outputs = self.session.run(None, ort_inputs)
            all_embeddings.append(self._pool_outputs(outputs, attention_mask, dimensions))
        return np.vstack(all_embeddings), prompt_tokens


try:
    embedding_backend: Optional[ONNXEmbeddingBackend] = ONNXEmbeddingBackend()
except Exception as exc:
    logger.exception("Failed to load ONNX embedding backend: %s", exc)
    embedding_backend = None


# -----------------------------------------------------------------------------
# Optional reranker
# -----------------------------------------------------------------------------

if LOAD_RERANKER and CrossEncoder is not None:
    try:
        logger.info("Loading reranker model %s", RERANKER_MODEL_ID)
        reranker_model = CrossEncoder(
            RERANKER_MODEL_ID,
            device="cpu",
            max_length=512,
            cache_folder=HF_CACHE_DIR,
            token=os.environ.get("HF_TOKEN"),
        )
        logger.info(f"Reranker model '{RERANKER_MODEL_ID}' loaded successfully as '{RERANKER_MODEL_NAME}'.")
    except Exception as exc:
        logger.exception("Failed to load reranker model: %s", exc)
        reranker_model = None
else:
    reranker_model = None
    if LOAD_RERANKER:
        logger.warning("sentence-transformers is unavailable; reranker disabled")

def validate_reranker_model_name(model: str | None) -> None:
    if model in (None, "", RERANKER_MODEL_NAME, RERANKER_MODEL_ID):
        return
    raise HTTPException(
        status_code=404,
        detail=f"Reranker model '{model}' not found. Available model: '{RERANKER_MODEL_NAME}'.",
    )

# -----------------------------------------------------------------------------
# API models
# -----------------------------------------------------------------------------


class OpenAIEmbeddingRequest(BaseModel):
    input: Union[str, List[str]]
    model: Optional[str] = Field(default=None)
    encoding_format: Optional[str] = Field(default="float")
    dimensions: Optional[int] = Field(default=None)


class EmbeddingData(BaseModel):
    object: str = "embedding"
    embedding: Union[List[float], str]
    index: int


class UsageData(BaseModel):
    prompt_tokens: int = 0
    total_tokens: int = 0


class OpenAIEmbeddingResponse(BaseModel):
    object: str = "list"
    data: List[EmbeddingData]
    model: str
    usage: UsageData


class CohereRerankRequest(BaseModel):
    query: str
    documents: List[str]
    top_n: int | None = Field(default=None)
    model: str | None = Field(default=RERANKER_MODEL_NAME)


class RerankResult(BaseModel):
    index: int
    relevance_score: float


class CohereRerankResponse(BaseModel):
    results: List[RerankResult]


# -----------------------------------------------------------------------------
# FastAPI app and proxy helpers
# -----------------------------------------------------------------------------

app = FastAPI(title="Local ONNX Embedding + Rerank + Chat Proxy")


async def proxy_request(request: Request, path: str) -> StreamingResponse:
    """Forward chat/completion-style requests to the remote OpenAI-compatible model."""
    url = f"{REMOTE_MODEL_BASE_URL.rstrip('/')}/{path}"
    headers = dict(request.headers)
    headers.pop("host", None)
    headers.pop("content-length", None)
    headers["authorization"] = f"Bearer {REMOTE_MODEL_API_KEY}"

    try:
        body = await request.json()
    except Exception:
        body = None

    client = httpx.AsyncClient(timeout=None)
    req = client.build_request(request.method, url, headers=headers, json=body)
    resp = await client.send(req, stream=True)
    return StreamingResponse(
        resp.aiter_bytes(),
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type"),
        background=BackgroundTask(client.aclose),
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    return await proxy_request(request, "chat/completions")


@app.post("/v1/completions")
async def completions(request: Request):
    return await proxy_request(request, "completions")


@app.post("/v1/responses")
async def responses(request: Request):
    return await proxy_request(request, "responses")


@app.post("/v1/embeddings", response_model=OpenAIEmbeddingResponse)
async def create_embeddings(request: OpenAIEmbeddingRequest):
    if embedding_backend is None:
        raise HTTPException(status_code=503, detail="ONNX embedding model is not available")
    
    encoding_format = request.encoding_format or "float"
    if encoding_format not in ("float", "base64"):
        raise HTTPException(
            status_code=400,
            detail="Only encoding_format='float' or 'base64' is supported by this local server",
        )

    inputs = [request.input] if isinstance(request.input, str) else request.input
    if not inputs:
        raise HTTPException(status_code=400, detail="input must not be empty")
    if not all(isinstance(item, str) for item in inputs):
        raise HTTPException(status_code=400, detail="input must be a string or list of strings")

    loop = asyncio.get_running_loop()
    try:
        vectors, prompt_tokens = await loop.run_in_executor(
            None, partial(embedding_backend.encode, inputs, request.dimensions)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Embedding generation failed")
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {exc}") from exc

    if encoding_format == "base64":
        data = [
            EmbeddingData(
                index=i,
                embedding=base64.b64encode(vectors[i].astype(np.float32).tobytes()).decode("utf-8"),
            )
            for i in range(vectors.shape[0])
        ]
    else:
        data = [
            EmbeddingData(index=i, embedding=vectors[i].astype(float).tolist())
            for i in range(vectors.shape[0])
        ]

    return OpenAIEmbeddingResponse(
        data=data,
        model=request.model or EMBEDDING_MODEL_NAME,
        usage=UsageData(prompt_tokens=prompt_tokens, total_tokens=prompt_tokens),
    )


@app.get("/v1/models")
async def list_models():
    local_models = [
        {
            "id": EMBEDDING_MODEL_NAME,
            "object": "model",
            "owned_by": "local",
            "root": EMBEDDING_MODEL_ID,
        },
        {
            "id": RERANKER_MODEL_NAME,
            "object": "model",
            "owned_by": "local",
            "root": RERANKER_MODEL_ID,
        },
    ]   

    async with httpx.AsyncClient(timeout=10) as client:
        try:
            resp = await client.get(
                f"{REMOTE_MODEL_BASE_URL.rstrip('/')}/models",
                headers={"Authorization": f"Bearer {REMOTE_MODEL_API_KEY}"},
            )
            resp.raise_for_status()
            remote = resp.json().get("data", [])
            if not isinstance(remote, list):
                logger.warning("Remote models data is not a list: %s", remote)
                remote = []
        except Exception as exc:
            logger.warning("Could not fetch remote models: %s", exc)
            remote = []

    return {"object": "list", "data": local_models + remote}


def _rerank_impl(request: CohereRerankRequest) -> CohereRerankResponse:
    if reranker_model is None:
        raise HTTPException(status_code=503, detail="Reranker model is not available")
    if not request.documents:
        return CohereRerankResponse(results=[])

    pairs = [[request.query, doc] for doc in request.documents]
    scores = reranker_model.predict(pairs, show_progress_bar=False)
    indexed_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    top_n = request.top_n if request.top_n is not None else len(indexed_scores)
    return CohereRerankResponse(
        results=[
            RerankResult(index=idx, relevance_score=float(score))
            for idx, score in indexed_scores[:top_n]
        ]
    )


@app.post("/v1/rerank", response_model=CohereRerankResponse)
async def rerank_v1(request: CohereRerankRequest):
    validate_reranker_model_name(request.model)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, partial(_rerank_impl, request))


@app.post("/v2/rerank", response_model=CohereRerankResponse)
async def rerank_v2(request: CohereRerankRequest):
    validate_reranker_model_name(request.model)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, partial(_rerank_impl, request))


@app.get("/health")
async def health_check():
    return {
        "status": "ok" if embedding_backend is not None else "error",
        "embedding_model_loaded": embedding_backend is not None,
        "embedding_model_id": EMBEDDING_MODEL_ID,
        "embedding_model_name": EMBEDDING_MODEL_NAME,
        "onnx_provider": embedding_backend.session.get_providers() if embedding_backend else [],
        "onnx_path": str(embedding_backend.onnx_path) if embedding_backend else None,
        "reranker_model_loaded": reranker_model is not None,
        "reranker_model_id": RERANKER_MODEL_ID if reranker_model is not None else None,
        "reranker_model_name": RERANKER_MODEL_NAME if reranker_model is not None else None,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8004")),
    )
