"""Generic callable and HTTP/OpenAI-compatible RAG adapters for any external repo."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rageval.adapters.base import extract_citation_indices, register_adapter
from rageval.schemas import ADAPTER_PROTOCOL_VERSION, IngestReport, RAGResponse, RetrievedChunk


class AdapterContractError(ValueError):
    """Raised when an HTTP/external RAG adapter violates the expected response contract."""


@register_adapter("callable")
class GenericCallableAdapter:
    """Wrap any Python function `query_fn(question, **kwargs) -> RAGResponse | dict` in <10 lines."""

    protocol_version = ADAPTER_PROTOCOL_VERSION

    def __init__(
        self,
        name: str,
        *,
        query_fn: Callable[..., RAGResponse | dict[str, Any]],
        ingest_fn: Callable[[Path], IngestReport | dict[str, Any]] | None = None,
        model_info: dict[str, Any] | None = None,
        pipeline_version: str | None = None,
    ) -> None:
        self.name = name
        self._query_fn = query_fn
        self._ingest_fn = ingest_fn
        self._model_info = dict(model_info or {"adapter": "callable"})
        self.pipeline_version = pipeline_version

    def ingest(self, corpus_dir: Path) -> IngestReport:
        t0 = time.perf_counter()
        if self._ingest_fn is None:
            return IngestReport(chunk_count=0, indexing_latency_ms=0.0)
        res = self._ingest_fn(Path(corpus_dir))
        if isinstance(res, IngestReport):
            return res
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IngestReport(
            chunk_count=int(res.get("chunk_count", 0)),
            indexing_latency_ms=float(res.get("indexing_latency_ms", elapsed_ms)),
            document_count=int(res.get("document_count", 0)),
            extra={k: v for k, v in res.items() if k not in {"chunk_count", "indexing_latency_ms", "document_count"}},
        )

    def query(
        self,
        question: str,
        *,
        style: str = "standard",
        length: str = "balanced",
        top_k: int = 6,
        check_counter_evidence: bool = False,
    ) -> RAGResponse:
        t0 = time.perf_counter()
        raw = self._query_fn(
            question,
            style=style,
            length=length,
            top_k=top_k,
            check_counter_evidence=check_counter_evidence,
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if isinstance(raw, RAGResponse):
            if "total_ms" not in raw.latency_ms:
                raw.latency_ms["total_ms"] = total_ms
            if not raw.citations_used:
                raw.citations_used = extract_citation_indices(raw.answer)
            return raw

        answer = str(raw.get("answer", ""))
        chunks = [
            c if isinstance(c, RetrievedChunk) else RetrievedChunk.from_dict(c)
            for c in (raw.get("retrieved_chunks") or [])
        ]
        latency = dict(raw.get("latency_ms") or {})
        latency.setdefault("total_ms", total_ms)
        model_info = {**self._model_info, **dict(raw.get("model_info") or {})}
        return RAGResponse(
            answer=answer,
            retrieved_chunks=chunks,
            citations_used=list(raw.get("citations_used") or extract_citation_indices(answer)),
            counter_evidence=raw.get("counter_evidence"),
            latency_ms=latency,
            model_info=model_info,
        )


@register_adapter("openai_compat")
class OpenAICompatRAGAdapter:
    """Adapter for any HTTP/OpenAI-compatible RAG endpoint (reads API key strictly from env)."""

    protocol_version = ADAPTER_PROTOCOL_VERSION

    def __init__(
        self,
        name: str = "openai-compat-rag",
        *,
        endpoint_url: str,
        model: str = "default",
        api_key_env: str = "OPENAI_API_KEY",
        ingest_url: str | None = None,
        timeout: float = 120.0,
        require_chunks: bool = True,
        pipeline_version: str | None = None,
        http_client: Callable[[str, str, dict[str, Any], dict[str, str]], dict[str, Any]] | None = None,
    ) -> None:
        self.name = name
        self.endpoint_url = endpoint_url
        self.model = model
        self.api_key_env = api_key_env
        self.ingest_url = ingest_url
        self.timeout = timeout
        self.require_chunks = require_chunks
        self.pipeline_version = pipeline_version
        self._http_client = http_client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        token = os.environ.get(self.api_key_env)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = self._headers()
        if self._http_client is not None:
            return self._http_client("POST", url, payload, headers)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def ingest(self, corpus_dir: Path) -> IngestReport:
        t0 = time.perf_counter()
        if not self.ingest_url:
            return IngestReport(chunk_count=0, indexing_latency_ms=0.0)
        resp = self._post(self.ingest_url, {"corpus_dir": str(corpus_dir)})
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IngestReport(
            chunk_count=int(resp.get("chunk_count", 0)),
            indexing_latency_ms=float(resp.get("indexing_latency_ms", elapsed_ms)),
            document_count=int(resp.get("document_count", 0)),
            extra=resp,
        )

    def query(
        self,
        question: str,
        *,
        style: str = "standard",
        length: str = "balanced",
        top_k: int = 6,
        check_counter_evidence: bool = False,
    ) -> RAGResponse:
        t0 = time.perf_counter()
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": question}],
            "rag_options": {
                "style": style,
                "length": length,
                "top_k": top_k,
                "check_counter_evidence": check_counter_evidence,
            },
        }
        raw = self._post(self.endpoint_url, payload)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if raw.get("choices"):
            msg = raw["choices"][0].get("message") or {}
            answer = str(msg.get("content", ""))
            # H4: a key whose value is None counts as absent
            chunks_present = (
                msg.get("retrieved_chunks") is not None
                or raw.get("retrieved_chunks") is not None
                or raw.get("citations") is not None
            )
            if msg.get("retrieved_chunks") is not None:
                raw_chunks = msg["retrieved_chunks"]
            elif raw.get("retrieved_chunks") is not None:
                raw_chunks = raw["retrieved_chunks"]
            elif raw.get("citations") is not None:
                raw_chunks = raw["citations"]
            else:
                raw_chunks = []
        else:
            answer = str(raw.get("answer", ""))
            chunks_present = (
                raw.get("retrieved_chunks") is not None
                or raw.get("citations") is not None
            )
            if raw.get("retrieved_chunks") is not None:
                raw_chunks = raw["retrieved_chunks"]
            elif raw.get("citations") is not None:
                raw_chunks = raw["citations"]
            else:
                raw_chunks = []

        model_info: dict[str, Any] = {
            "generator": raw.get("model", self.model),
            "adapter": "openai_compat",
        }
        if not chunks_present:
            if self.require_chunks:
                raise AdapterContractError(
                    "HTTP RAG response is missing the chunk field. Expected "
                    "'retrieved_chunks: [{rank, chunk_id, source, page, text}]' "
                    "(or 'message.retrieved_chunks' / 'citations'). "
                    "Pass require_chunks=False to opt out."
                )
            model_info["adapter_warnings"] = ["NO_RETRIEVED_CHUNKS_RETURNED"]

        chunks = [RetrievedChunk.from_dict(c) for c in raw_chunks]
        return RAGResponse(
            answer=answer,
            retrieved_chunks=chunks,
            citations_used=extract_citation_indices(answer),
            counter_evidence=raw.get("counter_evidence"),
            latency_ms={"total_ms": total_ms},
            model_info=model_info,
        )
