"""Adapter for `Pure-RAG` (supports in-process `PureRAGEngine` or HTTP REST API)."""

from __future__ import annotations

import contextlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from rageval.adapters.base import extract_citation_indices, register_adapter
from rageval.schemas import (
    ADAPTER_PROTOCOL_VERSION,
    IngestReport,
    PageDiagnostic,
    RAGResponse,
    RetrievedChunk,
)


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_pure_rag_citations(raw_citations: list[dict[str, Any]]) -> list[RetrievedChunk]:
    chunks: list[RetrievedChunk] = []
    for idx, cit in enumerate(raw_citations or [], start=1):
        scores: dict[str, float] = {}
        for key in ("rerank_score", "rrf_score", "dense_score", "bm25_score", "score"):
            if key in cit and cit[key] is not None:
                with contextlib.suppress(TypeError, ValueError):
                    scores[key] = float(cit[key])
        page_val = cit.get("page") or cit.get("page_number")
        chunks.append(
            RetrievedChunk(
                rank=int(cit.get("rank", idx)),
                chunk_id=str(cit.get("chunk_id", f"chunk_{idx}")),
                source=str(cit.get("filename") or cit.get("source") or "unknown"),
                page=int(page_val) if page_val is not None else None,
                text=str(
                    cit.get("full_text")
                    or cit.get("raw_text")
                    or cit.get("text")
                    or cit.get("snippet")
                    or cit.get("excerpt")
                    or ""
                ),
                scores=scores,
            )
        )
    return chunks


def _parse_blindspot_diagnostics(cert: dict[str, Any] | None) -> list[PageDiagnostic]:
    if not cert:
        return []
    diagnostics: list[PageDiagnostic] = []
    for doc in cert.get("documents", []) or []:
        source = str(doc.get("filename") or doc.get("source") or "unknown")
        for pg in doc.get("pages", []) or doc.get("flagged_pages", []) or []:
            diagnostics.append(
                PageDiagnostic(
                    source=source,
                    page=int(pg.get("page", 1)),
                    char_count=int(pg.get("char_count", 0)),
                    status=str(pg.get("status", "ok")),
                    cid_token_count=int(pg.get("cid_token_count", 0)),
                    printable_ratio=float(pg.get("printable_ratio", 1.0)),
                    notes=str(pg.get("reason") or pg.get("notes") or ""),
                )
            )
    return diagnostics


@register_adapter("pure_rag")
class PureRAGAdapter:
    """Connects to a `Pure-RAG` instance via either Python `PureRAGEngine` or HTTP endpoints.

    Two modes:
    1. HTTP mode: pass `base_url="http://127.0.0.1:8000"` (uses `/api/ingest`, `/api/chat`, `/api/audit/blindspots`).
    2. In-process mode: pass `engine=<PureRAGEngine>` or `repo_path="/path/to/Pure-RAG"` with optional `config_overrides`.
    """

    protocol_version = ADAPTER_PROTOCOL_VERSION

    def __init__(
        self,
        name: str = "pure-rag",
        *,
        base_url: str | None = None,
        engine: Any | None = None,
        repo_path: str | Path | None = None,
        data_dir: str | Path | None = None,
        config_overrides: dict[str, Any] | None = None,
        timeout: float = 120.0,
        http_client: Any | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/") if base_url else None
        self._engine = engine
        self._repo_path = Path(repo_path) if repo_path else None
        self._data_dir = Path(data_dir) if data_dir else None
        self._config_overrides = dict(config_overrides or {})
        self._timeout = timeout
        self._http_client = http_client

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self.base_url is not None
        url = f"{self.base_url}{path}"
        if self._http_client is not None:
            return self._http_client(method, url, payload)
        return _http_json(method, url, payload, timeout=self._timeout)

    def _ensure_engine(self, corpus_dir: Path | None = None) -> Any:
        if self._engine is not None:
            return self._engine
        if self._repo_path and str(self._repo_path) not in sys.path:
            sys.path.insert(0, str(self._repo_path))
        from purerag.config import PureRAGConfig  # type: ignore[import-not-found]
        from purerag.rag.engine import PureRAGEngine  # type: ignore[import-not-found]

        cfg = PureRAGConfig()
        if corpus_dir is not None:
            cfg.pdfs_dir = str(corpus_dir)
        if self._data_dir is not None:
            cfg.data_dir = str(self._data_dir)
        for key, value in self._config_overrides.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
        self._engine = PureRAGEngine(cfg)
        return self._engine

    def ingest(self, corpus_dir: Path) -> IngestReport:
        corpus_path = Path(corpus_dir)
        t0 = time.perf_counter()

        if self.base_url:
            ingest_resp = self._request("POST", "/api/ingest?force=true", payload={})
            blindspots = None
            try:
                blindspots = self._request("GET", "/api/audit/blindspots")
            except Exception:
                blindspots = None
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            engine_meta = ingest_resp.get("engine") or {}
            return IngestReport(
                chunk_count=int(engine_meta.get("total_chunks", 0)),
                indexing_latency_ms=elapsed_ms,
                document_count=int(engine_meta.get("total_documents", 0)),
                page_diagnostics=_parse_blindspot_diagnostics(blindspots),
                extra={"ingest_summary": ingest_resp.get("ingest_summary"), "blindspots": blindspots},
            )

        engine = self._ensure_engine(corpus_dir=corpus_path)
        pdfs_dir = Path(engine.config.pdfs_dir)
        if corpus_path.resolve() != pdfs_dir.resolve():
            pdfs_dir.mkdir(parents=True, exist_ok=True)
            for item in corpus_path.iterdir():
                if item.is_file():
                    shutil.copy2(item, pdfs_dir / item.name)
        summary = engine.scan_and_ingest(force_reindex=True)
        blindspots = None
        if hasattr(engine, "blind_spot_certificate"):
            try:
                cert = engine.blind_spot_certificate()
                blindspots = cert.to_dict() if hasattr(cert, "to_dict") else dict(cert)
            except Exception:
                blindspots = None
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IngestReport(
            chunk_count=len(getattr(engine, "chunks", [])),
            indexing_latency_ms=elapsed_ms,
            document_count=len(getattr(engine, "documents_meta", {})),
            page_diagnostics=_parse_blindspot_diagnostics(blindspots),
            extra={"ingest_summary": summary, "blindspots": blindspots},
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
        if self.base_url:
            payload = {
                "question": question,
                "style": style,
                "length": length,
                "top_k": top_k,
                "counter_evidence": check_counter_evidence,
            }
            raw = self._request("POST", "/api/chat", payload=payload)
        else:
            engine = self._ensure_engine()
            raw = engine.query(
                question=question,
                length=length,
                style=style,
                top_k=top_k,
                save_to_history=False,
                check_counter_evidence=check_counter_evidence,
            )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        answer = str(raw.get("answer", ""))
        chunks = _parse_pure_rag_citations(raw.get("citations") or [])
        metrics = raw.get("pipeline_metrics") or {}
        latency = {
            "retrieval_ms": float(metrics.get("retrieval_ms", 0.0)),
            "generation_ms": float(metrics.get("generation_ms", 0.0)),
            "total_ms": total_ms,
        }
        model_info = {
            "generator": metrics.get("generator", "unknown"),
            "embedder": metrics.get("embedder", "unknown"),
            "reranker": metrics.get("reranker", "none"),
            "adapter": "pure_rag",
        }
        return RAGResponse(
            answer=answer,
            retrieved_chunks=chunks,
            citations_used=extract_citation_indices(answer),
            counter_evidence=raw.get("counter_evidence"),
            latency_ms=latency,
            model_info=model_info,
        )
