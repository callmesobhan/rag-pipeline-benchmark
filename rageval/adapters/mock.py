"""Deterministic mock RAG adapter for fast offline unit tests and demos."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from rageval.adapters.base import extract_citation_indices, register_adapter
from rageval.schemas import ADAPTER_PROTOCOL_VERSION, IngestReport, RAGResponse, RetrievedChunk


@register_adapter("mock")
class MockRAGAdapter:
    """Deterministic in-memory mock adapter supporting scripted or corpus-backed responses."""

    protocol_version = ADAPTER_PROTOCOL_VERSION

    def __init__(
        self,
        name: str = "mock-rag",
        *,
        responses: dict[str, RAGResponse] | None = None,
        handler: Callable[..., RAGResponse] | None = None,
        model_name: str = "mock-generator-v1",
        embedder_name: str = "mock-embedder-v1",
        latency_ms: float = 12.0,
    ) -> None:
        self.name = name
        self._responses = responses or {}
        self._handler = handler
        self._model_name = model_name
        self._embedder_name = embedder_name
        self._latency_ms = latency_ms
        self._chunks: list[RetrievedChunk] = []

    def ingest(self, corpus_dir: Path) -> IngestReport:
        t0 = time.perf_counter()
        corpus_path = Path(corpus_dir)
        chunks: list[RetrievedChunk] = []
        doc_count = 0
        if corpus_path.exists():
            for file_path in sorted(corpus_path.rglob("*")):
                if file_path.is_file() and file_path.suffix.lower() in {".md", ".txt"}:
                    doc_count += 1
                    text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
                    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
                    for idx, para in enumerate(paragraphs, start=1):
                        chunks.append(
                            RetrievedChunk(
                                rank=len(chunks) + 1,
                                chunk_id=f"{file_path.stem}_c{idx}",
                                source=file_path.name,
                                page=1,
                                text=para,
                                scores={"lexical": 1.0},
                            )
                        )
        self._chunks = chunks
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IngestReport(
            chunk_count=len(chunks),
            indexing_latency_ms=elapsed_ms,
            document_count=doc_count,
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
        if self._handler is not None:
            return self._handler(
                question,
                style=style,
                length=length,
                top_k=top_k,
                check_counter_evidence=check_counter_evidence,
            )
        if question in self._responses:
            return self._responses[question]

        # Simple lexical token overlap fallback against ingested chunks
        q_tokens = {tok.lower() for tok in question.split() if len(tok) > 2}
        scored: list[tuple[int, RetrievedChunk]] = []
        for chunk in self._chunks:
            c_tokens = {tok.lower().strip(".,;:!?()[]") for tok in chunk.text.split()}
            overlap = len(q_tokens & c_tokens)
            scored.append((overlap, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_chunks: list[RetrievedChunk] = []
        for rank, (score, chunk) in enumerate(scored[:top_k], start=1):
            top_chunks.append(
                RetrievedChunk(
                    rank=rank,
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    page=chunk.page,
                    text=chunk.text,
                    scores={"overlap": float(score)},
                )
            )
        if top_chunks:
            snippet = top_chunks[0].text.split(".")[0].strip()
            answer = f"{snippet} [1]."
        else:
            answer = "No relevant evidence found in the indexed corpus."

        return RAGResponse(
            answer=answer,
            retrieved_chunks=top_chunks,
            citations_used=extract_citation_indices(answer),
            counter_evidence=[] if check_counter_evidence else None,
            latency_ms={
                "retrieval_ms": round(self._latency_ms * 0.3, 2),
                "generation_ms": round(self._latency_ms * 0.7, 2),
                "total_ms": self._latency_ms,
            },
            model_info={
                "generator": self._model_name,
                "embedder": self._embedder_name,
                "adapter": "mock",
            },
        )
