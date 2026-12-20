"""Versioned data schemas for adapters, evaluation datasets, gold facts, and benchmark records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

ADAPTER_PROTOCOL_VERSION = "1.1"


@dataclass
class PageDiagnostic:
    """Per-page extraction diagnostic emitted during ingestion or corpus auditing."""

    source: str
    page: int
    char_count: int
    status: str  # "ok" | "empty_or_scanned" | "garbled_encoding" | "low_density"
    cid_token_count: int = 0
    printable_ratio: float = 1.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IngestReport:
    """Standardized return value from `RAGPipelineAdapter.ingest(corpus_dir)`."""

    chunk_count: int
    indexing_latency_ms: float
    document_count: int = 0
    page_diagnostics: list[PageDiagnostic] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_count": self.chunk_count,
            "indexing_latency_ms": self.indexing_latency_ms,
            "document_count": self.document_count,
            "page_diagnostics": [p.to_dict() for p in self.page_diagnostics],
            "extra": self.extra,
        }


@dataclass
class RetrievedChunk:
    """Single retrieved context chunk returned by a RAG pipeline."""

    rank: int
    chunk_id: str
    source: str
    page: int | None
    text: str
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RetrievedChunk:
        return cls(
            rank=int(data.get("rank", 1)),
            chunk_id=str(data.get("chunk_id", "")),
            source=str(data.get("source", "")),
            page=int(data["page"]) if data.get("page") is not None else None,
            text=str(data.get("text", "")),
            scores={str(k): float(v) for k, v in (data.get("scores") or {}).items()},
        )


@dataclass
class RAGResponse:
    """Standardized return value from `RAGPipelineAdapter.query(...)`."""

    answer: str
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    citations_used: list[int] = field(default_factory=list)
    counter_evidence: list[dict[str, Any]] | None = None
    latency_ms: dict[str, float] = field(default_factory=dict)
    model_info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "retrieved_chunks": [c.to_dict() for c in self.retrieved_chunks],
            "citations_used": list(self.citations_used),
            "counter_evidence": self.counter_evidence,
            "latency_ms": dict(self.latency_ms),
            "model_info": dict(self.model_info),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RAGResponse:
        return cls(
            answer=str(data.get("answer", "")),
            retrieved_chunks=[
                RetrievedChunk.from_dict(c) for c in (data.get("retrieved_chunks") or [])
            ],
            citations_used=[int(i) for i in (data.get("citations_used") or [])],
            counter_evidence=data.get("counter_evidence"),
            latency_ms={str(k): float(v) for k, v in (data.get("latency_ms") or {}).items()},
            model_info=dict(data.get("model_info") or {}),
        )


@dataclass
class CounterEvidenceExpectation:
    """Ground-truth expectation for adversarial counter-evidence evaluation."""

    expected_contradictions: list[str] = field(default_factory=list)
    false_positive_traps: list[str] = field(default_factory=list)
    primary_entity: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> CounterEvidenceExpectation | None:
        if not data:
            return None
        return cls(
            expected_contradictions=list(data.get("expected_contradictions") or []),
            false_positive_traps=list(data.get("false_positive_traps") or []),
            primary_entity=data.get("primary_entity"),
        )


@dataclass
class GoldFact:
    """Structured quantitative fact expected in the answer (P0-3 answer-level fact accuracy)."""

    entity: str
    attribute: str
    value: float
    unit: str = ""
    tolerance: float = 0.01  # relative tolerance
    comparator: str = "="  # "=" | "<" | "<=" | ">" | ">="

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldFact:
        return cls(
            entity=str(data["entity"]),
            attribute=str(data.get("attribute", "")),
            value=float(data["value"]),
            unit=str(data.get("unit", "")),
            tolerance=float(data.get("tolerance", 0.01)),
            comparator=str(data.get("comparator", "=")),
        )


@dataclass
class EvalCase:
    """Single frozen benchmark question with optional gold references, page targets, and gold facts."""

    case_id: str
    question: str
    track: str = "standard"
    reference_answer: str | None = None
    gold_sources: list[str] = field(default_factory=list)
    gold_pages: list[dict[str, Any]] = field(default_factory=list)  # [{"source": "a.pdf", "page": 2}]
    gold_chunk_ids: list[str] = field(default_factory=list)
    gold_substrings: list[str] = field(default_factory=list)
    qrels: dict[str, float] = field(default_factory=dict)  # graded relevance {target_key: grade}
    gold_facts: list[GoldFact] = field(default_factory=list)
    style: str = "standard"
    length: str = "balanced"
    top_k: int = 6
    check_counter_evidence: bool = False
    counter_evidence_expectation: CounterEvidenceExpectation | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalCase:
        return cls(
            case_id=str(data["case_id"]),
            question=str(data["question"]),
            track=str(data.get("track", "standard")),
            reference_answer=data.get("reference_answer"),
            gold_sources=list(data.get("gold_sources") or []),
            gold_pages=list(data.get("gold_pages") or []),
            gold_chunk_ids=list(data.get("gold_chunk_ids") or []),
            gold_substrings=list(data.get("gold_substrings") or []),
            qrels={str(k): float(v) for k, v in (data.get("qrels") or {}).items()},
            gold_facts=[GoldFact.from_dict(f) for f in (data.get("gold_facts") or [])],
            style=str(data.get("style", "standard")),
            length=str(data.get("length", "balanced")),
            top_k=int(data.get("top_k", 6)),
            check_counter_evidence=bool(data.get("check_counter_evidence", False)),
            counter_evidence_expectation=CounterEvidenceExpectation.from_dict(
                data.get("counter_evidence_expectation")
            ),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class EvalRecord:
    """Per-question checkpointed evaluation record written to `records.jsonl`."""

    run_id: str
    pipeline_name: str
    case_id: str
    track: str
    question: str
    response: RAGResponse
    metrics: dict[str, float | None] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    status: str = "ok"  # "ok" | "error"
    error: str | None = None
    is_mock: bool = False
    provenance_unknown: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "pipeline_name": self.pipeline_name,
            "case_id": self.case_id,
            "track": self.track,
            "question": self.question,
            "response": self.response.to_dict(),
            "metrics": dict(self.metrics),
            "diagnostics": dict(self.diagnostics),
            "warnings": list(self.warnings),
            "status": self.status,
            "error": self.error,
            "is_mock": self.is_mock,
            "provenance_unknown": self.provenance_unknown,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalRecord:
        resp = RAGResponse.from_dict(data["response"])
        diagnostics = dict(data.get("diagnostics") or {})
        if "is_mock" in data:
            is_mock = bool(data["is_mock"])
            provenance_unknown = bool(data.get("provenance_unknown", False))
        else:
            # C2: Infer mock provenance for legacy records written before `is_mock` existed
            mi = resp.model_info or {}
            adapter_val = str(mi.get("adapter") or "").lower()
            gen_val = str(mi.get("generator") or "").lower()
            diag_blob = str(diagnostics).lower()
            inferred_mock = (
                adapter_val == "mock"
                or gen_val.startswith("mock")
                or "mockjudge" in diag_blob
                or "llm_judge:mock" in diag_blob
            )
            has_identity = bool(str(mi.get("adapter") or "").strip()) or bool(
                str(mi.get("generator") or "").strip()
            )
            if inferred_mock:
                is_mock = True
                provenance_unknown = False
            elif not has_identity:
                is_mock = False
                provenance_unknown = True
            else:
                is_mock = False
                provenance_unknown = False

        return cls(
            run_id=str(data["run_id"]),
            pipeline_name=str(data["pipeline_name"]),
            case_id=str(data["case_id"]),
            track=str(data.get("track", "standard")),
            question=str(data["question"]),
            response=resp,
            metrics=dict(data.get("metrics") or {}),
            diagnostics=diagnostics,
            warnings=list(data.get("warnings") or []),
            status=str(data.get("status", "ok")),
            error=data.get("error"),
            is_mock=is_mock,
            provenance_unknown=provenance_unknown,
        )
