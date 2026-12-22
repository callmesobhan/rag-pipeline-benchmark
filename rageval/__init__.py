"""rag-pipeline-benchmark: Standalone 6-layer RAG benchmarking and A/B auditing toolkit."""

from rageval.schemas import (
    ADAPTER_PROTOCOL_VERSION,
    CounterEvidenceExpectation,
    EvalCase,
    EvalRecord,
    IngestReport,
    PageDiagnostic,
    RAGResponse,
    RetrievedChunk,
)

__version__ = "0.1.0"

__all__ = [
    "ADAPTER_PROTOCOL_VERSION",
    "CounterEvidenceExpectation",
    "EvalCase",
    "EvalRecord",
    "IngestReport",
    "PageDiagnostic",
    "RAGResponse",
    "RetrievedChunk",
    "__version__",
]
