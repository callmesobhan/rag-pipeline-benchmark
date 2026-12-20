"""Core repo-agnostic RAG pipeline adapter interfaces.

Repo-specific adapters (e.g., `PureRAGAdapter`, `EvidenceTraceAdapter`) live under the
optional `rageval.adapters.contrib` namespace so `rag-eval-auditor` stays 100% standalone.
"""

from rageval.adapters.base import (
    ADAPTER_REGISTRY,
    RAGPipelineAdapter,
    build_adapter,
    register_adapter,
)
from rageval.adapters.generic import GenericCallableAdapter, OpenAICompatRAGAdapter
from rageval.adapters.mock import MockRAGAdapter

__all__ = [
    "ADAPTER_REGISTRY",
    "GenericCallableAdapter",
    "MockRAGAdapter",
    "OpenAICompatRAGAdapter",
    "RAGPipelineAdapter",
    "build_adapter",
    "register_adapter",
]
