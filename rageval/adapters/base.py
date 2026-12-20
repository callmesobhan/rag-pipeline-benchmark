"""Minimal versioned adapter protocol (`RAGPipelineAdapter`) and dynamic registry."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from rageval.schemas import ADAPTER_PROTOCOL_VERSION, IngestReport, RAGResponse

CITATION_INDEX_RE = re.compile(r"\[(\d+)\]")


def extract_citation_indices(answer: str) -> list[int]:
    """Extract sorted unique 1-based inline citation indices like `[1]`, `[2]` from text."""
    seen: list[int] = []
    for match in CITATION_INDEX_RE.finditer(answer or ""):
        idx = int(match.group(1))
        if idx not in seen:
            seen.append(idx)
    return seen


@runtime_checkable
class RAGPipelineAdapter(Protocol):
    """Decoupled interface implemented by any RAG system under evaluation."""

    name: str
    protocol_version: str

    def ingest(self, corpus_dir: Path) -> IngestReport:
        """Ingest all supported documents in `corpus_dir` and return indexing diagnostics."""
        ...

    def query(
        self,
        question: str,
        *,
        style: str = "standard",
        length: str = "balanced",
        top_k: int = 6,
        check_counter_evidence: bool = False,
    ) -> RAGResponse:
        """Query the pipeline and return a standardized `RAGResponse`."""
        ...


ADAPTER_REGISTRY: dict[str, Callable[..., RAGPipelineAdapter]] = {}


def register_adapter(kind: str):
    """Decorator to register an adapter constructor under a config key."""

    def _decorator(cls_or_fn: Callable[..., RAGPipelineAdapter]):
        ADAPTER_REGISTRY[kind] = cls_or_fn
        return cls_or_fn

    return _decorator


_OPTIONAL_CONTRIB_ADAPTERS: dict[str, str] = {
    "pure_rag": "rageval.adapters.contrib.pure_rag",
    "evidencetrace": "rageval.adapters.contrib.evidencetrace",
}


def build_adapter(spec: dict[str, Any]) -> RAGPipelineAdapter:
    """Instantiate an adapter from a YAML/JSON pipeline specification.

    Optional contrib adapters (like `pure_rag` or `evidencetrace`) are imported lazily
    only when explicitly requested by config.
    """
    kind = spec.get("adapter")
    if kind and kind not in ADAPTER_REGISTRY and kind in _OPTIONAL_CONTRIB_ADAPTERS:
        __import__(_OPTIONAL_CONTRIB_ADAPTERS[kind])
    if not kind or kind not in ADAPTER_REGISTRY:
        available = sorted(set(ADAPTER_REGISTRY) | set(_OPTIONAL_CONTRIB_ADAPTERS))
        raise ValueError(
            f"Unknown adapter {kind!r}. Available adapters: {available}"
        )
    kwargs = {k: v for k, v in spec.items() if k != "adapter"}
    adapter = ADAPTER_REGISTRY[kind](**kwargs)
    if not getattr(adapter, "protocol_version", None):
        adapter.protocol_version = ADAPTER_PROTOCOL_VERSION
    return adapter
