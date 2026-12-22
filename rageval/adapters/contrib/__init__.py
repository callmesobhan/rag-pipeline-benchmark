"""Optional third-party / external repository adapters.

These adapters are NOT required by core `rag-pipeline-benchmark` and carry zero hard dependencies
on the target repositories. Import them explicitly or reference them by name in YAML configs
when you want to benchmark those specific external repositories.
"""

from rageval.adapters.contrib.evidencetrace import EvidenceTraceAdapter
from rageval.adapters.contrib.pure_rag import PureRAGAdapter

__all__ = ["EvidenceTraceAdapter", "PureRAGAdapter"]
