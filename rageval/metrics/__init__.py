"""Deterministic and LLM-assisted evaluation metrics across all evaluation layers."""

from rageval.metrics.adversarial import (
    CounterEvidenceAudit,
    StyleCalibrationAudit,
    evaluate_counter_evidence,
    evaluate_style_calibration,
)
from rageval.metrics.citations import CitationAuditResult, audit_citations
from rageval.metrics.entailment import (
    EntailmentBackend,
    JudgeEntailmentBackend,
    LexicalOverlapProxyBackend,
    NLIEntailmentBackend,
)
from rageval.metrics.ingestion import (
    CorpusAuditReport,
    audit_corpus,
    compute_effective_recall,
    compute_per_question_effective_recall,
    create_raster_scanned_pdf,
)
from rageval.metrics.ir import compute_ir_metrics
from rageval.metrics.numeric import (
    NumericAuditResult,
    NumericQuantity,
    audit_numeric_fidelity,
    evaluate_gold_facts,
    extract_quantities,
    gold_fact_coverage,
    load_entity_lexicon,
    load_unit_lexicon,
    normalize_quantity,
)
from rageval.metrics.ragchecker import (
    RAGCheckerDiagnostics,
    audit_claim_diagnostics,
    decompose_atomic_claims,
)
from rageval.metrics.registry import METRIC_REGISTRY, MetricSpec, get_metric_spec, metric_applies
from rageval.metrics.rgb import RGBRobustnessAudit, evaluate_rgb_robustness, is_abstention

__all__ = [
    "METRIC_REGISTRY",
    "CitationAuditResult",
    "CorpusAuditReport",
    "CounterEvidenceAudit",
    "EntailmentBackend",
    "JudgeEntailmentBackend",
    "LexicalOverlapProxyBackend",
    "MetricSpec",
    "NLIEntailmentBackend",
    "NumericAuditResult",
    "NumericQuantity",
    "RAGCheckerDiagnostics",
    "RGBRobustnessAudit",
    "StyleCalibrationAudit",
    "audit_citations",
    "audit_claim_diagnostics",
    "audit_corpus",
    "audit_numeric_fidelity",
    "compute_effective_recall",
    "compute_ir_metrics",
    "compute_per_question_effective_recall",
    "create_raster_scanned_pdf",
    "decompose_atomic_claims",
    "evaluate_counter_evidence",
    "evaluate_gold_facts",
    "evaluate_rgb_robustness",
    "evaluate_style_calibration",
    "extract_quantities",
    "get_metric_spec",
    "gold_fact_coverage",
    "is_abstention",
    "load_entity_lexicon",
    "load_unit_lexicon",
    "metric_applies",
    "normalize_quantity",
]
