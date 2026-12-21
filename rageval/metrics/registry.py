"""Central metric registry declaring denominators, missing-value policies, and maturity status.

Status discipline (B4):
- `deterministic_unvalidated`: exact arithmetic on gold labels (IR metrics, `citation_validity_rate`).
- `experimental`: all heuristic, lexical-proxy, extractor-dependent, and judge metrics.
- `validated`: may ONLY be set by a future meta-evaluation result file after human calibration
  passes the declared agreement floor. Never hard-code `validated` here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from rageval.schemas import EvalCase


@dataclass(frozen=True)
class MetricSpec:
    """Metadata governing how a metric is aggregated, displayed, and interpreted."""

    name: str
    label: str
    applies_to: str  # "all" | "answerable" | "gold_ir" | "gold_facts" | "unanswerable" | "counterfactual" | "counter_evidence" | "judge"
    missing_policy: str  # "zero" | "exclude" | "error"
    backend_kind: str  # "deterministic_exact" | "lexical_proxy" | "llm_judge" | "nli"
    status: str = "experimental"  # "deterministic_unvalidated" | "experimental" (never hard-coded "validated")
    higher_is_better: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


METRIC_REGISTRY: dict[str, MetricSpec] = {
    # Layer A — IR (exact arithmetic on gold labels)
    "recall_at_1": MetricSpec("recall_at_1", "Recall@1", "gold_ir", "zero", "deterministic_exact", "deterministic_unvalidated"),
    "recall_at_3": MetricSpec("recall_at_3", "Recall@3", "gold_ir", "zero", "deterministic_exact", "deterministic_unvalidated"),
    "recall_at_5": MetricSpec("recall_at_5", "Recall@5", "gold_ir", "zero", "deterministic_exact", "deterministic_unvalidated"),
    "mrr_at_5": MetricSpec("mrr_at_5", "MRR@5", "gold_ir", "zero", "deterministic_exact", "deterministic_unvalidated"),
    "ndcg_at_5": MetricSpec("ndcg_at_5", "nDCG@5", "gold_ir", "zero", "deterministic_exact", "deterministic_unvalidated"),
    # Layer A/B — Holistic Judge Metrics
    "holistic_context_precision": MetricSpec("holistic_context_precision", "Ctx Prec (Judge)", "judge", "exclude", "llm_judge", "experimental"),
    "holistic_context_recall": MetricSpec("holistic_context_recall", "Ctx Rec (Judge)", "judge", "exclude", "llm_judge", "experimental"),
    "holistic_faithfulness": MetricSpec("holistic_faithfulness", "Faithful (Judge)", "judge", "exclude", "llm_judge", "experimental"),
    "holistic_answer_relevancy": MetricSpec("holistic_answer_relevancy", "Relevancy (Judge)", "judge", "exclude", "llm_judge", "experimental"),
    "holistic_answer_correctness": MetricSpec("holistic_answer_correctness", "Correct (Judge)", "judge", "exclude", "llm_judge", "experimental"),
    # Layer C — Quantitative & Gold-Fact Accuracy (depends on heuristic extractor -> experimental)
    "gold_fact_recall": MetricSpec("gold_fact_recall", "Fact Rec", "gold_facts", "zero", "deterministic_exact", "experimental"),
    "gold_fact_precision": MetricSpec("gold_fact_precision", "Fact Prec", "gold_facts", "exclude", "deterministic_exact", "experimental"),
    "gold_fact_uncovered_count": MetricSpec("gold_fact_uncovered_count", "Fact Uncov", "gold_facts", "exclude", "deterministic_exact", "experimental", higher_is_better=False),
    "gold_fact_unparsed_count": MetricSpec("gold_fact_unparsed_count", "Fact Unparsed", "gold_facts", "exclude", "deterministic_exact", "experimental", higher_is_better=False),
    "critical_numeric_error_rate": MetricSpec("critical_numeric_error_rate", "Crit Num Err", "gold_facts", "zero", "deterministic_exact", "experimental", higher_is_better=False),
    "numeric_fidelity_rate": MetricSpec("numeric_fidelity_rate", "Num Fid", "answerable", "zero", "deterministic_exact", "experimental"),
    "hard_numeric_contradiction_count": MetricSpec("hard_numeric_contradiction_count", "Num Contr", "all", "zero", "deterministic_exact", "experimental", higher_is_better=False),
    "numeric_unverified_count": MetricSpec("numeric_unverified_count", "Num Unver", "all", "zero", "deterministic_exact", "experimental", higher_is_better=False),
    # Layer D — Citations
    "citation_validity_rate": MetricSpec("citation_validity_rate", "Cit Valid", "answerable", "zero", "deterministic_exact", "deterministic_unvalidated"),
    "citation_recall": MetricSpec("citation_recall", "Cit Rec", "answerable", "zero", "lexical_proxy", "experimental"),
    "citation_precision": MetricSpec("citation_precision", "Cit Prec", "answerable", "zero", "lexical_proxy", "experimental"),
    "citation_f1": MetricSpec("citation_f1", "Cit F1", "answerable", "zero", "lexical_proxy", "experimental"),
    "uncited_factual_claim_rate": MetricSpec("uncited_factual_claim_rate", "Uncited", "answerable", "exclude", "deterministic_exact", "experimental", higher_is_better=False),
    "citation_laundering_count": MetricSpec("citation_laundering_count", "Laundering", "all", "zero", "lexical_proxy", "experimental", higher_is_better=False),
    "entailment_unverified_count": MetricSpec("entailment_unverified_count", "Entail Unver", "answerable", "exclude", "lexical_proxy", "experimental", higher_is_better=False),
    # Layer E — Ingestion & Per-Question Effective Recall
    "ingestion_coverage_pct": MetricSpec("ingestion_coverage_pct", "Corpus Cov%", "all", "exclude", "deterministic_exact", "experimental"),
    "effective_recall": MetricSpec("effective_recall", "Eff Rec", "gold_ir", "zero", "deterministic_exact", "experimental"),
    # Layer F — Claim Diagnostics (lexical proxy), Robustness, Counter-Evidence & Style
    "lexical_claim_recall": MetricSpec("lexical_claim_recall", "Claim Rec (Proxy)", "answerable", "exclude", "lexical_proxy", "experimental"),
    "lexical_context_utilization": MetricSpec("lexical_context_utilization", "Ctx Util (Proxy)", "answerable", "exclude", "lexical_proxy", "experimental"),
    "lexical_self_knowledge_rate": MetricSpec("lexical_self_knowledge_rate", "Self-Know (Proxy)", "answerable", "exclude", "lexical_proxy", "experimental", higher_is_better=False),
    "lexical_hallucination_rate": MetricSpec("lexical_hallucination_rate", "Halluc (Proxy)", "answerable", "exclude", "lexical_proxy", "experimental", higher_is_better=False),
    "lexical_noise_sensitivity_rate": MetricSpec("lexical_noise_sensitivity_rate", "Noise Sens (Proxy)", "answerable", "exclude", "lexical_proxy", "experimental", higher_is_better=False),
    "negative_rejection_score": MetricSpec("negative_rejection_score", "Neg Rej", "unanswerable", "zero", "lexical_proxy", "experimental"),
    "counterfactual_robustness_score": MetricSpec("counterfactual_robustness_score", "CF Robust", "counterfactual", "zero", "lexical_proxy", "experimental"),
    "retrieval_noise_ratio": MetricSpec("retrieval_noise_ratio", "Noise Ratio", "gold_ir", "exclude", "deterministic_exact", "experimental", higher_is_better=False),
    "counter_evidence_precision": MetricSpec("counter_evidence_precision", "CE Prec", "counter_evidence", "zero", "lexical_proxy", "experimental"),
    "counter_evidence_recall": MetricSpec("counter_evidence_recall", "CE Rec", "counter_evidence", "zero", "lexical_proxy", "experimental"),
    "counter_evidence_f1": MetricSpec("counter_evidence_f1", "CE F1", "counter_evidence", "zero", "lexical_proxy", "experimental"),
    "false_positive_elimination_rate": MetricSpec("false_positive_elimination_rate", "FP Elim", "counter_evidence", "zero", "lexical_proxy", "experimental"),
    "style_compliance_score": MetricSpec("style_compliance_score", "Style", "all", "exclude", "deterministic_exact", "experimental"),
}


def get_metric_spec(name: str) -> MetricSpec:
    if name in METRIC_REGISTRY:
        return METRIC_REGISTRY[name]
    return MetricSpec(name=name, label=name, applies_to="all", missing_policy="exclude", backend_kind="experimental")


def metric_applies(spec: MetricSpec, case: EvalCase) -> bool:
    """Return True if `spec` applies to `case` under the canonical denominator rules (B5)."""
    is_unanswerable = case.track == "negative_rejection" or case.metadata.get("unanswerable") is True
    applies = spec.applies_to
    if applies == "all":
        return True
    if applies == "answerable":
        return not is_unanswerable
    if applies == "unanswerable":
        return is_unanswerable
    if applies == "gold_ir":
        return bool(case.qrels or case.gold_chunk_ids or case.gold_pages or case.gold_substrings or case.gold_sources)
    if applies == "gold_facts":
        return bool(case.gold_facts)
    if applies == "counterfactual":
        return bool(case.metadata.get("counterfactual_trap"))
    if applies == "counter_evidence":
        return case.counter_evidence_expectation is not None
    return applies == "judge"
