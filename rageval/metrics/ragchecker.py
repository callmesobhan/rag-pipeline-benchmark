"""RAGChecker-inspired Fine-Grained Claim-Level Root-Cause Diagnostics (Ru et al., NeurIPS 2024).

Separates Retriever failures from Generator failures by decomposing answers and references into
atomic claims and classifying each claim against relevant vs. noisy retrieved chunks:
- Retriever: `claim_recall`
- Generator: `context_utilization`, `self_knowledge_rate`, `hallucination_rate`, `noise_sensitivity_rate`
- Overall: `claim_precision`, `claim_f1`

These are the `lexical_*` metrics: they always use the lexical proxy, whatever `--entailment-backend` is.
They are inspired by RAGChecker, not equal to it. Here noise sensitivity counts claims supported only by
non-relevant chunks (RAGChecker counts incorrect claims), and context utilization is per relevant chunk
(RAGChecker: per reference claim). Do not compare the values with published RAGChecker numbers.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from rageval.metrics.citations import split_sentences
from rageval.metrics.entailment import LexicalOverlapProxyBackend
from rageval.metrics.ir import has_gold_relevance, is_relevant_chunk
from rageval.metrics.rgb import is_abstention
from rageval.schemas import EvalCase, RetrievedChunk

_CLAUSE_SPLIT_RE = re.compile(r"\s*;\s+|\s+,\s+(?:whereas|while|however|and\s+in)\s+", re.IGNORECASE)


@dataclass
class RAGCheckerDiagnostics:
    retriever_claim_recall: float | None
    generator_context_utilization: float | None
    generator_self_knowledge_rate: float | None
    generator_hallucination_rate: float | None
    generator_noise_sensitivity_rate: float | None
    overall_claim_precision: float | None
    overall_claim_f1: float | None
    num_answer_claims: int = 0
    num_reference_claims: int = 0
    num_unverified_claims: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decompose_atomic_claims(text: str | None) -> list[str]:
    """Deterministically decompose prose into atomic claim clauses."""
    if not text or not text.strip():
        return []
    claims: list[str] = []
    for sent in split_sentences(text):
        for clause in _CLAUSE_SPLIT_RE.split(sent):
            c = clause.strip(" .;-•*")
            if len(c) >= 10:
                claims.append(c)
    return claims


def audit_claim_diagnostics(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    case: EvalCase,
    *,
    reference_free: bool = False,
    entity_lexicon: dict[str, set[str]] | None = None,
    unit_lexicon: dict[str, Any] | None = None,
) -> RAGCheckerDiagnostics:
    """Compute RAGChecker-aligned retriever vs. generator claim-level diagnostics."""
    entails = LexicalOverlapProxyBackend(entity_lexicon=entity_lexicon, unit_lexicon=unit_lexicon).entails
    # Abstentions assert nothing, so they are neither scored nor counted in a denominator (K3)
    all_claims = decompose_atomic_claims(answer)
    ans_claims = [c for c in all_claims if not is_abstention(c)]
    ref_text = None if reference_free else case.reference_answer
    ref_claims = decompose_atomic_claims(ref_text)

    if not all_claims and not ref_claims:
        return RAGCheckerDiagnostics(
            retriever_claim_recall=None,
            generator_context_utilization=None,
            generator_self_knowledge_rate=None,
            generator_hallucination_rate=None,
            generator_noise_sensitivity_rate=None,
            overall_claim_precision=None,
            overall_claim_f1=None,
        )

    has_gold = has_gold_relevance(case)
    relevant_chunks = [c for c in retrieved_chunks if is_relevant_chunk(c, case)] if has_gold else list(retrieved_chunks)
    noisy_chunks = [c for c in retrieved_chunks if c not in relevant_chunks] if has_gold else []

    # 1. Retriever Claim Recall: fraction of reference claims supported by retrieved chunks
    retriever_claim_recall: float | None = None
    if ref_claims:
        supported_ref = sum(
            1
            for rc in ref_claims
            if any(entails(rc, c.text) is True for c in retrieved_chunks)
        )
        retriever_claim_recall = round(supported_ref / len(ref_claims), 4)

    # 2. Generator Context Utilization: fraction of relevant chunks actually utilized in answer
    context_utilization: float | None = None
    if relevant_chunks and ans_claims:
        used_rel = sum(
            1
            for c in relevant_chunks
            if any(entails(ac, c.text) is True for ac in ans_claims)
        )
        context_utilization = round(used_rel / len(relevant_chunks), 4)

    # 3. Classify each answer claim
    if not ans_claims:
        return RAGCheckerDiagnostics(
            retriever_claim_recall=retriever_claim_recall,
            generator_context_utilization=0.0 if relevant_chunks else None,
            generator_self_knowledge_rate=None,
            generator_hallucination_rate=0.0 if all_claims else None,  # pure abstention invents nothing
            generator_noise_sensitivity_rate=0.0 if all_claims else None,
            overall_claim_precision=0.0 if ref_claims else None,
            overall_claim_f1=0.0 if ref_claims else None,
            num_answer_claims=0,
            num_reference_claims=len(ref_claims),
        )

    n_unverified = 0
    entailed_by_any_ctx = 0
    entailed_by_noise_only = 0
    correct_claims = 0
    self_knowledge_claims = 0
    hallucinated_claims = 0

    for ac in ans_claims:
        rel_verdicts = [entails(ac, c.text) for c in relevant_chunks]
        noise_verdicts = [entails(ac, c.text) for c in noisy_chunks]
        in_rel = any(v is True for v in rel_verdicts)
        in_noise = any(v is True for v in noise_verdicts)
        in_ctx = in_rel or in_noise
        if not in_ctx and None in rel_verdicts + noise_verdicts:
            n_unverified += 1  # The proxy cannot tell: neither supported nor hallucinated
            continue
        if in_ctx:
            entailed_by_any_ctx += 1
        if in_noise and not in_rel:
            entailed_by_noise_only += 1

        in_ref = any(entails(ac, rc) is True for rc in ref_claims)
        if in_ref:
            correct_claims += 1
            if not in_ctx:
                self_knowledge_claims += 1
        elif not in_ctx:
            hallucinated_claims += 1

    n_scored = len(ans_claims) - n_unverified

    def _rate(count: int) -> float | None:
        return round(count / n_scored, 4) if n_scored else None

    self_knowledge_rate = _rate(self_knowledge_claims) if ref_claims else None
    hallucination_rate = _rate(hallucinated_claims)
    noise_sensitivity_rate = _rate(entailed_by_noise_only) if noisy_chunks else 0.0

    claim_precision: float | None = None
    claim_f1: float | None = None
    if ref_claims and n_scored:
        claim_precision = round(correct_claims / n_scored, 4)
        # Recall of reference claims actually captured in the answer
        ans_ref_recall = (
            sum(1 for rc in ref_claims if any(entails(rc, ac) is True for ac in ans_claims))
            / len(ref_claims)
        )
        if claim_precision + ans_ref_recall > 0:
            claim_f1 = round(2 * claim_precision * ans_ref_recall / (claim_precision + ans_ref_recall), 4)
        else:
            claim_f1 = 0.0

    return RAGCheckerDiagnostics(
        retriever_claim_recall=retriever_claim_recall,
        generator_context_utilization=context_utilization,
        generator_self_knowledge_rate=self_knowledge_rate,
        generator_hallucination_rate=hallucination_rate,
        generator_noise_sensitivity_rate=noise_sensitivity_rate,
        overall_claim_precision=claim_precision,
        overall_claim_f1=claim_f1,
        num_answer_claims=len(ans_claims),
        num_reference_claims=len(ref_claims),
        num_unverified_claims=n_unverified,
    )
