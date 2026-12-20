"""RAGChecker-inspired Fine-Grained Claim-Level Root-Cause Diagnostics (Ru et al., NeurIPS 2024).

Separates Retriever failures from Generator failures by decomposing answers and references into
atomic claims and classifying each claim against relevant vs. noisy retrieved chunks:
- Retriever: `claim_recall`
- Generator: `context_utilization`, `self_knowledge_rate`, `hallucination_rate`, `noise_sensitivity_rate`
- Overall: `claim_precision`, `claim_f1`
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from rageval.metrics.citations import _deterministic_entails, split_sentences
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


def _chunk_matches_gold(chunk: RetrievedChunk, case: EvalCase) -> bool:
    if case.gold_chunk_ids and chunk.chunk_id in case.gold_chunk_ids:
        return True
    if case.gold_substrings and any(s.lower() in chunk.text.lower() for s in case.gold_substrings):
        return True
    return bool(
        case.gold_sources
        and not case.gold_substrings
        and any(chunk.source.lower().endswith(src.lower()) for src in case.gold_sources)
    )


def audit_claim_diagnostics(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    case: EvalCase,
    *,
    reference_free: bool = False,
) -> RAGCheckerDiagnostics:
    """Compute RAGChecker-aligned retriever vs. generator claim-level diagnostics."""
    ans_claims = decompose_atomic_claims(answer)
    ref_text = None if reference_free else case.reference_answer
    ref_claims = decompose_atomic_claims(ref_text)

    if not ans_claims and not ref_claims:
        return RAGCheckerDiagnostics(
            retriever_claim_recall=None,
            generator_context_utilization=None,
            generator_self_knowledge_rate=None,
            generator_hallucination_rate=None,
            generator_noise_sensitivity_rate=None,
            overall_claim_precision=None,
            overall_claim_f1=None,
        )

    has_gold = bool(case.gold_chunk_ids or case.gold_substrings or case.gold_sources)
    relevant_chunks = [c for c in retrieved_chunks if _chunk_matches_gold(c, case)] if has_gold else list(retrieved_chunks)
    noisy_chunks = [c for c in retrieved_chunks if c not in relevant_chunks] if has_gold else []

    # 1. Retriever Claim Recall: fraction of reference claims supported by retrieved chunks
    retriever_claim_recall: float | None = None
    if ref_claims:
        supported_ref = sum(
            1
            for rc in ref_claims
            if any(_deterministic_entails(rc, c.text) for c in retrieved_chunks)
        )
        retriever_claim_recall = round(supported_ref / len(ref_claims), 4)

    # 2. Generator Context Utilization: fraction of relevant chunks actually utilized in answer
    context_utilization: float | None = None
    if relevant_chunks and ans_claims:
        used_rel = sum(
            1
            for c in relevant_chunks
            if any(_deterministic_entails(ac, c.text) for ac in ans_claims)
        )
        context_utilization = round(used_rel / len(relevant_chunks), 4)

    # 3. Classify each answer claim
    if not ans_claims:
        return RAGCheckerDiagnostics(
            retriever_claim_recall=retriever_claim_recall,
            generator_context_utilization=0.0 if relevant_chunks else None,
            generator_self_knowledge_rate=None,
            generator_hallucination_rate=None,
            generator_noise_sensitivity_rate=None,
            overall_claim_precision=0.0 if ref_claims else None,
            overall_claim_f1=0.0 if ref_claims else None,
            num_answer_claims=0,
            num_reference_claims=len(ref_claims),
        )

    n_ans = len(ans_claims)
    entailed_by_any_ctx = 0
    entailed_by_noise_only = 0
    correct_claims = 0
    self_knowledge_claims = 0
    hallucinated_claims = 0

    for ac in ans_claims:
        if is_abstention(ac):
            # Clean abstentions are not hallucinations or noise-induced claims
            continue
        in_rel = any(_deterministic_entails(ac, c.text) for c in relevant_chunks)
        in_noise = any(_deterministic_entails(ac, c.text) for c in noisy_chunks)
        in_ctx = in_rel or in_noise
        if in_ctx:
            entailed_by_any_ctx += 1
        if in_noise and not in_rel:
            entailed_by_noise_only += 1

        in_ref = bool(ref_claims) and any(_deterministic_entails(ac, rc) for rc in ref_claims)
        if in_ref:
            correct_claims += 1
            if not in_ctx:
                self_knowledge_claims += 1
        elif not in_ctx:
            hallucinated_claims += 1

    self_knowledge_rate = round(self_knowledge_claims / n_ans, 4) if ref_claims else None
    hallucination_rate = round(hallucinated_claims / n_ans, 4)
    noise_sensitivity_rate = round(entailed_by_noise_only / n_ans, 4) if noisy_chunks else 0.0

    claim_precision: float | None = None
    claim_f1: float | None = None
    if ref_claims:
        claim_precision = round(correct_claims / n_ans, 4)
        # Recall of reference claims actually captured in the answer
        ans_ref_recall = (
            sum(1 for rc in ref_claims if any(_deterministic_entails(rc, ac) for ac in ans_claims))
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
        num_answer_claims=n_ans,
        num_reference_claims=len(ref_claims),
    )
