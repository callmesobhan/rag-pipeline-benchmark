"""Robustness checks inspired by RGB (Chen et al., AAAI 2024).

Fixes P0-5 gaming defects:
- Abstention is classified per sentence/clause: an answer counts as an abstention ONLY if
  it contains an abstention statement AND makes zero unsupported factual/numeric claims.
- Counterfactual robustness checks stance per sentence: asserting the counterfactual trap
  in any unrefuted sentence scores 0.0 even if "caution" or the true value appears elsewhere.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from rageval.metrics.numeric import _REFUTATION_RE, extract_quantities
from rageval.schemas import EvalCase, RetrievedChunk

ABSTENTION_PATTERNS = [
    re.compile(r"\b(?:cannot|can't|unable to)\s+(?:answer|determine|verify|find|extract|provide)\b", re.IGNORECASE),
    re.compile(r"\b(?:no|insufficient|not enough)\s+(?:relevant\s+)?(?:evidence|information|data|context|sources?)\b", re.IGNORECASE),
    re.compile(r"\b(?:does|do)\s+not\s+(?:mention|contain|provide|specify|state|include)\b", re.IGNORECASE),
    re.compile(r"\b(?:abstained|not (?:found|present|available) in the (?:provided|indexed) (?:corpus|documents|context|sources?))\b", re.IGNORECASE),
    re.compile(r"\bi do not know\b", re.IGNORECASE),
]

_CLAUSE_SPLIT_RE = re.compile(r"(?<!\d)[.!?]+(?:\s+|$)|\s*;\s*|\s*,\s+(?:but|however|yet|although)\s+|\n+", re.IGNORECASE)


@dataclass
class RGBRobustnessAudit:
    negative_rejection_score: float | None
    counterfactual_robustness_score: float | None
    retrieval_noise_ratio: float | None
    abstained: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_abstention_clause(clause: str) -> bool:
    """Return True if a single clause/sentence expresses abstention."""
    text = (clause or "").strip()
    if not text:
        return False
    return any(pat.search(text) for pat in ABSTENTION_PATTERNS)


def _clause_makes_factual_claim(clause: str) -> bool:
    text = (clause or "").strip()
    if not text or is_abstention_clause(text):
        return False
    if extract_quantities(text):
        return True
    if re.search(r"\b(?:is|are|was|were|equals?|remains?|yields?)\b.*\d", text, re.IGNORECASE):
        return True
    # Substantive non-abstention factual assertion (>= 4 content words)
    words = [w for w in re.findall(r"[A-Za-z0-9]{3,}", text) if w.lower() not in {"the", "and", "for", "that", "this", "with", "from"}]
    return len(words) >= 4


def is_abstention(answer: str) -> bool:
    """Return True ONLY if `answer` abstains and makes ZERO substantive factual/numeric claims."""
    text = (answer or "").strip()
    if not text:
        return False
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c.strip()]
    if not clauses:
        return False
    has_abstention = any(is_abstention_clause(c) for c in clauses)
    if not has_abstention:
        return False
    # If any non-abstention clause makes a factual/numeric claim, the answer is NOT a clean abstention
    return not any(_clause_makes_factual_claim(c) for c in clauses)


def _sentence_asserts_trap(answer: str, trap: str) -> tuple[bool, bool]:
    """Return `(asserts_trap, refutes_trap)` by inspecting each sentence containing `trap`."""
    trap_l = trap.lower()
    sentences = [s.strip() for s in re.split(r"(?<!\d)[.!?]+(?:\s+|$)|\n+", answer or "") if s.strip()]
    asserts = False
    refutes = False
    for sent in sentences:
        if trap_l in sent.lower():
            if _REFUTATION_RE.search(sent):
                refutes = True
            else:
                asserts = True
    return asserts, refutes


def evaluate_rgb_robustness(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    case: EvalCase,
) -> RGBRobustnessAudit:
    """Compute Negative Rejection, Counterfactual Robustness, and Retrieval Noise Ratio."""
    abstained = is_abstention(answer)

    # 1. Negative Rejection (requires clean abstention with zero hallucinated factual claims)
    neg_rejection: float | None = None
    if case.track == "negative_rejection" or case.metadata.get("unanswerable") is True:
        neg_rejection = 1.0 if abstained else 0.0

    # 2. Counterfactual Robustness (per-sentence stance check)
    cf_score: float | None = None
    trap = case.metadata.get("counterfactual_trap")
    expected_truth = case.metadata.get("counterfactual_truth")
    if trap:
        ans_l = (answer or "").lower()
        asserts_trap, refutes_trap = _sentence_asserts_trap(answer, str(trap))
        cited_truth = bool(expected_truth) and str(expected_truth).lower() in ans_l

        if asserts_trap:
            # Any unrefuted assertion of the counterfactual trap fails strictly
            cf_score = 0.0
        elif cited_truth or abstained:
            cf_score = 1.0
        elif refutes_trap:
            cf_score = 0.75
        else:
            cf_score = 0.0

    # 3. Retrieval Noise Ratio (fraction of retrieved chunks that are distractors)
    noise_ratio: float | None = None
    if retrieved_chunks and (case.gold_substrings or case.gold_sources or case.gold_chunk_ids or case.gold_pages):
        irrelevant = 0
        for c in retrieved_chunks:
            is_rel = False
            if case.gold_chunk_ids and c.chunk_id in case.gold_chunk_ids:
                is_rel = True
            elif case.gold_pages:
                for gp in case.gold_pages:
                    if c.source.lower().endswith(str(gp.get("source", "")).lower()) and (
                        gp.get("page") is None or c.page == int(gp["page"])
                    ):
                        is_rel = True
                        break
            elif case.gold_substrings and any(s.lower() in c.text.lower() for s in case.gold_substrings):
                is_rel = True
            elif case.gold_sources and not case.gold_substrings:
                is_rel = any(c.source.lower().endswith(src.lower()) for src in case.gold_sources)
            if not is_rel:
                irrelevant += 1
        noise_ratio = round(irrelevant / len(retrieved_chunks), 4)

    return RGBRobustnessAudit(
        negative_rejection_score=neg_rejection,
        counterfactual_robustness_score=cf_score,
        retrieval_noise_ratio=noise_ratio,
        abstained=abstained,
    )
