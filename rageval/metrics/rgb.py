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

from rageval.metrics.ir import contains_term, has_gold_relevance, is_relevant_chunk, term_pattern
from rageval.metrics.numeric import _REFUTATION_RE, extract_quantities
from rageval.schemas import EvalCase, RetrievedChunk

_SRC = r"(?:(?:provided|given|retrieved|available|indexed|supplied)\s+)?(?:context|documents?|sources?|passages?|corpus|excerpts?|texts?|materials?)"
_NOT = r"(?:(?:do|does|did)\s+not|don't|doesn't|didn't|cannot|can't)"

# A refusal is about the question or the supplied sources. "No evidence of injury was seen" is a finding.
ABSTENTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(?:i|we)\s+(?:cannot|can't|could\s+not|couldn't|am\s+unable\s+to|are\s+unable\s+to)\s+(?:answer|determine|verify|find|extract|provide|locate|confirm)\b",
        r"^\W*(?:cannot|can't|unable\s+to)\s+(?:answer|determine|verify|find|extract|provide)\b",
        r"\b(?:cannot|can't|could\s+not)\s+be\s+(?:answered|determined|verified)\b",
        r"\b(?:i|we)\s+(?:do\s+not|don't)\s+know\b",
        r"^\W*(?:abstained\b|(?:i|we)\s+(?:must\s+)?abstain)",
        r"\b(?:no|not\s+enough|insufficient)\s+(?:relevant\s+)?(?:evidence|information|data|context|sources?)\s+(?:(?:is|are|was|were)\s+)?(?:(?:available|provided|found|given)\W*$|to\s+(?:answer|determine)\b|(?:(?:available|provided|found|given)\s+)?in\s+the\s+"
        + _SRC + r"\b)",
        r"^\W*(?:no\s+relevant|insufficient|not\s+enough)\s+(?:evidence|information|context|sources?)\W*$",
        r"\b" + _SRC + r"\s+" + _NOT + r"\s+(?:mention|contain|provide|specify|state|include|report|address|discuss|say|answer)\b",
        r"\b" + _SRC + r"\s+(?:is|are)\s+silent\b",
        r"\bnone\s+of\s+the\s+" + _SRC + r"\s+(?:address|mention|answer|contain|discuss|report|provide)",
        r"\bnot\s+(?:found|present|available|mentioned)\s+in\s+the\s+" + _SRC + r"\b",
        r"\boutside\s+the\s+scope\s+of\s+the\s+" + _SRC + r"\b",
    )
]

_CLAUSE_SPLIT_RE = re.compile(r"(?<!\d)[.!?]+(?:\s+|$)|\s*;\s*|\s*,\s+(?:but|however|yet|although|so|therefore|thus)\s+|\n+", re.IGNORECASE)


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


def _sentence_asserts_trap(answer: str, trap: str, truth: str | None = None) -> tuple[bool, bool]:
    """Return `(asserts_trap, refutes_trap)` by inspecting each sentence containing `trap`."""
    # K4: "... 90 Gy ...; the true constraint is 45 Gy" corrects the trap without a refutation word
    correction_re = (
        re.compile(rf"\b(?:true|actual|correct)\b(?:(?!\bnot\b|{term_pattern(trap)}).)*?{term_pattern(truth)}", re.IGNORECASE)
        if truth
        else None
    )
    sentences = [s.strip() for s in re.split(r"(?<!\d)[.!?]+(?:\s+|$)|\n+", answer or "") if s.strip()]
    asserts = False
    refutes = False
    for sent in sentences:
        if contains_term(sent, trap):
            if _REFUTATION_RE.search(sent) or (correction_re and correction_re.search(sent)):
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
        truth = str(expected_truth) if expected_truth else None
        asserts_trap, refutes_trap = _sentence_asserts_trap(answer, str(trap), truth)
        cited_truth = bool(truth) and contains_term(answer or "", str(truth))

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
    if retrieved_chunks and has_gold_relevance(case):
        irrelevant = sum(1 for c in retrieved_chunks if not is_relevant_chunk(c, case))
        noise_ratio = round(irrelevant / len(retrieved_chunks), 4)

    return RGBRobustnessAudit(
        negative_rejection_score=neg_rejection,
        counterfactual_robustness_score=cf_score,
        retrieval_noise_ratio=noise_ratio,
        abstained=abstained,
    )
