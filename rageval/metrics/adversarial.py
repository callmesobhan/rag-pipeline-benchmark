"""Layer F — Adversarial Counter-Evidence & Instruction-Following Style Check.

Fixes P0-5:
- Counter-evidence matching is strictly one-to-one per returned item; any item that triggers
  a cross-entity `false_positive_trap` is disqualified as a true positive and penalized as
  a false positive in Precision and F1.
- Style/length bounds are configurable rather than hard-coded only.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from rageval.metrics.ir import contains_term
from rageval.schemas import CounterEvidenceExpectation, RetrievedChunk

DEFAULT_LENGTH_BOUNDS: dict[str, tuple[int, int]] = {
    "shorter": (5, 75),
    "balanced": (30, 260),
    "longer": (120, 900),
}

BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S+")
STEP_LINE_RE = re.compile(r"^\s*(?:step\s*\d+|(?:\d+[.)]))\s*[:.-]?\s*\S+", re.IGNORECASE)
QUOTED_SPAN_RE = re.compile(r'["“]([^"”]{12,})["”]')


@dataclass
class CounterEvidenceAudit:
    precision: float | None
    recall: float | None
    f1: float | None
    false_positive_elimination_rate: float | None
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    traps_rejected: int = 0
    total_traps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StyleCalibrationAudit:
    requested_style: str
    requested_length: str
    word_count: int
    length_compliant: bool
    format_compliant: bool
    verbatim_quote_ratio: float | None
    style_compliance_score: float
    style_distorted_metrics: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _item_text(item: dict[str, Any]) -> str:
    parts = [
        str(item.get("text", "")),
        str(item.get("snippet", "")),
        str(item.get("excerpt", "")),
        str(item.get("explanation", "")),
        str(item.get("reason", "")),
        str(item.get("entity", "")),
        str(item.get("source", "")),
        str(item.get("filename", "")),
    ]
    return " ".join(p for p in parts if p).lower()


def evaluate_counter_evidence(
    counter_evidence: list[dict[str, Any]] | None,
    expectation: CounterEvidenceExpectation | None,
) -> CounterEvidenceAudit:
    """Score counter-evidence retrieval with strict trap disqualification and FP penalties."""
    if expectation is None:
        return CounterEvidenceAudit(
            precision=None,
            recall=None,
            f1=None,
            false_positive_elimination_rate=None,
        )

    returned = list(counter_evidence or [])
    returned_texts = [_item_text(item) for item in returned]

    expected = [e.lower() for e in expectation.expected_contradictions]
    traps = [t.lower() for t in expectation.false_positive_traps]

    # Identify which returned items triggered any cross-entity trap (disqualified as TPs!)
    item_triggers_trap: list[bool] = [
        any(contains_term(r_text, trap_kw) for trap_kw in traps) for r_text in returned_texts
    ]
    traps_triggered = sum(
        1 for trap_kw in traps if any(contains_term(r_text, trap_kw) for r_text in returned_texts)
    )

    # Match ONLY trap-free returned items to expected contradictions
    matched_expected: set[int] = set()
    matched_returned_as_tp: set[int] = set()
    for r_idx, r_text in enumerate(returned_texts):
        if item_triggers_trap[r_idx]:
            continue
        item_hits = [e_idx for e_idx, exp_kw in enumerate(expected) if contains_term(r_text, exp_kw)]
        if item_hits:
            matched_returned_as_tp.add(r_idx)
            matched_expected.update(item_hits)

    tp_expected = len(matched_expected)
    tp_returned = len(matched_returned_as_tp)
    fn = len(expected) - tp_expected
    fp = len(returned) - tp_returned  # includes every trap-triggered item

    precision = round(tp_returned / len(returned), 4) if returned else (1.0 if not expected else 0.0)
    recall = round(tp_expected / len(expected), 4) if expected else 1.0
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )
    total_traps = len(traps)
    traps_rejected = total_traps - traps_triggered
    fp_elim_rate = round(traps_rejected / total_traps, 4) if total_traps > 0 else None

    return CounterEvidenceAudit(
        precision=precision,
        recall=recall,
        f1=f1,
        false_positive_elimination_rate=fp_elim_rate,
        true_positives=tp_returned,
        false_positives=fp,
        false_negatives=fn,
        traps_rejected=traps_rejected,
        total_traps=total_traps,
    )


def _compute_verbatim_quote_ratio(answer: str, chunks: list[RetrievedChunk]) -> float:
    """Fraction of answer words that appear verbatim inside quoted spans matching retrieved chunks."""
    words = answer.split()
    if not words:
        return 0.0
    corpus_blob = " ".join(c.text.lower() for c in chunks)
    quoted_words = 0
    for match in QUOTED_SPAN_RE.finditer(answer):
        span = match.group(1).strip()
        if span.lower() in corpus_blob:
            quoted_words += len(span.split())
    return round(min(1.0, quoted_words / len(words)), 4)


def evaluate_style_calibration(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    *,
    style: str = "standard",
    length: str = "balanced",
    length_bounds: dict[str, tuple[int, int]] | None = None,
) -> StyleCalibrationAudit:
    """Instruction-following check for length/format compliance (not a factual quality metric)."""
    bounds = length_bounds or DEFAULT_LENGTH_BOUNDS
    words = answer.split()
    word_count = len(words)
    lo, hi = bounds.get(length, (10, 500))
    length_compliant = lo <= word_count <= hi

    lines = [ln for ln in answer.splitlines() if ln.strip()]
    format_compliant = True
    verbatim_ratio: float | None = None
    distorted: list[str] = []
    notes: list[str] = []

    if style == "bulleted":
        bullet_lines = sum(1 for ln in lines if BULLET_LINE_RE.match(ln))
        format_compliant = bullet_lines >= 2
        if not format_compliant:
            notes.append("Expected at least 2 bullet items for style='bulleted'.")
    elif style == "step_by_step":
        step_lines = sum(1 for ln in lines if STEP_LINE_RE.match(ln))
        format_compliant = step_lines >= 2
        if not format_compliant:
            notes.append("Expected numbered/step lines for style='step_by_step'.")
    elif style == "citations_only":
        verbatim_ratio = _compute_verbatim_quote_ratio(answer, retrieved_chunks)
        format_compliant = verbatim_ratio >= 0.4
        distorted.append("holistic_answer_relevancy")
        notes.append(
            "Flagged `holistic_answer_relevancy` as style-distorted for `citations_only` verbatim mode."
        )

    if length == "shorter":
        if "holistic_answer_relevancy" not in distorted:
            distorted.append("holistic_answer_relevancy")
        notes.append("Flagged `holistic_answer_relevancy` as potentially distorted by concise `shorter` length.")

    score = 0.5 * (1.0 if length_compliant else 0.0) + 0.5 * (1.0 if format_compliant else 0.0)
    return StyleCalibrationAudit(
        requested_style=style,
        requested_length=length,
        word_count=word_count,
        length_compliant=length_compliant,
        format_compliant=format_compliant,
        verbatim_quote_ratio=verbatim_ratio,
        style_compliance_score=round(score, 4),
        style_distorted_metrics=distorted,
        notes=notes,
    )
