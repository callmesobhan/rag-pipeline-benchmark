from __future__ import annotations

from rageval.metrics.numeric import audit_numeric_fidelity
from rageval.schemas import RetrievedChunk as C


def _cls(answer: str, chunk: str) -> tuple[int, int, int]:
    r = audit_numeric_fidelity(answer, [C(1, "a", "s.pdf", 1, chunk)])
    return (r.supported_quantities, r.hard_numeric_contradiction_count, r.numeric_unverified_count)


LONG = "after spacer placement at the final scheduled followup visit during routine annual clinical imaging review"


# E2a: a period after a number ends a sentence, so "It" sees only the directly preceding sentence
def test_e2_period_after_number_ends_sentence():
    chunk = "Rectal V70 was 12%. Follow-up was on day 8. It was 4%."
    assert _cls("Rectal V70 was 4%.", chunk) == (0, 0, 1)


# E2b: a long trailing phrase must not drop the inherited organ (cross-sentence)
def test_e2_long_phrase_keeps_cross_sentence_inherited_organ():
    chunk = f"Rectal V70 was 12%. It was 4% {LONG}."
    assert _cls("Rectal V70 was 4%.", chunk) == (1, 0, 0)


# E2b: same defect in the same-sentence inheritance path
def test_e2_long_phrase_keeps_same_sentence_inherited_organ():
    chunk = f"Rectal V70 was 12%; it was 4% {LONG}."
    assert _cls("Rectal V70 was 4%.", chunk) == (1, 0, 0)


# E2b: a long phrase must not hide ambiguity either
def test_e2_long_phrase_keeps_ambiguity():
    chunk = f"Rectal V70 was 12%, bladder V70 was 8%. It was 4% {LONG}."
    assert _cls("Rectal V70 was 4%.", chunk) == (0, 0, 1)


# Guard: decimals are never split
def test_e2_guard_decimals_not_split():
    chunk = "Rectal V70 was 12.5% at baseline. It was 4.5% later."
    assert _cls("Rectal V70 was 4.5%.", chunk) == (1, 0, 0)


# E2c: common abbreviations do not end a sentence (fails today: "et al." splits)
def test_e2_abbreviation_does_not_end_sentence():
    chunk = "Rectal V70 was 12% (Smith et al. 2020). It was 4% after spacer placement."
    assert _cls("Rectal V70 was 4%.", chunk) == (1, 0, 0)


# Guard: an answer with a long clause that names its own organ first is still matched
def test_e2_guard_long_answer_clause_with_own_organ():
    answer = f"Rectal V70, measured {LONG}, was 4%."
    assert _cls(answer, "Rectal V70 was 4%.") == (1, 0, 0)
