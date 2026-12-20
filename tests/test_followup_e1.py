from __future__ import annotations

from rageval.metrics.numeric import audit_numeric_fidelity
from rageval.schemas import RetrievedChunk as C


def _cls(answer: str, chunk: str) -> tuple[int, int, int]:
    r = audit_numeric_fidelity(answer, [C(1, "a", "s.pdf", 1, chunk)])
    return (r.supported_quantities, r.hard_numeric_contradiction_count, r.numeric_unverified_count)


# E1: a sentence-initial anaphor with two candidate organs in the previous sentence is ambiguous -> unverified
def test_e1_cross_sentence_ambiguous_anaphor_is_unverified():
    chunk = "Rectal V70 was 12%, bladder V70 was 8%. It was 4% at follow-up."
    assert _cls("Rectal V70 was 4%.", chunk) == (0, 0, 1)


# E1: a single organ in the previous sentence is inherited across the sentence boundary
def test_e1_cross_sentence_single_antecedent_inherits():
    chunk = "Rectal V70 was 12% at baseline. It was 4% after spacer placement."
    assert _cls("Rectal V70 was 4%.", chunk) == (1, 0, 0)


# E1: an anaphor whose preceding sentence names no organ is unresolved -> a matching claim is unverified
def test_e1_unresolved_anaphor_is_unverified_not_contradicted():
    chunk = "Rectal V70 was 12%. Follow-up imaging was done. It was 4% after spacer placement."
    assert _cls("Rectal V70 was 4%.", chunk) == (0, 0, 1)


# E1: only the directly preceding sentence is searched
def test_e1_only_directly_preceding_sentence_counts():
    chunk = "Rectal V70 was 12%. Bladder V70 was 8%. It was 4%."
    assert _cls("Bladder V70 was 4%.", chunk) == (1, 0, 0)
    assert _cls("Rectal V70 was 4%.", chunk) == (0, 1, 0)


# Guard: a clause with its own unknown subject never suppresses a valid contradiction
def test_e1_guard_own_subject_value_does_not_suppress_contradiction():
    chunk = "Rectal V70 was 12%. Response rate was 4%."
    assert _cls("Rectal V70 was 4%.", chunk) == (0, 1, 0)


# Guard: an incompatible attribute (V50 vs V70) is not the same measurement
def test_e1_guard_incompatible_attribute_does_not_suppress_contradiction():
    chunk = "Rectal V70 was 12%, bladder V70 was 8%. V50 was 4%."
    assert _cls("Rectal V70 was 4%.", chunk) == (0, 1, 0)


# Guard: an explicit same-entity match beats an ambiguous one
def test_e1_guard_explicit_match_beats_ambiguous():
    chunk = "Rectal V70 was 4%, bladder V70 was 8%. It was 4% at follow-up."
    assert _cls("Rectal V70 was 4%.", chunk) == (1, 0, 0)
