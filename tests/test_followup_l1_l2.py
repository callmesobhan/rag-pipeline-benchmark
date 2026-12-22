"""L1-L2: number support without a lexicon entity, nearby rival values, and a reason for every unverified number."""

from __future__ import annotations

import pytest

from rageval.metrics.numeric import audit_numeric_fidelity
from rageval.schemas import RetrievedChunk

SOURCE = (
    "Hydrogel displacement was measured on repeat MRI scans. The average displacement of the gel centre along the "
    "lateral axis was 0.6 mm,\nwhereas the average displacement along the vertical axis was 1.4 mm. "
    "The procedural success rate of gel placement in the multicentre trial was 98.7%. "
    "The mean rectal V70 was 3.3% in the spacer group. The rectal wall was contoured at 95% of its length."
)


def audit(answer: str, source: str = SOURCE):
    return audit_numeric_fidelity(answer, [RetrievedChunk(rank=1, chunk_id="c1", text=source, source="s.pdf", page=1)])


def counts(answer: str) -> tuple[int, int, int]:
    r = audit(answer)
    return r.supported_quantities, r.hard_numeric_contradiction_count, r.numeric_unverified_count


@pytest.mark.parametrize(
    "answer",
    [
        "The procedural success rate of gel placement in the trial was 98.7%.",
        "The average displacement of the gel along the lateral axis was 0.6 mm.",
        "The average displacement of the gel along the vertical axis was 1.4 mm.",
    ],
)
def test_l1_number_without_known_entity_is_supported(answer: str) -> None:
    assert counts(answer) == (1, 0, 0)


@pytest.mark.parametrize(
    "answer",
    [
        "The average displacement of the gel along the lateral axis was 1.4 mm.",
        "The procedural success rate of gel placement in the trial was 95%.",
        "The procedural success rate of gel placement in the trial was 97.1%.",
        "The number was 98.7%.",
        "Annual revenue growth of the listed company reached 98.7%.",
    ],
)
def test_l1_wrong_value_or_wording_is_not_supported(answer: str) -> None:
    assert counts(answer)[0] == 0


def test_l1_same_organ_is_not_enough() -> None:
    assert counts("The mean rectal V70 was 3.3% in the spacer group.") == (1, 0, 0)
    assert counts("The mean rectal V70 was 95% in the spacer group.")[0] == 0


def test_l1_opposite_limit_is_not_supported() -> None:
    source = "The interval between gel insertion and planning scan stayed under 5 mm in every reviewed case."
    assert audit("The interval between gel insertion and planning scan stayed above 5 mm.", source).supported_quantities == 0


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("The number was 98.7%.", "value_found_context_differs"),
        ("The procedural success rate of gel placement was 41.2%.", "value_not_found"),
    ],
)
def test_l2_every_unverified_number_has_a_reason(answer: str, reason: str) -> None:
    assert [u["reason"] for u in audit(answer).unsupported] == [reason]


@pytest.mark.parametrize(
    "source",
    [
        "The average lateral gel displacement was not reported. The incision length was 5 mm.",
        "The average lateral gel displacement was not 5 mm.",
        "The average lateral gel displacement was never as high as 5 mm.",
        "It was 5 mm, an average lateral gel displacement on repeat scans.",
        "The average lateral gel displacement was studied in the bladder and rectum. It was 5 mm.",
    ],
)
def test_l1_neighbouring_negated_or_ambiguous_evidence_is_not_support(source: str) -> None:
    assert audit("The average lateral gel displacement was 5 mm.", source).supported_quantities == 0


def test_l1_uncited_value_does_not_overrule_the_cited_one() -> None:
    chunks = [
        RetrievedChunk(rank=1, chunk_id="c1", text="In the spacer group the rectal V70 measured 4%.", source="s", page=1),
        RetrievedChunk(rank=2, chunk_id="c2", text="Rectal V70 in the spacer group was 8%.", source="s", page=2),
    ]
    r = audit_numeric_fidelity("Rectal V70 in the spacer group was 4%.", chunks, citations_used=[1])
    assert r.supported_quantities == 1


def test_l1_other_study_arm_does_not_compete() -> None:
    source = "In the spacer group, lateral displacement on repeat scans measured 4 mm. Lateral displacement on repeat scans in the control group was 8 mm."
    assert audit("Lateral displacement on repeat scans in the spacer group was 4 mm.", source).supported_quantities == 1


def test_l2_same_value_for_another_organ_has_the_context_reason() -> None:
    r = audit("Rectal V70 was 4%.", "Bladder V70 was 4%.")
    assert [u["reason"] for u in r.unsupported] == ["value_found_context_differs"]


def test_l1_rejected_value_does_not_compete() -> None:
    assert audit("Rectal V70 was 4% at follow-up.", "Rectal V70 was not 8% at follow-up; it was 4%.").supported_quantities == 1
