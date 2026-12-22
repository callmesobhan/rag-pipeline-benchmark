"""K1-K4: study-group binding, statistics floor, claim diagnostics, whole-term matching."""

from __future__ import annotations

import pytest

from rageval.metrics.adversarial import evaluate_counter_evidence
from rageval.metrics.citations import audit_citations
from rageval.metrics.entailment import LexicalOverlapProxyBackend
from rageval.metrics.ir import compute_ir_metrics
from rageval.metrics.numeric import audit_numeric_fidelity, evaluate_gold_facts, extract_quantities
from rageval.metrics.ragchecker import audit_claim_diagnostics
from rageval.metrics.rgb import evaluate_rgb_robustness
from rageval.schemas import (
    CounterEvidenceExpectation,
    EvalCase,
    EvalRecord,
    GoldFact,
    RetrievedChunk,
)
from rageval.stats import compare_two_pipelines, paired_cohens_dz, wilcoxon_signed_rank_pvalue

# Invented numbers, for testing only.
SOURCE = (
    "In the spacer group the mean rectal V70 was 3.3%, while in the control group the mean rectal V70 was 12.4%. "
    "Late rectal toxicity was 2.0% in the spacer arm and 9.2% in the control arm. "
    "Mean prostate-rectum separation was 12.6 mm."
)
KIDNEY = "The mean kidney dose should remain below 18 Gy. The spinal cord Dmax constraint is 45 Gy."


def _chunk(text: str, rank: int = 1, source: str = "s.pdf", page: int | None = 1) -> RetrievedChunk:
    return RetrievedChunk(rank=rank, chunk_id=f"c{rank}", source=source, page=page, text=text)


def _case(**kw) -> EvalCase:
    return EvalCase(**{"case_id": "x", "question": "q", **kw})


def _verdict(claim: str, premise: str = SOURCE) -> bool | None:
    return LexicalOverlapProxyBackend().entails(claim, premise)


# --- K1: study groups, entities, direction -------------------------------------------------


@pytest.mark.parametrize(
    "claim",
    [
        "The mean rectal V70 was 12.4% in the spacer group.",
        "The mean rectal V70 was 3.3% in the control group.",
        "Late rectal toxicity was 9.2% in the spacer arm.",
        "Late rectal toxicity was 9.2% in patients with a hydrogel spacer.",
        "Late rectal toxicity was 2.0% without spacer.",
        "Late rectal toxicity was 9.2% in the spacer arm and 2.0% in the control arm.",
        "The mean rectal V70 was higher in the spacer group than in the control group.",
        "Compared with controls, the mean rectal V70 was increased in the spacer group.",
    ],
)
def test_k1_swapped_group_or_reversed_direction_is_rejected(claim):
    assert _verdict(claim) is False


@pytest.mark.parametrize(
    "claim",
    [
        "The mean rectal V70 was 3.3% in the spacer group.",
        "Late rectal toxicity was 9.2% in the control arm.",
        "Late rectal toxicity was 9.2% without spacer.",
        "Late rectal toxicity was 2.0% in the spacer arm and 9.2% in the control arm.",
        "Late rectal toxicity was 2.0% versus 9.2% in the spacer and control groups, respectively.",
        "The mean rectal V70 was lower in the spacer group than in the control group.",
        "The mean rectal V70 was higher in the control group than in the spacer group.",
        "Compared with controls, the mean rectal V70 was reduced in the spacer group.",
        "Mean prostate-rectum separation was 12.6 mm.",
    ],
)
def test_k1_true_claims_still_pass(claim):
    assert _verdict(claim) is True


def test_k1_stated_direction_without_numbers():
    src = "Rectal toxicity was significantly lower in the spacer group than in the control group."
    assert _verdict("Rectal toxicity was lower in the spacer group.", src) is True
    assert _verdict("Rectal toxicity was higher in the spacer group.", src) is False
    assert _verdict("Rectal toxicity was higher in the control group.", src) is True


def test_k1_direction_is_read_for_the_same_outcome():
    src = "Toxicity was higher but V70 was lower in the spacer group."
    assert _verdict("V70 was higher in the spacer group.", src) is False
    assert _verdict("V70 was lower in the spacer group.", src) is True
    assert _verdict(src, src) is True
    assert _verdict("Toxicity was lower but V70 was higher in the spacer group.", src) is False
    assert _verdict("V70 was higher in the spacer group.", "Toxicity was higher in the spacer group.") is None
    assert _verdict("V70 was higher in the spacer group.", "V70 was higher than in the spacer group.") is False


def test_k1_direction_not_stated_in_source_is_unverified():
    assert _verdict("Rectal toxicity increased in the cohort.", "Rectal toxicity in the cohort was assessed yearly.") is None


def test_k1_number_of_another_entity_is_unverified_and_opposite_limit_is_rejected():
    assert _verdict("The mean kidney dose constraint is 45 Gy.", KIDNEY) is None
    assert _verdict("The mean kidney dose should remain above 18 Gy.", KIDNEY) is False
    assert _verdict("The mean kidney dose should remain below 18 Gy.", KIDNEY) is True


def test_k1_custom_entity_lexicon_reaches_the_proxy():
    lex = {"acme": {"acme"}, "globex": {"globex"}}
    src = "Acme staff share was 30%. Globex staff share was 40%."
    backend = LexicalOverlapProxyBackend(entity_lexicon=lex)
    assert backend.entails("Acme staff share was 30%.", src) is True
    assert backend.entails("Acme staff share was 40%.", src) is None
    assert backend.config()["entity_lexicon_sha256"] != LexicalOverlapProxyBackend().config()["entity_lexicon_sha256"]


def test_k1_ambiguous_wording_stays_unbound():
    for text in (
        "Tumour control was 95% at five years.",
        "The hydrogel controls the rectal dose, and V70 was 3.3%.",
        "In the spacer group V70 was 3.3% versus 12.4%.",
        "Compared with controls, V70 in the spacer group was 3.3% rather than 12.4%.",
    ):
        assert {q.study_group for q in extract_quantities(text)} == {None}, text


def test_k1_swap_is_caught_in_citation_numeric_and_gold_fact_metrics():
    chunk = _chunk(SOURCE)
    good = "The mean rectal V70 was 3.3% in the spacer group [1]."
    bad = "The mean rectal V70 was 12.4% in the spacer group [1]."
    assert audit_citations(good, [chunk]).targeted_entailment_rate == 1.0
    assert audit_citations(bad, [chunk]).targeted_entailment_rate == 0.0
    assert audit_numeric_fidelity(good, [chunk]).numeric_fidelity_rate == 1.0
    assert audit_numeric_fidelity(bad, [chunk]).hard_numeric_contradiction_count == 1
    facts = [
        GoldFact(entity="rectum, spacer group", attribute="V70", value=3.3, unit="%"),
        GoldFact(entity="rectum, control group", attribute="V70", value=12.4, unit="%"),
    ]
    both = "In the spacer group rectal V70 was 3.3%; in the control group rectal V70 was 12.4%."
    swapped = "In the spacer group rectal V70 was 12.4%; in the control group rectal V70 was 3.3%."
    assert evaluate_gold_facts(both, facts)[0] == 1.0
    assert evaluate_gold_facts(swapped, facts)[0] == 0.0


# --- K2: statistics -------------------------------------------------------------------------


def _records(rows: list[dict[str, float]]) -> list[EvalRecord]:
    out = []
    for i, metrics in enumerate(rows):
        rec = EvalRecord.__new__(EvalRecord)
        rec.case_id, rec.metrics, rec.status = f"c{i:03d}", metrics, "ok"
        out.append(rec)
    return out


def _compare(a: list[dict[str, float]], b: list[dict[str, float]]):
    return {c.metric: c for c in compare_two_pipelines("a", _records(a), "b", _records(b))}


def test_k2_floor_uses_pairs_that_differ():
    a = [{"m": 0.0}] * 10
    comp = _compare(a, [{"m": 1.0 if i < 3 else 0.0} for i in range(10)])["m"]
    assert comp.permutation_p_value == comp.min_attainable_p == 0.25
    assert comp.underpowered_at_05
    big = _compare([{"m": 0.0}] * 60, [{"m": 1.0 if i < 3 else 0.0} for i in range(60)])["m"]
    assert big.min_attainable_p == 0.25 and big.permutation_p_value == 0.25


def test_k2_underpowered_considers_holm():
    names = [f"m{k}" for k in range(32)]
    comps = _compare([dict.fromkeys(names, 0.0)] * 10, [dict.fromkeys(names, 1.0)] * 10)
    assert all(c.underpowered_at_05 and not c.significant_at_05 for c in comps.values())


def test_k2_verdicts_use_unrounded_p_values():
    names = [f"m{k}" for k in range(25)]
    comps = _compare([dict.fromkeys(names, 0.0)] * 10, [dict.fromkeys(names, 1.0)] * 10)
    for c in comps.values():  # 25 * 2 / 2**10 = 0.0488; rounding p first would give 0.05
        assert c.holm_adjusted_p_value == 0.0488 and c.significant_at_05 and not c.underpowered_at_05


def test_k2_constant_metrics_leave_the_holm_family():
    a = [{"real": 0.0, **{f"const{k}": 1.0 for k in range(31)}}] * 10
    b = [{"real": 1.0, **{f"const{k}": 1.0 for k in range(31)}}] * 10
    comps = _compare(a, b)
    assert comps["real"].holm_family_size == 1
    assert comps["real"].holm_adjusted_p_value == comps["real"].permutation_p_value
    assert comps["real"].significant_at_05 and not comps["real"].underpowered_at_05
    assert comps["const0"].holm_adjusted_p_value is None and not comps["const0"].significant_at_05


def test_k2_effect_size_and_wilcoxon_edges():
    assert paired_cohens_dz([0, 0, 0], [1, 1, 1]) is None
    assert paired_cohens_dz([1, 1, 1], [1, 1, 1]) == 0.0
    assert wilcoxon_signed_rank_pvalue([0] * 10, [1, 1, 1] + [0] * 7) is None


# --- K3: claim diagnostics -------------------------------------------------------------------


def test_k3_abstentions_leave_the_denominator():
    ref = "The spinal cord limit is 45 Gy."
    d = audit_claim_diagnostics(f"I cannot answer the second part. {ref}", [_chunk(ref)], _case(reference_answer=ref))
    assert d.num_answer_claims == 1 and d.overall_claim_precision == 1.0


def test_k3_uses_gold_pages_like_the_ir_metrics():
    case = _case(gold_pages=[{"source": "a.md", "page": 1}])
    d = audit_claim_diagnostics("Bananas are yellow tropical fruit.", [_chunk("Bananas are yellow tropical fruit.", source="z.md")], case)
    assert d.generator_noise_sensitivity_rate == 1.0


def test_k3_unverified_claims_are_not_hallucinations():
    d = audit_claim_diagnostics("The mean kidney dose constraint is 45 Gy.", [_chunk(KIDNEY)], _case())
    assert d.num_unverified_claims == 1 and d.generator_hallucination_rate is None


# --- K4: whole-term matching -----------------------------------------------------------------


def test_k4_terms_do_not_match_inside_other_words_or_numbers():
    case = _case(gold_substrings=["BED"])
    assert compute_ir_metrics([_chunk("An embedding-based index.")], case)["recall_at_1"] == 0.0
    assert compute_ir_metrics([_chunk("The BED was 151 Gy.")], case)["recall_at_1"] == 1.0

    cf = _case(metadata={"counterfactual_trap": "90 Gy", "counterfactual_truth": "45 Gy"})

    def score(answer: str) -> float | None:
        return evaluate_rgb_robustness(answer, [], cf).counterfactual_robustness_score

    assert score("The constraint is 145 Gy.") == 0.0
    assert score("The colleague's 90 Gy figure; the true constraint is 45 Gy.") == 1.0
    assert score("90 Gy was reported; the true constraint is 145 Gy.") == 0.0
    assert score("90 Gy is the true constraint, not 45 Gy.") == 0.0
    assert score("The constraint is 90 Gy.") == 0.0

    exp = CounterEvidenceExpectation(expected_contradictions=["18 Gy"], false_positive_traps=["45 Gy"])
    assert evaluate_counter_evidence([{"text": "Cap of 18 Gy; another regimen used 145 Gy."}], exp).f1 == 1.0
