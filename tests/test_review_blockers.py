from __future__ import annotations

import random
from pathlib import Path

import pytest

from rageval.adapters import GenericCallableAdapter
from rageval.adapters.mock import MockRAGAdapter
from rageval.metrics.citations import audit_citations
from rageval.metrics.entailment import LexicalOverlapProxyBackend
from rageval.metrics.ingestion import audit_corpus, compute_per_question_effective_recall
from rageval.metrics.numeric import audit_numeric_fidelity, evaluate_gold_facts
from rageval.metrics.registry import METRIC_REGISTRY, metric_applies
from rageval.runner import BenchmarkRunner
from rageval.schemas import EvalCase, GoldFact, PageDiagnostic
from rageval.schemas import RetrievedChunk as C
from rageval.stats import ppi_calibrated_ci


# B1: negation elsewhere in the chunk must not block a positive, supported claim
def test_b1_negation_in_unrelated_clause_does_not_block_support():
    ch = [C(1, "a", "s.pdf", 1, "Spacer placement reduced rectal V70 from 12% to 4%; no grade 3 toxicity occurred.")]
    assert audit_citations("Spacer placement reduced rectal V70 from 12% to 4% [1].", ch).targeted_entailment_rate == 1.0


def test_b1_negated_claim_still_rejected():
    ch = [C(1, "a", "s.pdf", 1, "Spacer placement reduced rectal V70 from 12% to 4%.")]
    assert audit_citations("Spacer placement did not reduce rectal V70 from 12% to 4% [1].", ch).targeted_entailment_rate == 0.0


# B2: wrong organ outside the old lexicon, and intervention words are not organs
def test_b2_entity_swap_is_not_supported():
    ch = [C(1, "a", "s.pdf", 1, "Bladder V70 was 25% in the spacer arm.")]
    r = audit_numeric_fidelity("Urethra V70 was 25%.", ch)
    assert r.supported_quantities == 0


def test_b2_unknown_entity_is_unverified_not_supported():
    ch = [C(1, "a", "s.pdf", 1, "The widget score was 25% at baseline.")]
    r = audit_numeric_fidelity("The gizmo score was 25%.", ch)
    assert r.supported_quantities == 0 and r.numeric_unverified_count >= 1


def test_b2_bladder_value_not_credited_to_rectal_fact():
    f = [GoldFact(entity="rectum", attribute="V70", value=4, unit="%")]
    recall, _, _ = evaluate_gold_facts("With the hydrogel spacer, bladder V70 was 4%.", f)
    assert recall == 0.0


# B3: precision ignores unrelated numbers; comparators must agree
def test_b3_unrelated_number_does_not_lower_precision():
    f = [GoldFact(entity="rectum", attribute="V70", value=4, unit="%")]
    assert evaluate_gold_facts("Rectal V70 fell from 12% to 4%.", f)[1] in (1.0, None)


def test_b3_comparator_mismatch_is_not_a_match():
    f = [GoldFact(entity="rectum", attribute="V70", value=4, unit="%")]
    assert evaluate_gold_facts("Rectal V70 was below 4%.", f)[0] == 0.0


# B4: nothing is "validated" without a meta-evaluation
def test_b4_no_metric_marked_validated():
    assert all(spec.status != "validated" for spec in METRIC_REGISTRY.values())


# B5: a crash fills every applicable zero-policy metric
def test_b5_crash_record_fills_applicable_metrics(tmp_path: Path):
    case = EvalCase("q1", "Q?", gold_sources=["a.pdf"], reference_answer="45 Gy.",
                    gold_facts=[GoldFact(entity="spinal cord", attribute="Dmax", value=45, unit="Gy")])
    bad = GenericCallableAdapter("b", query_fn=lambda q, **k: 1 / 0)
    rec = BenchmarkRunner(output_root=tmp_path).run([bad], [case]).records_by_pipeline["b"][0]
    for name, spec in METRIC_REGISTRY.items():
        if spec.missing_policy == "zero" and metric_applies(spec, case) and not name.endswith("_count") \
                and spec.backend_kind != "llm_judge":
            assert rec.metrics.get(name) is not None, name


# B6: changing the entailment backend blocks resume
def test_b6_resume_refuses_on_backend_change(tmp_path: Path):
    class OtherBackend(LexicalOverlapProxyBackend):
        name = "other_backend"
    ad = GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": "x", "retrieved_chunks": []})
    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path).run([ad], cases, run_id="r")
    with pytest.raises(ValueError):
        BenchmarkRunner(output_root=tmp_path, entailment_backend=OtherBackend()).run([ad], cases, run_id="r")


# B8: mock records cannot be laundered through resume; library default refuses mocks
def test_b8_library_default_refuses_mock(tmp_path: Path):
    with pytest.raises(ValueError):
        BenchmarkRunner(output_root=tmp_path).run([MockRAGAdapter("p")], [EvalCase("q1", "Q?")])


def test_b8_mock_to_real_resume_refused_and_watermark_kept(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path, allow_mock=True).run([MockRAGAdapter("p")], cases, run_id="r")
    real = GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": "real", "retrieved_chunks": []})
    with pytest.raises(ValueError):
        BenchmarkRunner(output_root=tmp_path).run([real], cases, run_id="r")
    res = BenchmarkRunner(output_root=tmp_path).run([real], cases, run_id="r", force_resume=True)
    assert res.to_dict().get("contains_mock") is True or \
        __import__("json").loads((tmp_path / "r" / "run_manifest.json").read_text())["contains_mock"] is True


# B9: PPI guards and coverage
def test_b9_ppi_rejects_tiny_samples():
    with pytest.raises(ValueError):
        ppi_calibrated_ci([0.8], [1.0], [0.7])


def test_b9_ppi_coverage_simulation():
    rng = random.Random(7)
    true_mean, hits, reps = 0.6, 0, 1000
    for _ in range(reps):
        def draw(k):
            ys = [1.0 if rng.random() < true_mean else 0.0 for _ in range(k)]
            fs = [min(1.0, max(0.0, y * 0.7 + 0.25 + rng.gauss(0, 0.1))) for y in ys]  # biased judge
            return ys, fs
        y_cal, f_cal = draw(50)
        _, f_unl = draw(500)
        est = ppi_calibrated_ci(f_unl, y_cal, f_cal)
        if est.ci95_low is not None and est.ci95_low <= true_mean <= est.ci95_high:
            hits += 1
    assert 0.92 <= hits / reps <= 0.98


# B10: effective recall is page-level (base_recall=1.0 isolates the ingestion logic from IR recall)
def _audit_a_pdf():
    diags = [PageDiagnostic("a.pdf", 1, 500, "ok"), PageDiagnostic("a.pdf", 2, 0, "empty_or_scanned")]
    return audit_corpus(".", external_diagnostics=diags)


def test_b10_other_page_does_not_heal_broken_gold_page():
    case = EvalCase("q", "Q?", gold_pages=[{"source": "a.pdf", "page": 2}])
    retrieved = [C(1, "x", "a.pdf", 1, "text from page one")]
    assert compute_per_question_effective_recall(retrieved, case, _audit_a_pdf(), base_recall=1.0) == 0.0


def test_b10_healthy_gold_page_not_penalised_by_broken_sibling_page():
    case = EvalCase("q", "Q?", gold_pages=[{"source": "a.pdf", "page": 1}])
    retrieved = [C(1, "x", "b.pdf", 1, "unrelated")]
    assert compute_per_question_effective_recall(retrieved, case, _audit_a_pdf(), base_recall=1.0) == 1.0
