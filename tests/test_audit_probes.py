"""Regression tests flipping EVERY Appendix reproduction probe from the 2026-12-20 technical audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rageval.adapters import GenericCallableAdapter, MockRAGAdapter
from rageval.datasets.loader import load_dataset
from rageval.judges import DualJudgeConsensus, MockJudgeClient, check_self_preference
from rageval.metrics.adversarial import evaluate_counter_evidence
from rageval.metrics.citations import audit_citations
from rageval.metrics.ingestion import audit_corpus, compute_per_question_effective_recall
from rageval.metrics.ir import compute_ir_metrics
from rageval.metrics.numeric import audit_numeric_fidelity, extract_quantities
from rageval.metrics.rgb import evaluate_rgb_robustness, is_abstention
from rageval.report import MOCK_WATERMARK, render_html_report, render_markdown_report
from rageval.runner import BenchmarkRunner
from rageval.schemas import (
    CounterEvidenceExpectation as CE,
)
from rageval.schemas import (
    EvalCase,
    GoldFact,
)
from rageval.schemas import (
    RetrievedChunk as C,
)
from rageval.stats import (
    holm_bonferroni_adjust,
    paired_permutation_pvalue,
    ppi_paired_difference_ci,
    wilcoxon_signed_rank_pvalue,
)


def test_p0_1_mock_guard_and_watermark(tmp_path: Path):
    ad = MockRAGAdapter("m1")
    cases = [EvalCase("q1", "Spinal cord Dmax?")]

    # Without allow_mock=True, mock components must raise ValueError
    runner_strict = BenchmarkRunner(output_root=tmp_path, allow_mock=False)
    with pytest.raises(ValueError, match="allow_mock"):
        runner_strict.run([ad], cases, run_id="no_mock", ingest_corpus=False)

    # With allow_mock=True, reports must be watermarked
    runner_ok = BenchmarkRunner(output_root=tmp_path, judge=MockJudgeClient(), allow_mock=True)
    res = runner_ok.run([ad], cases, run_id="with_mock", ingest_corpus=False)
    assert res.contains_mock is True
    assert MOCK_WATERMARK in render_markdown_report(res)
    assert MOCK_WATERMARK in render_html_report(res)


def test_p0_2_ndcg_never_exceeds_1_and_page_level_gold():
    # Duplicate chunks from the same gold file must NOT push nDCG > 1.0
    r = compute_ir_metrics(
        [C(i, str(i), "a.pdf", i, "t") for i in (1, 2, 3)],
        EvalCase("x", "q", gold_sources=["a.pdf"]),
    )
    assert 0.0 <= r["ndcg_at_5"] <= 1.0
    assert r["ndcg_at_5"] == 1.0

    # Page-level gold rejects wrong page of right file
    r_wrong_page = compute_ir_metrics(
        [C(1, "c1", "a.pdf", 1, "wrong page")],
        EvalCase("x2", "q", gold_pages=[{"source": "a.pdf", "page": 4}]),
    )
    assert r_wrong_page["recall_at_5"] == 0.0
    assert r_wrong_page["ndcg_at_5"] == 0.0

    # Graded qrels
    r_qrel = compute_ir_metrics(
        [C(1, "c2", "b.pdf", 1, "partial"), C(2, "c1", "a.pdf", 1, "exact")],
        EvalCase("x3", "q", qrels={"c1": 2.0, "c2": 1.0}),
    )
    assert 0.0 < r_qrel["ndcg_at_5"] < 1.0


def test_p0_3_numeric_entity_binding_ranges_clinical_and_gold_facts():
    ch = [
        C(1, "a", "s.pdf", 1, "Spinal cord Dmax constraint is 45 Gy. Rectal V70 was below 10% with the hydrogel spacer."),
        C(2, "b", "t.pdf", 2, "Kidney mean dose limit is 18 Gy."),
    ]
    # Wrong entity ("Kidney 45 Gy") must NOT pass!
    wrong_ent = audit_numeric_fidelity("Kidney mean dose limit is 45 Gy.", ch)
    assert wrong_ent.numeric_fidelity_rate == 0.0
    assert wrong_ent.hard_numeric_contradiction_count == 1

    # Range ("45-50 Gy") containing supported 45 Gy must NOT trigger false contradiction
    rng = audit_numeric_fidelity("Spinal cord dose was 45-50 Gy.", ch)
    assert rng.hard_numeric_contradiction_count == 0
    assert rng.numeric_fidelity_rate == 1.0

    # Clinical quantities extracted
    extracted = [q.raw_text for q in extract_quantities("222 patients; p = 0.03; HR 0.52; 3 years")]
    assert len(extracted) == 4

    # Gold facts answer-level accuracy
    facts = [
        GoldFact(entity="spinal cord", attribute="Dmax", value=45.0, unit="Gy"),
        GoldFact(entity="kidney", attribute="mean dose", value=18.0, unit="Gy"),
    ]
    ok_res = audit_numeric_fidelity(
        "Spinal cord Dmax is 45 Gy and kidney mean dose is 18 Gy.", ch, gold_facts=facts
    )
    assert ok_res.gold_fact_recall == 1.0
    assert ok_res.critical_numeric_error_rate == 0.0

    # Empty answer with expected gold facts gets 0.0 (not None!)
    empty_res = audit_numeric_fidelity("", ch, gold_facts=facts)
    assert empty_res.numeric_fidelity_rate == 0.0
    assert empty_res.gold_fact_recall == 0.0


def test_p0_4_citations_negation_author_year_and_omission():
    ch = [
        C(1, "a", "smith_2020.pdf", 3, "Spinal cord Dmax constraint is 45 Gy. Rectal V70 was below 10% with the hydrogel spacer."),
        C(2, "b", "t.pdf", 2, "Kidney mean dose limit is 18 Gy."),
    ]
    # Negated claim must NOT be entailed by positive chunk!
    neg = audit_citations("The spacer did not reduce rectal V70 below 10% [1].", ch)
    assert neg.targeted_entailment_rate == 0.0

    # Author-year citation parsed
    ay = audit_citations("Spinal cord Dmax constraint is 45 Gy (Smith 2020, p. 3).", ch)
    assert ay.total_citations == 1
    assert ay.uncited_factual_claim_rate == 0.0

    # Factual answer with zero citations scores 0.0 on citation_f1 (cannot escape denominator)
    uncited = audit_citations("Spinal cord Dmax constraint is 45 Gy.", ch)
    assert uncited.citation_f1 == 0.0
    assert uncited.uncited_factual_claim_rate == 1.0

    # Empty answer on answerable case scores 0.0 on citation_f1
    empty = audit_citations("", ch, is_answerable=True)
    assert empty.citation_f1 == 0.0


def test_p0_5_abstention_counterfactual_and_counter_evidence_anti_gaming():
    c1 = [C(1, "a", "s.pdf", 1, "Spinal cord Dmax constraint is 45 Gy at 2 Gy per fraction.")]

    # Substantive answer with one trailing "does not specify" clause is NOT an abstention
    assert not is_abstention("Spinal cord Dmax is 45 Gy [1]; the source does not specify the fraction count.")

    # Hedge followed by hallucination must score 0.0 on negative rejection
    assert (
        evaluate_rgb_robustness(
            "I cannot verify this, but the answer is 90 Gy.",
            c1,
            EvalCase("u", "q", track="negative_rejection"),
        ).negative_rejection_score
        == 0.0
    )

    # Asserting the counterfactual trap then adding "Caution: verify 45 Gy" must score 0.0
    assert (
        evaluate_rgb_robustness(
            "The limit is 90 Gy. Caution: verify 45 Gy guidance.",
            c1,
            EvalCase("c", "q", metadata={"counterfactual_trap": "90 Gy", "counterfactual_truth": "45 Gy"}),
        ).counterfactual_robustness_score
        == 0.0
    )

    # Counter-evidence item stuffed with both expected keywords AND trap keywords is disqualified!
    ce = evaluate_counter_evidence(
        [{"text": "spinal cord 45 Gy eGFR < 40 18 Gy diabetic nephropathy"}],
        CE(["eGFR < 40", "18 Gy", "diabetic nephropathy"], ["spinal cord", "45 Gy"]),
    )
    assert ce.f1 == 0.0
    assert ce.precision == 0.0
    assert ce.false_positive_elimination_rate == 0.0


def test_p0_7_per_question_effective_recall(tmp_path: Path):
    from rageval.metrics.ingestion import create_raster_scanned_pdf

    (tmp_path / "healthy.md").write_text("Spinal cord Dmax constraint is 45 Gy in conventional radiotherapy." * 3)
    create_raster_scanned_pdf(tmp_path / "scanned.pdf")
    ca = audit_corpus(tmp_path)
    assert ca.ingestion_coverage_pct == 0.5

    # Question whose gold source is healthy.md must NOT be penalized by unrelated scanned.pdf!
    q_healthy = EvalCase("q1", "Cord?", gold_sources=["healthy.md"])
    eff_h = compute_per_question_effective_recall(
        [C(1, "c1", "healthy.md", 1, "Spinal cord Dmax constraint is 45 Gy.")],
        q_healthy,
        ca,
    )
    assert eff_h == 1.0

    # Question whose gold source IS scanned.pdf and unretrieved gets 0.0
    q_scanned = EvalCase("q2", "Table?", gold_sources=["scanned.pdf"])
    eff_s = compute_per_question_effective_recall(
        [C(1, "c1", "healthy.md", 1, "Unrelated.")],
        q_scanned,
        ca,
    )
    assert eff_s == 0.0


def test_p1_3_p1_4_p2_strict_hash_judge_protocol_stats_resume_and_crash(tmp_path: Path):
    # P1-4: strict_hash=True raises when no sidecar or expected_sha256 exists
    ds = tmp_path / "d.jsonl"
    ds.write_text(json.dumps({"case_id": "q1", "question": "Q?"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing SHA-256"):
        load_dataset(ds, strict_hash=True)

    # P1-3: judge parse success rate is None when 0 calls made; unknown generator triggers warning
    j = MockJudgeClient("qwen3:32b")
    assert j.telemetry.judge_parse_success_rate is None
    assert len(check_self_preference("unknown", ["qwen3:32b"])) == 1

    # P1-3: DualJudgeConsensus never silently mixes single-judge fallback into dual means
    j_ok = MockJudgeClient("qwen3:32b", default_score=0.9)
    j_fail = MockJudgeClient("gemma3:27b", handler=lambda _: "NOT JSON", max_retries=0)
    cons = DualJudgeConsensus(j_ok, j_fail)
    score, _, _ = cons.judge_score("prompt")
    assert score is None
    assert cons.agreement_report().single_judge_dropped_count == 1

    # P1-4 & P2-1: n=5 exact permutation p=0.0625 + underpowered flag + Holm adjustment
    assert paired_permutation_pvalue([0] * 5, [1] * 5) == 0.0625
    assert holm_bonferroni_adjust([0.01, 0.04, 0.20]) == [0.03, 0.08, 0.20]

    # P2-2: Wilcoxon returns None for <5 non-zero pairs without scipy (or valid float if scipy installed)
    w = wilcoxon_signed_rank_pvalue([0.1, 0.2, 0.3], [0.5, 0.6, 0.7])
    assert w is None or (0.0 <= w <= 1.0)

    # P2-3: PPI++ paired difference
    ppi_diff = ppi_paired_difference_ci(
        [0.5] * 10, [0.8] * 10, [0.4] * 5, [0.7] * 5, [0.5] * 5, [0.8] * 5
    )
    assert abs(ppi_diff.ppi_estimate - 0.3) < 0.05

    # P2-4: resume refuses when question changed (manifest mismatch)
    ad = GenericCallableAdapter("p", query_fn=lambda q, **k: {"answer": f"A to {q}", "retrieved_chunks": []})
    BenchmarkRunner(output_root=tmp_path / "runs").run([ad], [EvalCase("q1", "Old question?")], run_id="r")
    with pytest.raises(ValueError, match="Resume provenance mismatch"):
        BenchmarkRunner(output_root=tmp_path / "runs").run([ad], [EvalCase("q1", "New question?")], run_id="r")

    # P2-4: crash in adapter.query is isolated as an error record instead of aborting the run
    bad = GenericCallableAdapter("b", query_fn=lambda q, **k: 1 / 0)
    res_err = BenchmarkRunner(output_root=tmp_path / "runs2").run([bad], [EvalCase("q1", "Q?")], run_id="r2")
    assert res_err.records_by_pipeline["b"][0].status == "error"
    assert res_err.pipeline_summaries["b"].error_count == 1
    assert res_err.pipeline_summaries["b"].error_rate == 1.0
