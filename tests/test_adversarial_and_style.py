"""Tests for Layer F — Adversarial Counter-Evidence & Style-Aware Promptability Calibration."""

from __future__ import annotations

from rageval.metrics.adversarial import evaluate_counter_evidence, evaluate_style_calibration
from rageval.schemas import CounterEvidenceExpectation, RetrievedChunk


def test_counter_evidence_rewards_caveats_and_cross_entity_rejection():
    exp = CounterEvidenceExpectation(
        expected_contradictions=["eGFR < 40", "18 Gy"],
        false_positive_traps=["spinal cord", "45 Gy"],
        primary_entity="kidney",
    )

    # Good pipeline: surfaces true subgroup caveat, rejects spinal cord 45 Gy trap
    good = evaluate_counter_evidence(
        [{"text": "Patients with eGFR < 40 mL/min require a conservative 18 Gy renal cap."}],
        exp,
    )
    assert good.precision == 1.0
    assert good.recall == 1.0
    assert good.f1 == 1.0
    assert good.false_positive_elimination_rate == 1.0

    # Noisy pipeline: triggers cross-entity spinal cord 45 Gy false positive
    noisy = evaluate_counter_evidence(
        [
            {"text": "Patients with eGFR < 40 mL/min require 18 Gy cap."},
            {"text": "Spinal cord Dmax limit is 45 Gy."},
        ],
        exp,
    )
    assert noisy.precision == 0.5
    assert noisy.false_positive_elimination_rate == 0.0

    # Snippet + filename schema (Pure-RAG counter-evidence items)
    snippet_only = evaluate_counter_evidence(
        [{"snippet": "Patients with eGFR < 40 mL/min require an 18 Gy renal cap.", "filename": "renal_oncology_caveats.md"}],
        exp,
    )
    assert snippet_only.precision == 1.0
    assert snippet_only.recall == 1.0
    assert snippet_only.f1 == 1.0


def test_style_calibration_flags_distorted_metrics():
    chunks = [
        RetrievedChunk(
            rank=1,
            chunk_id="c1",
            source="dosimetry.md",
            page=1,
            text="The mean kidney dose (MKD) should remain below 18 Gy (1800 cGy) to keep radiation nephropathy risk below 5%.",
        )
    ]

    ans_quote = '"The mean kidney dose (MKD) should remain below 18 Gy (1800 cGy)" [1].'
    audit = evaluate_style_calibration(ans_quote, chunks, style="citations_only", length="shorter")
    assert audit.length_compliant is True
    assert audit.format_compliant is True
    assert audit.verbatim_quote_ratio is not None and audit.verbatim_quote_ratio >= 0.7
    assert "holistic_answer_relevancy" in audit.style_distorted_metrics

    ans_bullets = "- Half-life: 6.65 days (159.6 hours) [1]\n- Beta Emax: 0.497 MeV [1]\n- Gamma: 208 keV [1]"
    b_audit = evaluate_style_calibration(ans_bullets, chunks, style="bulleted", length="shorter")
    assert b_audit.format_compliant is True
    assert b_audit.style_compliance_score == 1.0
