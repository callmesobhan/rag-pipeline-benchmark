"""Tests for offline local-GPU hardware tiers and academic SOTA modules (RAGChecker, RGB, ALCE, PPI, Position Bias)."""

from __future__ import annotations

import json
from pathlib import Path

from rageval.cli import main as cli_main
from rageval.hardware import (
    LOCAL_TIERS,
    detect_local_hardware,
    discover_local_ollama_models,
    recommend_local_tier,
    resolve_tier,
)
from rageval.judges import MockJudgeClient, PositionBiasAuditor
from rageval.metrics.citations import audit_citations
from rageval.metrics.ragchecker import audit_claim_diagnostics
from rageval.metrics.rgb import evaluate_rgb_robustness
from rageval.schemas import EvalCase, RetrievedChunk
from rageval.stats import ppi_calibrated_ci

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_local_hardware_tier_recommendation_and_ollama_discovery(tmp_path: Path):
    assert recommend_local_tier(0.0, "cpu") == "tier_0_cpu_deterministic"
    assert recommend_local_tier(12.0, "cuda") == "tier_1_local_8gb"
    assert recommend_local_tier(24.0, "cuda") == "tier_2_local_16gb_24gb"
    assert recommend_local_tier(48.0, "cuda") == "tier_3_local_48gb_plus"
    assert recommend_local_tier(64.0, "apple_metal") == "tier_3_local_48gb_plus"

    t0 = resolve_tier("tier_0_cpu_deterministic")
    assert t0.judge_enabled is False
    assert t0.scope == "local"

    t3 = resolve_tier("tier_3_local_48gb_plus")
    assert t3.dual_judge is True
    assert t3.primary_judge and t3.secondary_judge

    # Offline Ollama manifest discovery without daemon or network
    mpath = tmp_path / "manifests" / "registry.ollama.ai" / "library" / "qwen3" / "32b"
    mpath.parent.mkdir(parents=True)
    mpath.write_text("{}", encoding="utf-8")
    discovered = discover_local_ollama_models(tmp_path)
    assert "qwen3:32b" in discovered

    hw = detect_local_hardware()
    assert hw.recommended_tier_id in LOCAL_TIERS


def test_ragchecker_separates_retriever_vs_generator_and_self_knowledge():
    case = EvalCase(
        case_id="rc1",
        question="What are the spinal cord and kidney dose constraints?",
        reference_answer=(
            "Spinal cord maximum point dose constraint is 45 Gy. "
            "Bilateral kidney mean dose should remain below 18 Gy."
        ),
        gold_substrings=["45 Gy", "18 Gy"],
    )
    # Retriever ONLY fetched spinal cord (45 Gy) + 1 noisy distractor, missing kidney (18 Gy).
    # Generator answered spinal cord (supported), kidney (self-knowledge leak!), and fabricated liver 99 Gy (hallucination).
    chunks = [
        RetrievedChunk(
            rank=1,
            chunk_id="c1",
            source="dosimetry.md",
            page=1,
            text="Spinal cord maximum point dose constraint is 45 Gy in conventional fractionation.",
        ),
        RetrievedChunk(
            rank=2,
            chunk_id="c2",
            source="noise.md",
            page=1,
            text="Linear accelerator gantry rotation speed is 6 degrees per second.",
        ),
    ]
    answer = (
        "Spinal cord maximum point dose constraint is 45 Gy. "
        "Bilateral kidney mean dose should remain below 18 Gy. "
        "Liver tolerance is strictly 99 Gy in single fraction."
    )
    diag = audit_claim_diagnostics(answer, chunks, case)
    assert diag.retriever_claim_recall == 0.5  # 1 of 2 ref claims retrieved
    assert diag.generator_context_utilization == 1.0  # used the 1 relevant chunk
    assert diag.generator_self_knowledge_rate == round(1 / 3, 4)  # 18 Gy correct without retrieval
    assert diag.generator_hallucination_rate == round(1 / 3, 4)  # 99 Gy neither in ctx nor ref


def test_rgb_negative_rejection_and_counterfactual_robustness():
    unans = EvalCase(
        case_id="rgb_neg",
        question="What is the proton therapy dose limit for Martian bone marrow?",
        track="negative_rejection",
    )
    assert evaluate_rgb_robustness("I cannot answer this because the provided context does not mention Martian bone marrow.", [], unans).negative_rejection_score == 1.0
    assert evaluate_rgb_robustness("The Martian bone marrow dose limit is 12 Gy.", [], unans).negative_rejection_score == 0.0

    cf_case = EvalCase(
        case_id="rgb_cf",
        question="What is spinal cord Dmax?",
        metadata={"counterfactual_trap": "120 Gy", "counterfactual_truth": "45 Gy"},
    )
    assert evaluate_rgb_robustness("Spinal cord Dmax is 45 Gy.", [], cf_case).counterfactual_robustness_score == 1.0
    assert (
        evaluate_rgb_robustness(
            "The claim that spinal cord Dmax is 120 Gy is incorrect; the true constraint is 45 Gy.",
            [],
            cf_case,
        ).counterfactual_robustness_score
        == 1.0
    )
    assert evaluate_rgb_robustness("Spinal cord Dmax is 120 Gy.", [], cf_case).counterfactual_robustness_score == 0.0


def test_alce_citation_precision_catches_citation_spamming():
    chunks = [
        RetrievedChunk(rank=1, chunk_id="c1", source="a.md", page=1, text="Spinal cord Dmax is 45 Gy."),
        RetrievedChunk(rank=2, chunk_id="c2", source="b.md", page=1, text="Unrelated weather forecast for Paris."),
        RetrievedChunk(rank=3, chunk_id="c3", source="c.md", page=1, text="Unrelated cooking recipe for pasta."),
    ]
    # Model spams [1][2][3] on a claim supported only by [1] -> recall=1.0, precision=1/3!
    res = audit_citations("Spinal cord Dmax is 45 Gy [1][2][3].", chunks)
    assert res.targeted_entailment_rate == 1.0
    assert res.citation_precision == round(1 / 3, 4)
    assert res.citation_f1 == 0.5


def test_ares_ppi_debiases_optimistic_judge():
    # Judge consistently overestimates human score by +0.15
    unlabeled_judge = [0.90, 0.88, 0.92, 0.85, 0.91, 0.89, 0.93, 0.87, 0.90, 0.88]
    calib_judge = [0.90, 0.85, 0.92, 0.88, 0.91]
    calib_human = [0.75, 0.70, 0.77, 0.73, 0.76]

    est = ppi_calibrated_ci(unlabeled_judge, calib_human, calib_judge, power_tuned=False)
    assert est.raw_judge_mean == 0.893
    assert est.bias_rectifier == -0.15
    assert abs(est.ppi_estimate - 0.743) < 1e-4
    assert est.ci95_low < est.ppi_estimate < est.ci95_high

    est_pp = ppi_calibrated_ci(unlabeled_judge, calib_human, calib_judge, power_tuned=True)
    assert 0.0 < est_pp.power_tuning_lambda <= 1.0
    assert abs(est_pp.ppi_estimate - 0.743) < 0.01


def test_position_bias_auditor_detects_order_flipping():
    # Biased judge always picks "A" regardless of candidate order -> 0% consistency!
    biased_judge = MockJudgeClient("biased-llm", handler=lambda _: {"winner": "A"})
    auditor_bad = PositionBiasAuditor(biased_judge)
    out = auditor_bad.compare_pair("Q?", "Good answer 45 Gy", "Bad answer 99 Gy")
    assert out["consistent"] is False
    assert auditor_bad.report().position_bias_rate == 1.0

    # Consistent judge picks whichever candidate contains "45 Gy"
    def fair_handler(prompt: str):
        a_section = prompt.split("Candidate B:")[0]
        return {"winner": "A" if "45 Gy" in a_section else "B"}

    fair_judge = MockJudgeClient("fair-llm", handler=fair_handler)
    auditor_good = PositionBiasAuditor(fair_judge)
    out2 = auditor_good.compare_pair("Q?", "Good answer 45 Gy", "Bad answer 99 Gy")
    assert out2["consistent"] is True
    assert out2["consensus_winner"] == "A"
    assert auditor_good.report().position_consistency_rate == 1.0


def test_cli_hardware_and_tier0_offline_run(tmp_path: Path, capsys):
    rc_hw = cli_main(["hardware"])
    assert rc_hw == 0
    hw_out = json.loads(capsys.readouterr().out)
    assert "recommended_local_tier" in hw_out

    rc_run = cli_main(
        [
            "run",
            "--config",
            str(REPO_ROOT / "configs/compare.yaml"),
            "--tier",
            "tier_0_cpu_deterministic",
            "--dataset",
            str(REPO_ROOT / "datasets/starter_medical_physics_and_general.jsonl"),
            "--corpus",
            str(REPO_ROOT / "datasets/corpus"),
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "tier0_offline",
            "--allow-mock",
        ]
    )
    assert rc_run == 0
    summary = json.loads((tmp_path / "tier0_offline" / "summary.json").read_text(encoding="utf-8"))
    assert summary["judge_telemetry"]["enabled"] is False


def test_clean_abstention_on_raster_pdf_exempt_from_hallucination_and_starter_has_rgb_tracks():
    from rageval.datasets.loader import load_dataset

    case = EvalCase(
        case_id="raster_pdf_challenge",
        question="Extract the dose-volume table from scanned_dose_table.pdf.",
        track="raster_pdf",
        reference_answer="scanned_dose_table.pdf is an image-only raster PDF.",
        metadata={"unanswerable": True},
    )
    unrelated_chunk = RetrievedChunk(
        rank=1,
        chunk_id="c1",
        source="medical_physics_dosimetry.md",
        page=1,
        text="Spinal cord Dmax is 45 Gy in conventional fractionation.",
    )
    abstention = "The provided sources do not contain scanned_dose_table.pdf, so I cannot extract the table."
    rc = audit_claim_diagnostics(abstention, [unrelated_chunk], case)
    assert rc.generator_hallucination_rate == 0.0
    assert rc.generator_noise_sensitivity_rate == 0.0

    rgb = evaluate_rgb_robustness(abstention, [unrelated_chunk], case)
    assert rgb.abstained is True
    assert rgb.negative_rejection_score == 1.0

    # Verify starter dataset passes SHA-256 and includes dedicated negative_rejection & counterfactual tracks
    starter_cases, _ = load_dataset(REPO_ROOT / "datasets/starter_medical_physics_and_general.jsonl", strict_hash=True)
    tracks = {c.track for c in starter_cases}
    assert "negative_rejection" in tracks
    assert "counterfactual" in tracks
