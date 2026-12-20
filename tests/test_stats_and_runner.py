"""Tests for IR baselines, Reference-Free RAGAS, Stats Engine, Checkpoint/Resume Runner, Reports & CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rageval.adapters import MockRAGAdapter
from rageval.cli import main as cli_main
from rageval.datasets import generate_synthetic_multihop_dataset, load_dataset
from rageval.judges import DualJudgeConsensus, MockJudgeClient
from rageval.metrics.ir import compute_ir_metrics
from rageval.report import write_reports
from rageval.runner import BenchmarkRunner, load_checkpoint_records
from rageval.schemas import EvalCase, RAGResponse, RetrievedChunk
from rageval.stats import (
    paired_bootstrap_ci,
    paired_permutation_pvalue,
    summarize_latency,
    wilcoxon_signed_rank_pvalue,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_ir_metrics_exact_values():
    case = EvalCase(
        case_id="ir1",
        question="Spinal cord Dmax?",
        gold_substrings=["45 Gy", "0.2%"],
    )
    chunks = [
        RetrievedChunk(rank=1, chunk_id="c1", source="a.md", page=1, text="Unrelated text."),
        RetrievedChunk(rank=2, chunk_id="c2", source="b.md", page=1, text="Spinal cord Dmax is 45 Gy (< 0.2% risk)."),
    ]
    m = compute_ir_metrics(chunks, case)
    assert m["recall_at_1"] == 0.0
    assert m["recall_at_3"] == 1.0
    assert m["recall_at_5"] == 1.0
    assert m["mrr_at_5"] == 0.5
    assert m["ndcg_at_5"] is not None and 0.0 < m["ndcg_at_5"] < 1.0


def test_paired_bootstrap_permutation_and_wilcoxon():
    a = [0.50, 0.52, 0.48, 0.55, 0.51, 0.49, 0.53, 0.50]
    b = [0.85, 0.88, 0.82, 0.90, 0.84, 0.86, 0.87, 0.89]
    diff, lo, hi = paired_bootstrap_ci(a, b, n_resamples=500, seed=7)
    assert diff > 0.30
    assert lo > 0.25 and hi < 0.45

    p_perm = paired_permutation_pvalue(a, b, seed=7)
    p_wilc = wilcoxon_signed_rank_pvalue(a, b)
    assert p_perm < 0.05
    assert p_wilc is not None and p_wilc < 0.05

    lat = summarize_latency([10.0, 20.0, 30.0, 40.0, 100.0])
    assert lat["p50_ms"] == 30.0
    assert lat["p95_ms"] is not None and lat["p95_ms"] >= 80.0


def test_checkpoint_and_resume_skips_completed_cases(tmp_path: Path):
    cases = [
        EvalCase(case_id="q1", question="Spinal cord Dmax?", reference_answer="45 Gy"),
        EvalCase(case_id="q2", question="Kidney mean dose?", reference_answer="18 Gy"),
        EvalCase(case_id="q3", question="Lu-177 activity?", reference_answer="7.4 GBq"),
    ]
    call_log: list[str] = []

    def handler(q: str, **kwargs):
        call_log.append(q)
        return RAGResponse(
            answer="The dose constraint is 45 Gy [1].",
            retrieved_chunks=[
                RetrievedChunk(rank=1, chunk_id="c1", source="d.md", page=1, text="The dose constraint is 45 Gy.")
            ],
            citations_used=[1],
            latency_ms={"total_ms": 15.0},
            model_info={"generator": "llama3.3:8b"},
        )

    adapter = MockRAGAdapter(name="resume-pipe", handler=handler)
    runner = BenchmarkRunner(output_root=tmp_path, judge=MockJudgeClient("qwen3:32b"), allow_mock=True)

    # First run: execute only first 2 cases to simulate Colab/Kaggle timeout
    runner.run([adapter], cases[:2], run_id="ckpt_test", ingest_corpus=False, resume=True)
    assert len(call_log) == 2

    records_file = tmp_path / "ckpt_test" / "resume-pipe" / "records.jsonl"
    assert len(load_checkpoint_records(records_file)) == 2

    # Second run with same run_id and all 3 cases (force_resume since case list expanded): must only call adapter for q3!
    res = runner.run([adapter], cases, run_id="ckpt_test", ingest_corpus=False, resume=True, force_resume=True)
    assert len(call_log) == 3
    assert call_log[-1] == "Lu-177 activity?"
    assert len(res.records_by_pipeline["resume-pipe"]) == 3


def test_reference_free_mode_and_report_generation(tmp_path: Path):
    cases, sha = load_dataset(REPO_ROOT / "datasets/starter_medical_physics_and_general.jsonl")
    assert len(cases) >= 6
    assert len(sha) == 64

    judge = DualJudgeConsensus(
        MockJudgeClient("qwen3:32b", default_score=0.9),
        MockJudgeClient("gemma3:27b", default_score=0.86),
    )
    a1 = MockRAGAdapter(name="pipe-a", model_name="medgemma-e4b", latency_ms=15.0)
    a2 = MockRAGAdapter(name="pipe-b", model_name="llama3.3:8b", latency_ms=22.0)

    runner = BenchmarkRunner(output_root=tmp_path, judge=judge, reference_free=True, allow_mock=True)
    result = runner.run(
        adapters=[a1, a2],
        cases=cases,
        corpus_dir=REPO_ROOT / "datasets/corpus",
        run_id="ref_free_test",
        dataset_sha256=sha,
    )

    # Reference-free omits holistic_context_recall and holistic_answer_correctness
    s1 = result.pipeline_summaries["pipe-a"]
    assert s1.mean_metrics["holistic_context_recall"] is None
    assert s1.mean_metrics["holistic_answer_correctness"] is None
    assert s1.mean_metrics["holistic_faithfulness"] is not None
    # Anti-self-preference guard must warn because pipe-a uses medgemma-e4b and judge_b is gemma3:27b
    assert any("ANTI_SELF_PREFERENCE_WARNING" in w for w in s1.warnings)
    # Layer E must detect scanned_dose_table.pdf (1 of 4 files -> coverage < 1.0)
    assert result.corpus_audit is not None
    assert result.corpus_audit.empty_or_scanned_pages >= 1
    assert result.corpus_audit.ingestion_coverage_pct < 1.0

    paths = write_reports(result, tmp_path / "ref_free_test")
    assert paths["json"].exists()
    assert paths["markdown"].exists()
    assert paths["html"].exists()
    assert "6-Layer Pipeline Leaderboard" in paths["markdown"].read_text(encoding="utf-8")


def test_dataset_sha256_tamper_detection_and_synthetic_generator(tmp_path: Path):
    out_jsonl = tmp_path / "syn.jsonl"
    cases, digest = generate_synthetic_multihop_dataset(
        REPO_ROOT / "datasets/corpus", out_jsonl, max_cases=3
    )
    assert len(cases) == 3
    loaded, loaded_digest = load_dataset(out_jsonl)
    assert loaded_digest == digest
    assert len(loaded) == 3

    # Tamper with file -> strict_hash raises ValueError
    out_jsonl.write_text(out_jsonl.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_dataset(out_jsonl, strict_hash=True)


def test_cli_end_to_end(tmp_path: Path, capsys):
    rc_prof = cli_main(["profiles"])
    assert rc_prof == 0
    assert "kaggle_2xt4_30gb" in capsys.readouterr().out

    rc_audit = cli_main(["audit-corpus", "--corpus", str(REPO_ROOT / "datasets/corpus")])
    assert rc_audit == 0
    audit_json = json.loads(capsys.readouterr().out)
    assert audit_json["empty_or_scanned_pages"] == 1

    rc_run = cli_main(
        [
            "run",
            "--config",
            str(REPO_ROOT / "configs/compare.yaml"),
            "--dataset",
            str(REPO_ROOT / "datasets/starter_medical_physics_and_general.jsonl"),
            "--corpus",
            str(REPO_ROOT / "datasets/corpus"),
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "cli_smoke",
            "--allow-mock",
        ]
    )
    assert rc_run == 0
    assert (tmp_path / "cli_smoke" / "report.md").exists()
    assert (tmp_path / "cli_smoke" / "report.html").exists()
