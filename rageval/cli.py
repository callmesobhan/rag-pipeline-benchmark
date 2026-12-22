"""Command-line interface (`rageval`) for offline local-GPU benchmarking, hardware tiering, and auditing."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from rageval.adapters.base import build_adapter
from rageval.datasets.generator import generate_synthetic_multihop_dataset
from rageval.datasets.loader import load_dataset
from rageval.hardware import (
    LOCAL_TIERS,
    OPTIONAL_CLOUD_PROFILES,
    detect_local_hardware,
    resolve_tier,
)
from rageval.judges.base import JudgeClient
from rageval.judges.consensus import DualJudgeConsensus
from rageval.judges.mock import MockJudgeClient
from rageval.judges.openai_compat import OpenAICompatJudgeClient
from rageval.metrics.entailment import (
    EntailmentBackend,
    JudgeEntailmentBackend,
    LexicalOverlapProxyBackend,
    NLIEntailmentBackend,
)
from rageval.metrics.ingestion import audit_corpus
from rageval.metrics.numeric import gold_fact_coverage, load_entity_lexicon, load_unit_lexicon
from rageval.report import render_markdown_report, write_reports
from rageval.runner import BenchmarkRunner


def _build_judge_from_spec(spec: dict[str, Any] | None) -> JudgeClient | None:
    if not spec:
        return None
    kind = spec.get("kind", "openai_compat")
    if kind == "mock":
        return MockJudgeClient(
            model=str(spec.get("model", "qwen3:32b")),
            default_score=float(spec.get("default_score", 0.85)),
        )
    return OpenAICompatJudgeClient(
        model=str(spec["model"]),
        base_url=str(spec.get("base_url", "http://127.0.0.1:11434/v1")),
        backend=str(spec.get("backend", "openai_compat")),
        api_key_env=str(spec.get("api_key_env", "OPENAI_API_KEY")),
        temperature=float(spec.get("temperature", 0.0)),
        max_retries=int(spec.get("max_retries", 2)),
        num_ctx=spec.get("num_ctx"),
    )


def _apply_tier_to_judge_specs(
    tier_id: str,
    judge_spec_a: dict[str, Any] | None,
    judge_spec_b: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    tier = resolve_tier(tier_id)
    for k, v in tier.recommended_env.items():
        os.environ.setdefault(k, v)
    if not tier.judge_enabled:
        return None, None
    spec_a = dict(judge_spec_a or {})
    spec_a.setdefault("kind", "openai_compat")
    spec_a.setdefault("backend", tier.backend or "ollama_native")
    spec_a.setdefault("base_url", tier.default_base_url or "http://127.0.0.1:11434")
    spec_a.setdefault("model", tier.primary_judge)
    spec_a.setdefault("num_ctx", tier.num_ctx)

    spec_b = dict(judge_spec_b) if judge_spec_b else None
    if tier.dual_judge and tier.secondary_judge and spec_b is None:
        spec_b = {
            "kind": spec_a["kind"],
            "backend": spec_a["backend"],
            "base_url": spec_a["base_url"],
            "model": tier.secondary_judge,
            "num_ctx": tier.num_ctx,
        }
    return spec_a, spec_b


def _build_entailment_backend(
    backend_choice: str,
    judge: JudgeClient | DualJudgeConsensus | None,
    *,
    unit_lexicon: dict[str, Any] | None = None,
    entity_lexicon: dict[str, set[str]] | None = None,
) -> EntailmentBackend:
    if backend_choice == "lexical":
        return LexicalOverlapProxyBackend(unit_lexicon=unit_lexicon, entity_lexicon=entity_lexicon)
    if backend_choice == "nli":
        return NLIEntailmentBackend()
    if backend_choice == "judge":
        if judge is None:
            raise ValueError("--entailment-backend judge requires a configured judge (--judge-a or judge tier).")
        primary = judge.judge_a if isinstance(judge, DualJudgeConsensus) else judge
        return JudgeEntailmentBackend(primary)
    raise ValueError(f"Unknown entailment backend {backend_choice!r}. Choose from: lexical, nli, judge.")


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    dataset_path = Path(args.dataset or cfg["dataset"])
    corpus_dir = args.corpus or cfg.get("corpus_dir")
    output_root = Path(args.output_dir or cfg.get("output_dir", "runs"))

    cases, sha256 = load_dataset(
        dataset_path,
        expected_sha256=cfg.get("dataset_sha256"),
        strict_hash=not args.no_strict_hash,
    )

    judge_spec_a = cfg.get("judge_a") or cfg.get("judge")
    judge_spec_b = cfg.get("judge_b")

    tier_id = args.tier or cfg.get("tier")
    if tier_id:
        judge_spec_a, judge_spec_b = _apply_tier_to_judge_specs(tier_id, judge_spec_a, judge_spec_b)

    if args.judge_a:
        judge_spec_a = {**(judge_spec_a or {}), "model": args.judge_a}
    if args.judge_b:
        base_url = (judge_spec_a or {}).get("base_url", "http://127.0.0.1:11434/v1")
        judge_spec_b = {**(judge_spec_b or {"base_url": base_url}), "model": args.judge_b}

    judge_a = _build_judge_from_spec(judge_spec_a)
    judge_b = _build_judge_from_spec(judge_spec_b)
    judge: JudgeClient | DualJudgeConsensus | None = (
        DualJudgeConsensus(judge_a, judge_b) if judge_a and judge_b else judge_a
    )

    unit_lexicon_path = args.unit_lexicon or cfg.get("unit_lexicon")
    unit_lexicon = load_unit_lexicon(unit_lexicon_path) if unit_lexicon_path else None

    entailment_choice = args.entailment_backend or cfg.get("entailment_backend", "lexical")
    lexicon_path = args.entity_lexicon or cfg.get("entity_lexicon")
    entity_lexicon = load_entity_lexicon(lexicon_path) if lexicon_path else None
    entailment_backend = _build_entailment_backend(
        entailment_choice, judge, unit_lexicon=unit_lexicon, entity_lexicon=entity_lexicon
    )

    adapters = [build_adapter(spec) for spec in cfg.get("pipelines", [])]
    runner = BenchmarkRunner(
        output_root=output_root,
        judge=judge,
        entailment_backend=entailment_backend,
        entity_lexicon=entity_lexicon,
        unit_lexicon=unit_lexicon,
        reference_free=bool(args.reference_free or cfg.get("reference_free", False)),
        allow_mock=bool(args.allow_mock),
    )
    result = runner.run(
        adapters=adapters,
        cases=cases,
        corpus_dir=corpus_dir,
        run_id=args.run_id or cfg.get("run_id"),
        dataset_sha256=sha256,
        ingest_corpus=not args.skip_ingest,
        resume=not args.no_resume,
        force_resume=bool(args.force_resume),
        overwrite=bool(args.overwrite),
    )
    paths = write_reports(result, output_root / result.run_id)
    print(render_markdown_report(result))
    print(f"\nReports written to: {paths['markdown']} | {paths['html']} | {paths['json']}")
    return 0


def _cmd_hardware(_: argparse.Namespace) -> int:
    profile = detect_local_hardware()
    rec_tier = LOCAL_TIERS[profile.recommended_tier_id]
    payload = {
        "hardware": profile.to_dict(),
        "recommended_local_tier": rec_tier.to_dict(),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_audit_corpus(args: argparse.Namespace) -> int:
    report = audit_corpus(args.corpus)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _cmd_generate_dataset(args: argparse.Namespace) -> int:
    cases, digest = generate_synthetic_multihop_dataset(
        corpus_dir=args.corpus,
        output_path=args.output,
        max_cases=args.max_cases,
    )
    print(f"Generated {len(cases)} frozen cases -> {args.output} (sha256={digest})")
    return 0


def _cmd_check_lexicon(args: argparse.Namespace) -> int:
    cases, _ = load_dataset(Path(args.dataset), strict_hash=False)
    entity_lexicon = load_entity_lexicon(args.entity_lexicon) if args.entity_lexicon else None
    all_facts = [f for c in cases for f in c.gold_facts]
    uncovered = gold_fact_coverage(all_facts, entity_lexicon=entity_lexicon)
    if uncovered:
        print(
            f"Uncovered gold-fact entities ({len(uncovered)}): {', '.join(uncovered)}"
        )
        return 1
    print(f"OK: all {len(all_facts)} gold facts across {len(cases)} cases are covered by the entity lexicon.")
    return 0


def _cmd_profiles(_: argparse.Namespace) -> int:
    payload = {
        "local_offline_tiers": {k: v.to_dict() for k, v in LOCAL_TIERS.items()},
        "optional_cloud_profiles": {k: v.to_dict() for k, v in OPTIONAL_CLOUD_PROFILES.items()},
    }
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rageval",
        description="rag-pipeline-benchmark: Offline local-GPU-first RAG evaluation & auditing CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a multi-pipeline benchmark from a YAML config.")
    p_run.add_argument("--config", required=True, help="Path to YAML benchmark config.")
    p_run.add_argument(
        "--tier",
        default=None,
        help="Offline local tier (auto | tier_0_cpu_deterministic | tier_1_local_8gb | tier_2_local_16gb_24gb | tier_3_local_48gb_plus) or optional cloud profile.",
    )
    p_run.add_argument(
        "--entailment-backend",
        choices=["lexical", "nli", "judge"],
        default=None,
        help="Entailment backend for citation attribution (default: lexical).",
    )
    p_run.add_argument(
        "--entity-lexicon",
        default=None,
        help="Optional YAML file defining domain entity groups for Layer C numeric binding.",
    )
    p_run.add_argument(
        "--unit-lexicon",
        default=None,
        help="Optional YAML file defining custom units (e.g. currencies) and magnitude words for numeric/citation checks.",
    )
    p_run.add_argument("--dataset", default=None, help="Override dataset JSONL path.")
    p_run.add_argument("--corpus", default=None, help="Override corpus directory path.")
    p_run.add_argument("--output-dir", default=None, help="Override runs output directory.")
    p_run.add_argument("--run-id", default=None, help="Explicit run ID (for checkpoint resume).")
    p_run.add_argument("--judge-a", default=None, help="Override primary judge model tag.")
    p_run.add_argument("--judge-b", default=None, help="Enable dual-judge consensus with a second model tag.")
    p_run.add_argument("--reference-free", action="store_true", help="Run without reference answers.")
    p_run.add_argument("--allow-mock", action="store_true", help="Explicitly permit mock adapters/judges (stamps MOCK watermark on reports).")
    p_run.add_argument("--skip-ingest", action="store_true", help="Skip adapter.ingest(corpus_dir).")
    p_run.add_argument("--no-resume", action="store_true", help="Do not resume from existing JSONL checkpoints.")
    p_run.add_argument("--force-resume", action="store_true", help="Allow resuming even if run_manifest.json differs.")
    p_run.add_argument(
        "--overwrite",
        action="store_true",
        help="With --no-resume, archive any existing run directory to <run_id>.archived-<UTC>/ and start clean.",
    )
    p_run.add_argument("--no-strict-hash", action="store_true", help="Skip SHA-256 dataset verification.")
    p_run.set_defaults(func=_cmd_run)

    p_hw = sub.add_parser("hardware", help="Detect local GPU/VRAM/Apple Silicon and recommend an offline tier.")
    p_hw.set_defaults(func=_cmd_hardware)

    p_audit = sub.add_parser("audit-corpus", help="Run Layer E Independent Corpus Ingestion Audit.")
    p_audit.add_argument("--corpus", required=True, help="Path to corpus folder.")
    p_audit.set_defaults(func=_cmd_audit_corpus)

    p_gen = sub.add_parser("generate-dataset", help="Generate frozen synthetic QA JSONL.")
    p_gen.add_argument("--corpus", required=True, help="Path to corpus folder.")
    p_gen.add_argument("--output", required=True, help="Output JSONL path.")
    p_gen.add_argument("--max-cases", type=int, default=10, help="Maximum synthetic cases.")
    p_gen.set_defaults(func=_cmd_generate_dataset)

    p_check = sub.add_parser(
        "check-lexicon",
        help="Check whether all gold_facts entities in a dataset are covered by the entity lexicon.",
    )
    p_check.add_argument("--dataset", required=True, help="Path to dataset JSONL file.")
    p_check.add_argument(
        "--entity-lexicon",
        default=None,
        help="Optional YAML entity lexicon (defaults to built-in medical lexicon).",
    )
    p_check.set_defaults(func=_cmd_check_lexicon)

    p_prof = sub.add_parser("profiles", help="Print local offline tiers and optional Colab/Kaggle profiles.")
    p_prof.set_defaults(func=_cmd_profiles)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
