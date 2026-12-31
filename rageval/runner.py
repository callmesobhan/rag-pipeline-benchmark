"""Unified 6-layer benchmark runner with provenance manifest, strict resume safety, and error isolation (B5, B6, B8)."""

from __future__ import annotations

import functools
import hashlib
import inspect
import itertools
import json
import platform
import re
import shutil
import subprocess
import textwrap
import types
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import rageval
from rageval.adapters.base import RAGPipelineAdapter
from rageval.adapters.mock import MockRAGAdapter
from rageval.judges.base import JudgeClient, check_self_preference
from rageval.judges.consensus import DualJudgeConsensus
from rageval.judges.mock import MockJudgeClient
from rageval.metrics.adversarial import evaluate_counter_evidence, evaluate_style_calibration
from rageval.metrics.citations import audit_citations
from rageval.metrics.entailment import EntailmentBackend, LexicalOverlapProxyBackend
from rageval.metrics.ingestion import (
    CorpusAuditReport,
    audit_corpus,
    compute_per_question_effective_recall,
    corpus_sha256,
)
from rageval.metrics.ir import compute_ir_metrics
from rageval.metrics.numeric import (
    _canonical_entities,
    audit_numeric_fidelity,
    gold_fact_coverage,
)
from rageval.metrics.ragas_bridge import SYSTEM_PROMPT as JUDGE_SYSTEM_PROMPT
from rageval.metrics.ragas_bridge import compute_ragas_metrics
from rageval.metrics.ragchecker import audit_claim_diagnostics
from rageval.metrics.registry import METRIC_REGISTRY, metric_applies
from rageval.metrics.rgb import evaluate_rgb_robustness
from rageval.schemas import EvalCase, EvalRecord, IngestReport, RAGResponse
from rageval.stats import (
    PairwiseMetricComparison,
    apply_holm,
    compare_two_pipelines,
    summarize_latency,
)

_SECRET_KEY_FRAGMENTS = ("key", "token", "secret", "password", "auth")

_SCORING_PROVENANCE_KEYS = (
    "entity_lexicon_sha256",
    "unit_lexicon_sha256",
    "entailment_backend",
    "reference_free",
    "judge_models",
)

_RESPONSE_PROVENANCE_KEYS = (
    "dataset_sha256",
    "corpus_sha256",
    "corpus_ingest",
    "cases_fingerprint",
    "adapter_specs",
    "prompt_template_hashes",
)


def _evaluator_source_sha256() -> str:
    """J1: SHA-256 over sorted relative paths and bytes of every *.py file under installed rageval/."""
    pkg_root = Path(rageval.__file__).resolve().parent
    h = hashlib.sha256()
    py_files = sorted(pkg_root.rglob("*.py"), key=lambda p: p.relative_to(pkg_root).as_posix())
    for p in py_files:
        h.update(p.relative_to(pkg_root).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _canonical_json_sha256(obj: Any) -> str | None:
    """Return SHA-256 of canonical JSON (sorted dict keys, sorted sets), or None if absent."""
    if obj is None:
        return None

    def _normalize(x: Any) -> Any:
        if isinstance(x, dict):
            return {str(k): _normalize(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
        if isinstance(x, (set, frozenset)):
            return sorted(_normalize(v) for v in x)
        if isinstance(x, (list, tuple)):
            return [_normalize(v) for v in x]
        return x

    payload = json.dumps(_normalize(obj), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_checkpoint_records(records_path: Path, records: list[EvalRecord]) -> None:
    records_path.parent.mkdir(parents=True, exist_ok=True)
    with open(records_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
        f.flush()


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_") or "pipeline"


def _cases_fingerprint(cases: list[EvalCase]) -> str:
    h = hashlib.sha256()
    for c in cases:
        h.update(json.dumps(c.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _detect_git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return out.strip() or None
    except Exception:
        return None


_LEGACY_ADAPTER_SPEC_FIELDS = (
    "model_info_sha256",
    "pipeline_version",
    "callable_code_sha256",
)

_CALLABLE_FINGERPRINT_VERSION = 3


def _stable_const_bytes(val: Any) -> bytes:
    """Serialize a constant deterministically without memory addresses."""
    if isinstance(val, types.CodeType):
        return b"CODE:" + _hash_code_object(val)
    if val is None or isinstance(val, (bool, int, float, complex, str, bytes)):
        return f"{type(val).__name__}:{val!r}".encode()
    if isinstance(val, tuple):
        return b"TUPLE:(" + b",".join(_stable_const_bytes(x) for x in val) + b")"
    if isinstance(val, list):
        return b"LIST:[" + b",".join(_stable_const_bytes(x) for x in val) + b"]"
    if isinstance(val, frozenset):
        items = sorted(val, key=repr)
        return b"FROZENSET:{" + b",".join(_stable_const_bytes(x) for x in items) + b"}"
    return f"OTHER:{type(val).__module__}.{type(val).__qualname__}".encode()


def _hash_code_object(code: types.CodeType) -> bytes:
    """I1: Recursive stable hash of a Python code object (excludes filename, lineno, addresses)."""
    h = hashlib.sha256()
    h.update(b"CO_CODE:")
    h.update(code.co_code)
    h.update(b"\0CO_NAMES:")
    h.update(repr(code.co_names).encode("utf-8"))
    h.update(b"\0CO_VARNAMES:")
    h.update(repr(code.co_varnames).encode("utf-8"))
    h.update(b"\0CO_CONSTS:")
    for c in code.co_consts:
        h.update(_stable_const_bytes(c))
        h.update(b"\x1f")
    return h.digest()


def _unwrap_callable(fn: Any) -> tuple[Any, list[bytes]]:
    """Unwrap functools.partial, bound methods, and callable objects."""
    target: Any = fn
    partial_parts: list[bytes] = []
    while isinstance(target, functools.partial):
        args_bytes = b",".join(_stable_const_bytes(a) for a in target.args)
        kw_bytes = b",".join(
            f"{k}=".encode() + _stable_const_bytes(v)
            for k, v in sorted(target.keywords.items())
        )
        partial_parts.append(b"PARTIAL(" + args_bytes + b";" + kw_bytes + b")")
        target = target.func

    if inspect.ismethod(target) or hasattr(target, "__func__"):
        target = target.__func__
    elif (
        callable(target)
        and not inspect.isfunction(target)
        and not inspect.isbuiltin(target)
        and not hasattr(target, "__code__")
    ):
        target = type(target).__call__
    return target, partial_parts


def _callable_has_closure(fn: Any) -> bool:
    if fn is None:
        return False
    target, _ = _unwrap_callable(fn)
    return bool(getattr(target, "__closure__", None))


def _callable_code_sha256_v1(fn: Any) -> str | None:
    """Exact 43bdd92 (v1) callable hash for verified/weak legacy manifest upgrades."""
    code = getattr(fn, "__code__", None)
    if code is None:
        return None
    h = hashlib.sha256()
    h.update(code.co_code)
    h.update(repr(code.co_consts).encode("utf-8"))
    return h.hexdigest()


def _callable_code_sha256_v2(fn: Any) -> str | None:
    """Exact 303e62f (v2) callable hash (recursive code walk + raw source + partial args, no closures)."""
    if fn is None:
        return None
    target, partial_parts = _unwrap_callable(fn)
    code = getattr(target, "__code__", None)
    code_walk_hash = _hash_code_object(code) if isinstance(code, types.CodeType) else b""

    try:
        source_bytes = textwrap.dedent(inspect.getsource(target)).encode("utf-8")
    except (OSError, TypeError):
        source_bytes = b""

    if not code_walk_hash and not source_bytes and not partial_parts:
        return None

    h = hashlib.sha256()
    h.update(code_walk_hash)
    h.update(b"\0")
    h.update(source_bytes)
    if partial_parts:
        h.update(b"\0")
        h.update(b"|".join(partial_parts))
    return h.hexdigest()


def _closure_cell_bytes(val: Any, *, visited: set[int], depth: int) -> bytes:
    """J3: Deterministically hash a closure cell value (literals, recursive functions, or type name)."""
    if isinstance(val, (types.FunctionType, types.MethodType, functools.partial)):
        if depth >= 5 or id(val) in visited:
            return b"FN_LIMIT"
        sub = _callable_code_sha256(val, _visited=visited | {id(val)}, _depth=depth + 1)
        return b"FN:" + (sub.encode("ascii") if sub else b"NONE")
    if val is None or isinstance(val, (bool, int, float, str)):
        return f"{type(val).__name__}:{val!r}".encode()
    if isinstance(val, tuple):
        return b"TUPLE:(" + b",".join(_closure_cell_bytes(x, visited=visited, depth=depth) for x in val) + b")"
    if isinstance(val, list):
        return b"LIST:[" + b",".join(_closure_cell_bytes(x, visited=visited, depth=depth) for x in val) + b"]"
    return f"OTHER:{type(val).__module__}.{type(val).__qualname__}".encode()


def _callable_code_sha256(
    fn: Any,
    *,
    _visited: set[int] | None = None,
    _depth: int = 0,
) -> str | None:
    """I1 + J3 (v3): Stable cross-process callable fingerprint (code walk + raw source + partial args + closures)."""
    if fn is None:
        return None

    visited = set(_visited or set())
    visited.add(id(fn))

    target, partial_parts = _unwrap_callable(fn)
    visited.add(id(target))

    code = getattr(target, "__code__", None)
    code_walk_hash = _hash_code_object(code) if isinstance(code, types.CodeType) else b""

    try:
        source_bytes = textwrap.dedent(inspect.getsource(target)).encode("utf-8")
    except (OSError, TypeError):
        source_bytes = b""

    closure_parts: list[bytes] = []
    closure = getattr(target, "__closure__", None)
    if closure and isinstance(code, types.CodeType):
        for var_name, cell in zip(code.co_freevars, closure, strict=False):
            try:
                cell_val = cell.cell_contents
            except ValueError:
                closure_parts.append(f"{var_name}=<empty>".encode())
            else:
                closure_parts.append(
                    f"{var_name}=".encode() + _closure_cell_bytes(cell_val, visited=visited, depth=_depth)
                )

    if not code_walk_hash and not source_bytes and not partial_parts and not closure_parts:
        return None

    h = hashlib.sha256()
    h.update(code_walk_hash)
    h.update(b"\0")
    h.update(source_bytes)
    if partial_parts:
        h.update(b"\0")
        h.update(b"|".join(partial_parts))
    if closure_parts:
        h.update(b"\0CLOSURE:")
        h.update(b"|".join(closure_parts))
    return h.hexdigest()


def _compare_manifest_key(
    key: str,
    prev_val: Any,
    curr_val: Any,
    *,
    adapter_v1_hashes: dict[str, str | None] | None = None,
    adapter_v2_hashes: dict[str, str | None] | None = None,
    adapter_has_closure: dict[str, bool] | None = None,
) -> tuple[bool, list[str], list[str], dict[str, str]]:
    """H6/H7/I1/J2/J3: Compare a manifest key with legacy-manifest compatibility.

    Returns `(is_match, upgraded_field_names, unverified_keys, weak_reasons_map)`.
    """
    if key == "entailment_backend":
        if isinstance(prev_val, str) and isinstance(curr_val, dict):
            if prev_val == curr_val.get("name"):
                return True, ["entailment_backend"], [], {}
            return False, [], [], {}
        return prev_val == curr_val, [], [], {}

    if key == "adapter_specs":
        if (
            isinstance(prev_val, list)
            and isinstance(curr_val, list)
            and len(prev_val) == len(curr_val)
            and all(
                isinstance(a, dict) and isinstance(b, dict)
                for a, b in zip(prev_val, curr_val, strict=True)
            )
        ):
            upgraded: set[str] = set()
            unverified: set[str] = set()
            weak_reasons: dict[str, str] = {}
            v1_map = adapter_v1_hashes or {}
            v2_map = adapter_v2_hashes or {}
            closure_map = adapter_has_closure or {}
            for ps, cs in zip(prev_val, curr_val, strict=True):
                ps_cmp = dict(ps)
                cs_cmp = dict(cs)
                for lf in ("model_info_sha256", "pipeline_version"):
                    if lf not in ps_cmp and lf in cs_cmp:
                        cs_cmp.pop(lf)
                        upgraded.add(f"adapter_specs.{lf}")
                if "callable_code_sha256" not in ps_cmp and "callable_code_sha256" in cs_cmp:
                    ps_cmp.pop("callable_fingerprint_version", None)
                    cs_cmp.pop("callable_code_sha256", None)
                    cs_cmp.pop("callable_fingerprint_version", None)
                    upgraded.add("adapter_specs.callable_code_sha256")
                elif (
                    "callable_code_sha256" in ps_cmp
                    and "callable_code_sha256" in cs_cmp
                    and ps_cmp.get("callable_fingerprint_version") != _CALLABLE_FINGERPRINT_VERSION
                ):
                    stored_old = ps_cmp.pop("callable_code_sha256", None)
                    old_ver = ps_cmp.pop("callable_fingerprint_version", None)
                    cs_cmp.pop("callable_code_sha256", None)
                    cs_cmp.pop("callable_fingerprint_version", None)
                    upgraded.add("callable_code_sha256")
                    adapter_name = str(cs.get("name", ""))
                    if old_ver == 2:
                        v2_curr = v2_map.get(adapter_name)
                        if v2_curr is not None and v2_curr == stored_old:
                            if closure_map.get(adapter_name, False):
                                weak_reasons["callable_code_sha256"] = (
                                    "v2 match; closure values not covered by the v2 fingerprint"
                                )
                        else:
                            unverified.add("callable_code_sha256")
                    else:
                        v1_curr = v1_map.get(adapter_name)
                        if v1_curr is not None and v1_curr == stored_old:
                            weak_reasons["callable_code_sha256"] = (
                                "v1 match; called names were not covered by the v1 fingerprint"
                            )
                        else:
                            unverified.add("callable_code_sha256")
                if ps_cmp != cs_cmp:
                    return False, [], [], {}
            return True, sorted(upgraded), sorted(unverified), weak_reasons
        return prev_val == curr_val, [], [], {}

    return prev_val == curr_val, [], [], {}


def _sanitize_adapter_spec(adapter: RAGPipelineAdapter) -> dict[str, Any]:
    """Capture adapter type, declared model_info hash, pipeline_version, callable hash, and non-secret settings (B6, H6, I1)."""
    declared_model_info = getattr(adapter, "_model_info", None)
    if declared_model_info is None:
        mi = getattr(adapter, "model_info", None)
        if isinstance(mi, dict):
            declared_model_info = mi
    spec: dict[str, Any] = {
        "name": adapter.name,
        "type": f"{type(adapter).__module__}.{type(adapter).__qualname__}",
        "protocol_version": getattr(adapter, "protocol_version", "unknown"),
        "model_info_sha256": _canonical_json_sha256(declared_model_info),
        "pipeline_version": getattr(adapter, "pipeline_version", None),
    }
    query_fn = getattr(adapter, "_query_fn", None)
    if callable(query_fn):
        spec["callable_code_sha256"] = _callable_code_sha256(query_fn)
        spec["callable_fingerprint_version"] = _CALLABLE_FINGERPRINT_VERSION
    settings: dict[str, Any] = {}
    for k, v in vars(adapter).items():
        if k.startswith("_") or k in {"name", "protocol_version", "pipeline_version"}:
            continue
        if any(frag in k.lower() for frag in _SECRET_KEY_FRAGMENTS):
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            settings[k] = v
    spec["settings"] = settings
    return spec


def _prompt_template_hashes() -> dict[str, str]:
    return {
        "holistic_judge_system": hashlib.sha256(JUDGE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16],
    }


def load_checkpoint_records(records_path: Path) -> list[EvalRecord]:
    """Load previously completed per-question records from a JSONL checkpoint file."""
    if not records_path.exists():
        return []
    records: list[EvalRecord] = []
    with open(records_path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(EvalRecord.from_dict(json.loads(stripped)))
    return records


def append_checkpoint_record(records_path: Path, record: EvalRecord) -> None:
    """Append a single completed `EvalRecord` atomically as one JSONL line."""
    records_path.parent.mkdir(parents=True, exist_ok=True)
    with open(records_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        f.flush()


@dataclass
class PipelineSummary:
    pipeline_name: str
    num_cases: int
    error_count: int
    error_rate: float
    ingest_report: dict[str, Any] | None
    ingestion_coverage_pct: float
    adapter_reported_coverage_pct: float | None
    mean_metrics: dict[str, float | None]
    metric_counts: dict[str, int]
    latency: dict[str, float | None]
    warnings: list[str] = field(default_factory=list)
    model_info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_name": self.pipeline_name,
            "num_cases": self.num_cases,
            "error_count": self.error_count,
            "error_rate": self.error_rate,
            "ingest_report": self.ingest_report,
            "ingestion_coverage_pct": self.ingestion_coverage_pct,
            "adapter_reported_coverage_pct": self.adapter_reported_coverage_pct,
            "mean_metrics": self.mean_metrics,
            "metric_counts": self.metric_counts,
            "latency": self.latency,
            "warnings": self.warnings,
            "model_info": self.model_info,
        }


@dataclass
class BenchmarkResult:
    run_id: str
    created_at_utc: str
    dataset_sha256: str | None
    reference_free: bool
    contains_mock: bool
    manifest: dict[str, Any]
    corpus_audit: CorpusAuditReport | None
    pipeline_summaries: dict[str, PipelineSummary]
    pairwise_comparisons: list[PairwiseMetricComparison]
    judge_telemetry: dict[str, Any]
    records_by_pipeline: dict[str, list[EvalRecord]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at_utc": self.created_at_utc,
            "dataset_sha256": self.dataset_sha256,
            "reference_free": self.reference_free,
            "contains_mock": self.contains_mock,
            "mixed_provenance": bool(self.manifest.get("mixed_provenance", False)),
            "mixed_keys": list(self.manifest.get("mixed_keys") or []),
            "manifest": self.manifest,
            "corpus_audit": self.corpus_audit.to_dict() if self.corpus_audit else None,
            "pipeline_summaries": {k: v.to_dict() for k, v in self.pipeline_summaries.items()},
            "pairwise_comparisons": [c.to_dict() for c in self.pairwise_comparisons],
            "judge_telemetry": self.judge_telemetry,
        }


class BenchmarkRunner:
    """Executes all 6 evaluation layers with provenance manifests, safe resume, and error isolation."""

    def __init__(
        self,
        *,
        output_root: Path | str = "runs",
        judge: JudgeClient | DualJudgeConsensus | None = None,
        entailment_backend: EntailmentBackend | None = None,
        entity_lexicon: dict[str, set[str]] | None = None,
        unit_lexicon: dict[str, Any] | None = None,
        reference_free: bool = False,
        seed: int = 42,
        allow_mock: bool = False,  # B8.1: Library default refuses mock components
    ) -> None:
        self.output_root = Path(output_root)
        self.judge = judge
        self.entity_lexicon = entity_lexicon
        self.unit_lexicon = unit_lexicon
        self.entailment_backend = entailment_backend or LexicalOverlapProxyBackend(
            unit_lexicon=unit_lexicon, entity_lexicon=entity_lexicon
        )
        self.reference_free = reference_free
        self.seed = seed
        self.allow_mock = allow_mock

    def _judge_models(self) -> list[str]:
        if self.judge is None:
            return []
        if isinstance(self.judge, DualJudgeConsensus):
            return self.judge.models
        return [self.judge.model]

    def _judge_is_mock(self) -> bool:
        if isinstance(self.judge, MockJudgeClient):
            return True
        return isinstance(self.judge, DualJudgeConsensus) and (
            isinstance(self.judge.judge_a, MockJudgeClient)
            or isinstance(self.judge.judge_b, MockJudgeClient)
        )

    def _has_mock_components(self, adapters: list[RAGPipelineAdapter]) -> bool:
        if any(isinstance(a, MockRAGAdapter) for a in adapters):
            return True
        return self._judge_is_mock()

    def _is_mock_record(self, adapter: RAGPipelineAdapter, response: RAGResponse | None = None) -> bool:
        if isinstance(adapter, MockRAGAdapter) or self._judge_is_mock():
            return True
        return bool(response is not None and response.model_info.get("adapter") == "mock")

    def _collect_judge_telemetry(self) -> dict[str, Any]:
        if self.judge is None:
            return {"enabled": False}
        if isinstance(self.judge, DualJudgeConsensus):
            return {
                "enabled": True,
                "mode": "dual_consensus",
                "consensus": self.judge.agreement_report().to_dict(),
                "judge_a": self.judge.judge_a.telemetry.to_dict(),
                "judge_b": self.judge.judge_b.telemetry.to_dict(),
            }
        return {
            "enabled": True,
            "mode": "single",
            "model": self.judge.model,
            "telemetry": self.judge.telemetry.to_dict(),
        }

    def _score_response(
        self,
        *,
        run_id: str,
        pipeline_name: str,
        case: EvalCase,
        response: RAGResponse,
        corpus_audit: CorpusAuditReport | None,
        ingestion_coverage_pct: float,
        is_mock: bool,
        provenance_unknown: bool = False,
        rescored_at: str | None = None,
    ) -> EvalRecord:
        is_answerable = not (case.track == "negative_rejection" or case.metadata.get("unanswerable") is True)

        # Layer A: IR + Holistic Judge Metrics
        ir_metrics = compute_ir_metrics(response.retrieved_chunks, case)
        judge_metrics = compute_ragas_metrics(
            case, response, self.judge, reference_free=self.reference_free
        )

        # Layer B: Anti-Self-Preference Guard
        gen_model = str(response.model_info.get("generator") or "unknown")
        warnings = check_self_preference(gen_model, self._judge_models())
        for aw in response.model_info.get("adapter_warnings") or []:
            warnings.append(str(aw))

        # Layer C: Entity-Bound Numeric, Unit, & Gold-Fact Verifier
        cf_trap = case.metadata.get("counterfactual_trap")
        num_audit = audit_numeric_fidelity(
            response.answer,
            response.retrieved_chunks,
            citations_used=response.citations_used,
            reference_answer=None if self.reference_free else case.reference_answer,
            refuted_traps=[str(cf_trap)] if cf_trap else None,
            gold_facts=case.gold_facts,
            entity_lexicon=self.entity_lexicon,
            unit_lexicon=self.unit_lexicon,
        )

        # Layer D: Per-Sentence Citation Attribution Auditor (with pluggable EntailmentBackend)
        cit_audit = audit_citations(
            response.answer,
            response.retrieved_chunks,
            backend=self.entailment_backend,
            is_answerable=is_answerable,
        )

        # Layer E: Page-Level Per-Question Effective Recall (B10)
        base_recall = (
            judge_metrics.get("holistic_context_recall")
            if judge_metrics.get("holistic_context_recall") is not None
            else ir_metrics.get("recall_at_5")
        )
        eff_recall = compute_per_question_effective_recall(
            response.retrieved_chunks,
            case,
            corpus_audit,
            base_recall=base_recall,
        )

        # Layer F: Adversarial Counter-Evidence, Style, Claim Proxy & RGB Robustness
        ce_audit = evaluate_counter_evidence(
            response.counter_evidence,
            case.counter_evidence_expectation,
        )
        style_audit = evaluate_style_calibration(
            response.answer,
            response.retrieved_chunks,
            style=case.style,
            length=case.length,
        )
        rc_audit = audit_claim_diagnostics(
            response.answer,
            response.retrieved_chunks,
            case,
            reference_free=self.reference_free,
            entity_lexicon=self.entity_lexicon,
            unit_lexicon=self.unit_lexicon,
        )
        rgb_audit = evaluate_rgb_robustness(
            response.answer,
            response.retrieved_chunks,
            case,
        )
        if style_audit.style_distorted_metrics:
            warnings.append(
                f"STYLE_DISTORTION_FLAG: {', '.join(style_audit.style_distorted_metrics)} "
                f"may be distorted under style={case.style!r}, length={case.length!r}."
            )

        metrics: dict[str, float | None] = {
            **ir_metrics,
            **judge_metrics,
            "gold_fact_recall": num_audit.gold_fact_recall,
            "gold_fact_precision": num_audit.gold_fact_precision,
            "gold_fact_uncovered_count": float(num_audit.gold_fact_uncovered_count),
            "gold_fact_unparsed_count": float(num_audit.gold_fact_unparsed_count),
            "critical_numeric_error_rate": num_audit.critical_numeric_error_rate,
            "numeric_fidelity_rate": num_audit.numeric_fidelity_rate,
            "hard_numeric_contradiction_count": float(num_audit.hard_numeric_contradiction_count),
            "numeric_unverified_count": float(num_audit.numeric_unverified_count),
            "citation_validity_rate": cit_audit.citation_validity_rate,
            "citation_recall": cit_audit.targeted_entailment_rate,
            "citation_precision": cit_audit.citation_precision,
            "citation_f1": cit_audit.citation_f1,
            "uncited_factual_claim_rate": cit_audit.uncited_factual_claim_rate,
            "citation_laundering_count": float(cit_audit.citation_laundering_count),
            "entailment_unverified_count": float(cit_audit.entailment_unverified_count),
            "ingestion_coverage_pct": ingestion_coverage_pct,
            "effective_recall": eff_recall,
            "counter_evidence_precision": ce_audit.precision,
            "counter_evidence_recall": ce_audit.recall,
            "counter_evidence_f1": ce_audit.f1,
            "false_positive_elimination_rate": ce_audit.false_positive_elimination_rate,
            "style_compliance_score": style_audit.style_compliance_score,
            "lexical_claim_recall": rc_audit.retriever_claim_recall,
            "lexical_context_utilization": rc_audit.generator_context_utilization,
            "lexical_self_knowledge_rate": rc_audit.generator_self_knowledge_rate,
            "lexical_hallucination_rate": rc_audit.generator_hallucination_rate,
            "lexical_noise_sensitivity_rate": rc_audit.generator_noise_sensitivity_rate,
            "negative_rejection_score": rgb_audit.negative_rejection_score,
            "counterfactual_robustness_score": rgb_audit.counterfactual_robustness_score,
            "retrieval_noise_ratio": rgb_audit.retrieval_noise_ratio,
        }

        diagnostics: dict[str, Any] = {
            "entailment_backend": self.entailment_backend.name,
            "effective_recall_base": (
                "holistic_context_recall"
                if judge_metrics.get("holistic_context_recall") is not None
                else "recall_at_5"
            ),
            "numeric": num_audit.to_dict(),
            "citations": cit_audit.to_dict(),
            "counter_evidence": ce_audit.to_dict(),
            "style": style_audit.to_dict(),
            "claim_proxy": rc_audit.to_dict(),
            "rgb": rgb_audit.to_dict(),
        }
        if rescored_at is not None:
            diagnostics["rescored_at"] = rescored_at

        return EvalRecord(
            run_id=run_id,
            pipeline_name=pipeline_name,
            case_id=case.case_id,
            track=case.track,
            question=case.question,
            response=response,
            metrics=metrics,
            diagnostics=diagnostics,
            warnings=warnings,
            status="ok",
            is_mock=is_mock,
            provenance_unknown=provenance_unknown,
        )

    def evaluate_case(
        self,
        *,
        run_id: str,
        adapter: RAGPipelineAdapter,
        case: EvalCase,
        corpus_audit: CorpusAuditReport | None,
        ingestion_coverage_pct: float,
    ) -> EvalRecord:
        try:
            response = adapter.query(
                case.question,
                style=case.style,
                length=case.length,
                top_k=case.top_k,
                check_counter_evidence=case.check_counter_evidence,
            )
        except Exception as exc:
            # B5: Fill every applicable missing_policy=="zero" non-count non-judge metric with its worst value
            error_metrics: dict[str, float | None] = {}
            for m_name, spec in METRIC_REGISTRY.items():
                if (
                    spec.missing_policy == "zero"
                    and metric_applies(spec, case)
                    and not m_name.endswith("_count")
                    and spec.backend_kind != "llm_judge"
                ):
                    error_metrics[m_name] = 0.0 if spec.higher_is_better else 1.0
                else:
                    error_metrics[m_name] = None
            return EvalRecord(
                run_id=run_id,
                pipeline_name=adapter.name,
                case_id=case.case_id,
                track=case.track,
                question=case.question,
                response=RAGResponse(answer="", model_info={"adapter_error": type(exc).__name__}),
                metrics=error_metrics,
                diagnostics={"error_type": type(exc).__name__, "error_message": str(exc)},
                warnings=[f"ADAPTER_ERROR: {type(exc).__name__}: {exc}"],
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                is_mock=self._is_mock_record(adapter),
            )

        return self._score_response(
            run_id=run_id,
            pipeline_name=adapter.name,
            case=case,
            response=response,
            corpus_audit=corpus_audit,
            ingestion_coverage_pct=ingestion_coverage_pct,
            is_mock=self._is_mock_record(adapter, response),
        )

    def run(
        self,
        adapters: list[RAGPipelineAdapter],
        cases: list[EvalCase],
        *,
        corpus_dir: Path | str | None = None,
        run_id: str | None = None,
        dataset_sha256: str | None = None,
        ingest_corpus: bool = True,
        resume: bool = True,
        force_resume: bool = False,
        overwrite: bool = False,
    ) -> BenchmarkResult:
        if overwrite and resume:
            raise ValueError("Cannot pass both overwrite=True and resume=True (contradictory flags).")

        current_is_mock = self._has_mock_components(adapters)
        if current_is_mock and not self.allow_mock:
            raise ValueError(
                "Mock adapter or mock judge detected, but allow_mock=False. "
                "Pass --allow-mock (or allow_mock=True) to run with mock components."
            )

        rid = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
        run_dir = self.output_root / rid
        if corpus_dir is not None and run_dir.resolve().is_relative_to(Path(corpus_dir).resolve()):
            raise ValueError(f"The run folder {run_dir} is inside the corpus folder {corpus_dir}. Reports would count as corpus files.")

        # D3: Non-resume run into an existing run directory must refuse or archive the old run
        if not resume and run_dir.exists():
            has_existing = (run_dir / "run_manifest.json").exists() or any(
                run_dir.rglob("records.jsonl")
            )
            if has_existing:
                if not overwrite:
                    raise ValueError(
                        f"Run directory {run_dir} already exists; use a new --run-id, --resume, "
                        "or --overwrite (archives the old run)."
                    )
                ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                archive_dir = self.output_root / f"{rid}.archived-{ts}"
                suffix = 1
                while archive_dir.exists():
                    archive_dir = self.output_root / f"{rid}.archived-{ts}-{suffix}"
                    suffix += 1
                shutil.move(str(run_dir), str(archive_dir))

        run_dir.mkdir(parents=True, exist_ok=True)

        # G1: Check gold-fact entity lexicon coverage before running the first case
        all_gold_facts = [f for c in cases for f in c.gold_facts]
        uncovered_entities = gold_fact_coverage(all_gold_facts, entity_lexicon=self.entity_lexicon)
        uncovered_fact_count = sum(
            1
            for f in all_gold_facts
            if not _canonical_entities(f"{f.entity} {f.attribute}".lower(), self.entity_lexicon)
        )
        run_warnings: list[str] = []
        if uncovered_fact_count > 0:
            run_warnings.append(
                f"GOLD_FACT_ENTITIES_NOT_IN_LEXICON: {uncovered_fact_count} facts ({', '.join(uncovered_entities)})"
            )

        cfg_fn = getattr(self.entailment_backend, "config", None)
        backend_cfg = cfg_fn() if callable(cfg_fn) else {}
        entailment_manifest = {
            "name": self.entailment_backend.name,
            "config_sha256": _canonical_json_sha256(backend_cfg),
        }

        cases_fp = _cases_fingerprint(cases)
        curr_eval_src = _evaluator_source_sha256()
        manifest: dict[str, Any] = {
            "run_id": rid,
            "dataset_sha256": dataset_sha256,
            "corpus_sha256": corpus_sha256(corpus_dir) if corpus_dir is not None else None,
            "corpus_ingest": None if corpus_dir is None else "run" if ingest_corpus else "skipped",
            "cases_fingerprint": cases_fp,
            "reference_free": self.reference_free,
            "judge_models": self._judge_models(),
            "entailment_backend": entailment_manifest,
            "entity_lexicon_sha256": _canonical_json_sha256(self.entity_lexicon),
            "unit_lexicon_sha256": _canonical_json_sha256(self.unit_lexicon),
            "package_version": rageval.__version__,
            "git_sha": _detect_git_sha(),
            "evaluator_source_sha256": curr_eval_src,
            "adapter_specs": [_sanitize_adapter_spec(a) for a in adapters],
            "prompt_template_hashes": _prompt_template_hashes(),
            "pipelines": [a.name for a in adapters],
            "seed": self.seed,
            "contains_mock": current_is_mock,
            "warnings": run_warnings,
            "os": platform.system(),
            "python": platform.python_version(),
        }

        manifest_path = run_dir / "run_manifest.json"
        compared_keys = (
            "dataset_sha256",
            "corpus_sha256",
            "corpus_ingest",
            "cases_fingerprint",
            "judge_models",
            "reference_free",
            "entailment_backend",
            "entity_lexicon_sha256",
            "unit_lexicon_sha256",
            "adapter_specs",
            "prompt_template_hashes",
            "contains_mock",
        )
        prior_manifest_history: list[dict[str, Any]] = []
        prev_contains_mock = False
        scoring_changed = False
        mixed_provenance = False
        mixed_keys: list[str] = []
        legacy_fields_upgraded: list[str] = []
        provenance_unverified_keys: list[str] = []
        provenance_weak_keys: list[str] = []
        provenance_weak_reasons: dict[str, str] = {}
        evaluator_upgraded_from: dict[str, Any] | None = None
        adapter_v1_hashes = {
            a.name: _callable_code_sha256_v1(getattr(a, "_query_fn", None))
            for a in adapters
            if callable(getattr(a, "_query_fn", None))
        }
        adapter_v2_hashes = {
            a.name: _callable_code_sha256_v2(getattr(a, "_query_fn", None))
            for a in adapters
            if callable(getattr(a, "_query_fn", None))
        }
        adapter_has_closure = {
            a.name: _callable_has_closure(getattr(a, "_query_fn", None))
            for a in adapters
            if callable(getattr(a, "_query_fn", None))
        }
        if resume and manifest_path.exists():
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            prev_contains_mock = bool(prev.get("contains_mock", False))
            # H5 + I1 + J2: carry sticky provenance fields and manifest_history across EVERY resume
            prior_manifest_history = list(prev.get("manifest_history") or [])
            mixed_provenance = bool(prev.get("mixed_provenance", False))
            mixed_keys = list(prev.get("mixed_keys") or [])
            provenance_unverified_keys = list(prev.get("provenance_unverified_keys") or [])
            provenance_weak_keys = list(prev.get("provenance_weak_keys") or [])
            provenance_weak_reasons = dict(prev.get("provenance_weak_reasons") or {})

            changed_keys: list[str] = []
            new_response_keys = [k for k in ("corpus_sha256", "corpus_ingest") if k not in prev]  # manifest from before 1.0.1 or 1.0.2
            upgraded_acc: set[str] = set()
            unverified_acc: set[str] = set()
            weak_reasons_acc: dict[str, str] = {}
            for key in compared_keys:
                if key in new_response_keys:
                    upgraded_acc.add(key)
                    unverified_acc.add(key)
                    continue
                matched, upgraded, unverified, weak_r = _compare_manifest_key(
                    key,
                    prev.get(key),
                    manifest.get(key),
                    adapter_v1_hashes=adapter_v1_hashes,
                    adapter_v2_hashes=adapter_v2_hashes,
                    adapter_has_closure=adapter_has_closure,
                )
                if not matched:
                    changed_keys.append(key)
                upgraded_acc.update(upgraded)
                unverified_acc.update(unverified)
                weak_reasons_acc.update(weak_r)

            # J1: Evaluate evaluator identity separately (never refuses normal resume, never sets mixed_provenance)
            prev_pkg = prev.get("package_version")
            prev_git = prev.get("git_sha")
            prev_src = prev.get("evaluator_source_sha256")
            if prev_src is None:
                upgraded_acc.add("evaluator_source_sha256")
            eval_changed = (
                prev_pkg != manifest["package_version"]
                or (prev_git is not None and prev_git != manifest["git_sha"])
                or (prev_src is not None and prev_src != manifest["evaluator_source_sha256"])
            )
            eval_unknown = (not eval_changed) and (prev_src is None)
            if eval_changed or eval_unknown:
                evaluator_upgraded_from = {
                    "package_version": prev_pkg,
                    "git_sha": prev_git,
                    "evaluator_source_sha256": prev_src,
                    "reason": "evaluator changed" if eval_changed else "previous evaluator identity unknown",
                }
                scoring_changed = True

            if unverified_acc:
                provenance_unverified_keys = sorted(set(provenance_unverified_keys) | unverified_acc)
            if weak_reasons_acc:
                provenance_weak_keys = sorted(set(provenance_weak_keys) | set(weak_reasons_acc.keys()))
                provenance_weak_reasons.update(weak_reasons_acc)

            if not force_resume:
                if changed_keys:
                    key = changed_keys[0]
                    raise ValueError(
                        f"Resume provenance mismatch on '{key}': previous={prev.get(key)!r} "
                        f"vs current={manifest.get(key)!r}. Use a new --run-id or pass --force-resume."
                    )
                if upgraded_acc or evaluator_upgraded_from is not None:
                    prev_snapshot = {k: v for k, v in prev.items() if k != "manifest_history"}
                    prior_manifest_history.append(prev_snapshot)
                if upgraded_acc:
                    legacy_fields_upgraded = sorted(upgraded_acc)
            else:
                prev_snapshot = {k: v for k, v in prev.items() if k != "manifest_history"}
                prior_manifest_history.append(prev_snapshot)
                if upgraded_acc:
                    legacy_fields_upgraded = sorted(upgraded_acc)
                if any(k in _SCORING_PROVENANCE_KEYS for k in changed_keys):
                    scoring_changed = True
                changed_response_keys = [k for k in changed_keys if k in _RESPONSE_PROVENANCE_KEYS]
                if changed_response_keys:
                    mixed_provenance = True
                    mixed_keys = sorted(set(mixed_keys) | set(changed_response_keys))
                    new_response_keys += changed_response_keys
            if new_response_keys:
                # On disk before the first new answer, so an interruption cannot hide the change
                new_inputs = {k: manifest[k] for k in new_response_keys}
                marked = {**prev, **new_inputs, "mixed_provenance": mixed_provenance, "mixed_keys": mixed_keys}
                marked.update(provenance_unverified_keys=provenance_unverified_keys, manifest_history=prior_manifest_history)
                manifest_path.write_text(json.dumps(marked, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            left = [r for p in run_dir.rglob("records.jsonl") for r in load_checkpoint_records(p)]
            if left:  # interrupted before 1.0.1, which wrote the manifest last
                provenance_unverified_keys = sorted(_RESPONSE_PROVENANCE_KEYS)
                manifest["provenance_unverified_keys"] = provenance_unverified_keys
            # Before the first answer, so the resume of an interrupted run is checked too. The mock guard below may still refuse
            if current_is_mock or force_resume or not any(r.is_mock for r in left):
                manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        # Layer E: Independent Corpus Ingestion Coverage Gate (never replaced by adapter self-report)
        corpus_audit: CorpusAuditReport | None = None
        if corpus_dir is not None:
            corpus_audit = audit_corpus(corpus_dir)
        independent_coverage_pct = corpus_audit.ingestion_coverage_pct if corpus_audit is not None else 1.0

        cases_by_id = {c.case_id: c for c in cases}
        records_by_pipeline: dict[str, list[EvalRecord]] = {}
        pipeline_summaries: dict[str, PipelineSummary] = {}
        total_rescored_ok = 0
        total_not_rescored_error = 0

        for adapter in adapters:
            slug = _slugify(adapter.name)
            records_path = run_dir / slug / "records.jsonl"

            existing_records = load_checkpoint_records(records_path) if resume else []
            # B8.4: Refuse resuming a non-mock run over mock checkpoint records unless force_resume=True
            if existing_records and not current_is_mock and any(r.is_mock for r in existing_records) and not force_resume:
                raise ValueError(
                    f"Cannot resume non-mock pipeline '{adapter.name}' over mock checkpoint records "
                    "without --force-resume (mock laundering guard)."
                )

            # G3 + J1: On scoring change or evaluator upgrade, re-score reused ok records from stored responses
            if scoring_changed and existing_records:
                rescored_ts = datetime.now(timezone.utc).isoformat()
                rescored_existing: list[EvalRecord] = []
                for old_rec in existing_records:
                    case_obj = cases_by_id.get(old_rec.case_id)
                    if case_obj is not None and old_rec.status == "ok":
                        rescored_existing.append(
                            self._score_response(
                                run_id=rid,
                                pipeline_name=old_rec.pipeline_name,
                                case=case_obj,
                                response=old_rec.response,
                                corpus_audit=corpus_audit,
                                ingestion_coverage_pct=independent_coverage_pct,
                                is_mock=old_rec.is_mock or self._is_mock_record(adapter, old_rec.response),
                                provenance_unknown=old_rec.provenance_unknown,
                                rescored_at=rescored_ts,
                            )
                        )
                        total_rescored_ok += 1
                    else:
                        if case_obj is not None and old_rec.status == "error":
                            total_not_rescored_error += 1
                        rescored_existing.append(old_rec)
                existing_records = rescored_existing
                _write_checkpoint_records(records_path, existing_records)

            ingest_rep: IngestReport | None = None
            if ingest_corpus and corpus_dir is not None:
                ingest_rep = adapter.ingest(Path(corpus_dir))

            adapter_reported_cov: float | None = None
            extra_warnings: list[str] = []
            if ingest_rep and ingest_rep.page_diagnostics:
                self_audit = audit_corpus(
                    corpus_dir or ".",
                    external_diagnostics=ingest_rep.page_diagnostics,
                )
                adapter_reported_cov = self_audit.ingestion_coverage_pct
                if abs(adapter_reported_cov - independent_coverage_pct) > 0.05:
                    extra_warnings.append(
                        f"INGESTION_AUDIT_DISAGREEMENT: independent={independent_coverage_pct:.3f} "
                        f"vs adapter_self_report={adapter_reported_cov:.3f}."
                    )

            completed_ids = {r.case_id for r in existing_records}
            pipeline_records = list(existing_records)

            for case in cases:
                if case.case_id in completed_ids:
                    continue
                rec = self.evaluate_case(
                    run_id=rid,
                    adapter=adapter,
                    case=case,
                    corpus_audit=corpus_audit,
                    ingestion_coverage_pct=independent_coverage_pct,
                )
                append_checkpoint_record(records_path, rec)
                pipeline_records.append(rec)

            unknown_prov_n = sum(1 for r in pipeline_records if r.provenance_unknown)
            if unknown_prov_n > 0:
                extra_warnings.append(f"PROVENANCE_UNKNOWN_RECORDS: {unknown_prov_n}")

            records_by_pipeline[adapter.name] = pipeline_records
            pipeline_summaries[adapter.name] = self._summarize_pipeline(
                adapter_name=adapter.name,
                records=pipeline_records,
                ingest_report=ingest_rep,
                coverage_pct=independent_coverage_pct,
                adapter_reported_cov=adapter_reported_cov,
                extra_warnings=extra_warnings,
            )

        # B8.2 + C2.3: sticky watermark across forced resume & legacy mock inference
        contains_mock = (
            current_is_mock
            or prev_contains_mock
            or any(r.is_mock for recs in records_by_pipeline.values() for r in recs)
        )
        provenance_unknown_total = sum(
            1 for recs in records_by_pipeline.values() for r in recs if r.provenance_unknown
        )
        manifest["contains_mock"] = contains_mock
        manifest["provenance_unknown_records"] = provenance_unknown_total
        manifest["mixed_provenance"] = mixed_provenance
        manifest["mixed_keys"] = mixed_keys
        if evaluator_upgraded_from is not None:
            manifest["evaluator_upgraded_from"] = evaluator_upgraded_from
            manifest["evaluator_rescore_summary"] = {
                "rescored_ok": total_rescored_ok,
                "not_rescored_error": total_not_rescored_error,
            }
        if provenance_unverified_keys:
            manifest["provenance_unverified_keys"] = provenance_unverified_keys
            unverified_warning = f"PROVENANCE UNVERIFIED: {', '.join(provenance_unverified_keys)}"
            if unverified_warning not in manifest["warnings"]:
                manifest["warnings"].append(unverified_warning)
        if provenance_weak_keys:
            manifest["provenance_weak_keys"] = provenance_weak_keys
            manifest["provenance_weak_reasons"] = provenance_weak_reasons
        if legacy_fields_upgraded:
            manifest["legacy_fields_upgraded"] = legacy_fields_upgraded
        if prior_manifest_history:
            manifest["manifest_history"] = prior_manifest_history
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        pairwise: list[PairwiseMetricComparison] = []
        names = [a.name for a in adapters]
        clusters = {c.case_id: str(c.metadata["cluster_id"]) for c in cases if c.metadata.get("cluster_id") is not None}
        for name_a, name_b in itertools.combinations(names, 2):
            pairwise.extend(
                compare_two_pipelines(
                    name_a,
                    records_by_pipeline[name_a],
                    name_b,
                    records_by_pipeline[name_b],
                    seed=self.seed,
                    clusters=clusters,
                    adjust=False,
                )
            )
        apply_holm(pairwise)

        result = BenchmarkResult(
            run_id=rid,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            dataset_sha256=dataset_sha256,
            reference_free=self.reference_free,
            contains_mock=contains_mock,
            manifest=manifest,
            corpus_audit=corpus_audit,
            pipeline_summaries=pipeline_summaries,
            pairwise_comparisons=pairwise,
            judge_telemetry=self._collect_judge_telemetry(),
            records_by_pipeline=records_by_pipeline,
        )
        (run_dir / "summary.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return result

    @staticmethod
    def _summarize_pipeline(
        *,
        adapter_name: str,
        records: list[EvalRecord],
        ingest_report: IngestReport | None,
        coverage_pct: float,
        adapter_reported_cov: float | None,
        extra_warnings: list[str],
    ) -> PipelineSummary:
        metric_keys: set[str] = set()
        for rec in records:
            metric_keys.update(rec.metrics.keys())

        mean_metrics: dict[str, float | None] = {}
        metric_counts: dict[str, int] = {}
        for key in sorted(metric_keys):
            vals = [float(r.metrics[key]) for r in records if isinstance(r.metrics.get(key), (int, float))]
            metric_counts[key] = len(vals)
            mean_metrics[key] = round(sum(vals) / len(vals), 4) if vals else None

        latencies = [
            float(r.response.latency_ms.get("total_ms", 0.0))
            for r in records
            if r.status == "ok" and "total_ms" in r.response.latency_ms
        ]
        error_count = sum(1 for r in records if r.status != "ok")
        error_rate = round(error_count / len(records), 4) if records else 0.0
        all_warnings = sorted({w for r in records for w in r.warnings} | set(extra_warnings))
        model_info = dict(records[0].response.model_info) if records else {}

        return PipelineSummary(
            pipeline_name=adapter_name,
            num_cases=len(records),
            error_count=error_count,
            error_rate=error_rate,
            ingest_report=ingest_report.to_dict() if ingest_report else None,
            ingestion_coverage_pct=coverage_pct,
            adapter_reported_coverage_pct=adapter_reported_cov,
            mean_metrics=mean_metrics,
            metric_counts=metric_counts,
            latency=summarize_latency(latencies),
            warnings=all_warnings,
            model_info=model_info,
        )
