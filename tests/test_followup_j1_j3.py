from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

from rageval.adapters import GenericCallableAdapter
from rageval.report import render_markdown_report
from rageval.runner import BenchmarkRunner, _callable_code_sha256
from rageval.schemas import EvalCase


def _qf(q, **k):
    return {"answer": "Spinal cord Dmax is 45 Gy.", "retrieved_chunks": []}


def _records(tmp_path: Path) -> Path:
    return tmp_path / "r" / "p" / "records.jsonl"


# J1: an evaluator-version change is a scoring change: a normal resume re-scores, it is not refused or mixed
def test_j1_evaluator_upgrade_rescores_on_normal_resume(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=_qf)], cases, run_id="r")
    mp = tmp_path / "r" / "run_manifest.json"
    m = json.loads(mp.read_text())
    m["git_sha"] = "0" * 40  # simulate a run written by an older evaluator
    m["package_version"] = "0.0.0-old"
    m.pop("evaluator_source_sha256", None)
    mp.write_text(json.dumps(m))
    rows = [json.loads(x) for x in _records(tmp_path).read_text().splitlines() if x.strip()]
    rows[0]["metrics"]["style_compliance_score"] = 0.123  # a value the old evaluator "computed"
    _records(tmp_path).write_text("".join(json.dumps(r) + "\n" for r in rows))

    res = BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=_qf)], cases, run_id="r")
    rec = res.records_by_pipeline["p"][0]
    assert rec.metrics["style_compliance_score"] != 0.123
    assert "rescored_at" in rec.diagnostics
    m2 = json.loads(mp.read_text())
    assert not m2.get("mixed_provenance")
    assert m2["evaluator_upgraded_from"]["git_sha"] == "0" * 40


def test_j1_unknown_previous_evaluator_rescores(tmp_path: Path):
    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=_qf)], cases, run_id="r")
    mp = tmp_path / "r" / "run_manifest.json"
    m = json.loads(mp.read_text())
    m["git_sha"] = None  # an older pip install: no git sha, no source hash, same package version
    m.pop("evaluator_source_sha256", None)
    mp.write_text(json.dumps(m))
    rows = [json.loads(x) for x in _records(tmp_path).read_text().splitlines() if x.strip()]
    rows[0]["metrics"]["style_compliance_score"] = 0.123
    _records(tmp_path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    res = BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=_qf)], cases, run_id="r")
    assert res.records_by_pipeline["p"][0].metrics["style_compliance_score"] != 0.123
    assert json.loads(mp.read_text())["evaluator_upgraded_from"]["reason"] == "previous evaluator identity unknown"


def test_j1_rescore_count_in_report(tmp_path: Path):
    cases = [EvalCase("q1", "Q?"), EvalCase("q2", "Q2?")]
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=_qf)], cases, run_id="r")
    mp = tmp_path / "r" / "run_manifest.json"
    m = json.loads(mp.read_text())
    m["package_version"] = "0.0.0-old"
    mp.write_text(json.dumps(m))
    res = BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=_qf)], cases, run_id="r")
    assert all("rescored_at" in r.diagnostics for r in res.records_by_pipeline["p"])
    assert "EVALUATOR UPGRADED: re-scored 2 records" in render_markdown_report(res)


def test_j1_evaluator_source_hash_recorded(tmp_path: Path):
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=_qf)], [EvalCase("q1", "Q?")],
                                              run_id="r")
    m = json.loads((tmp_path / "r" / "run_manifest.json").read_text())
    assert isinstance(m.get("evaluator_source_sha256"), str) and len(m["evaluator_source_sha256"]) == 64


# J2: a legacy v1 fingerprint match is weak evidence and is reported as such
def test_j2_v1_match_is_reported_as_weak(tmp_path: Path):
    def qf(q, **k):
        return {"answer": q, "retrieved_chunks": []}

    h = hashlib.sha256()  # the 43bdd92 (v1) algorithm
    h.update(qf.__code__.co_code)
    h.update(repr(qf.__code__.co_consts).encode("utf-8"))
    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=qf)], cases, run_id="r")
    mp = tmp_path / "r" / "run_manifest.json"
    m = json.loads(mp.read_text())
    for spec in m.get("adapter_specs") or []:
        if isinstance(spec, dict):
            spec["callable_code_sha256"] = h.hexdigest()
            spec.pop("callable_fingerprint_version", None)
    mp.write_text(json.dumps(m))
    res = BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=qf)], cases, run_id="r")
    m2 = json.loads(mp.read_text())
    assert "callable_code_sha256" in (m2.get("provenance_weak_keys") or [])
    assert "PROVENANCE WEAK" in render_markdown_report(res)
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=qf)], cases, run_id="r")
    m3 = json.loads(mp.read_text())
    assert "callable_code_sha256" in (m3.get("provenance_weak_keys") or [])  # sticky


# J3: values captured in closures are part of the fingerprint
def _make(model):
    def qf(q, **k):
        return {"answer": model + q, "retrieved_chunks": []}
    return qf


def test_j3_closure_value_change_changes_fingerprint():
    assert _callable_code_sha256(_make("gemma")) != _callable_code_sha256(_make("mistral"))


def test_j3_guard_same_closure_value_same_fingerprint():
    assert _callable_code_sha256(_make("gemma")) == _callable_code_sha256(_make("gemma"))


def test_j3_captured_function_change_changes_fingerprint():
    def helper_a(q):
        return q.upper()

    def helper_b(q):
        return q.lower()

    def wrap(h):
        def qf(q, **k):
            return {"answer": h(q), "retrieved_chunks": []}
        return qf

    assert _callable_code_sha256(wrap(helper_a)) != _callable_code_sha256(wrap(helper_b))


def test_j3_v2_match_with_closure_is_weak(tmp_path: Path):
    from rageval.runner import _callable_code_sha256_v2  # the 303e62f algorithm, kept for upgrades

    fn = _make("gemma")
    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=fn)], cases, run_id="r")
    mp = tmp_path / "r" / "run_manifest.json"
    m = json.loads(mp.read_text())
    for spec in m.get("adapter_specs") or []:  # simulate a manifest written by 303e62f (v2)
        if isinstance(spec, dict):
            spec["callable_code_sha256"] = _callable_code_sha256_v2(fn)
            spec["callable_fingerprint_version"] = 2
    mp.write_text(json.dumps(m))
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=fn)], cases, run_id="r")
    m2 = json.loads(mp.read_text())
    assert "callable_code_sha256" in (m2.get("provenance_weak_keys") or [])


def test_j3_v2_match_without_closure_is_verified(tmp_path: Path):
    from rageval.runner import _callable_code_sha256_v2

    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=_qf)], cases, run_id="r")
    mp = tmp_path / "r" / "run_manifest.json"
    m = json.loads(mp.read_text())
    for spec in m.get("adapter_specs") or []:
        if isinstance(spec, dict):
            spec["callable_code_sha256"] = _callable_code_sha256_v2(_qf)
            spec["callable_fingerprint_version"] = 2
    mp.write_text(json.dumps(m))
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=_qf)], cases, run_id="r")
    m2 = json.loads(mp.read_text())
    assert "callable_code_sha256" not in (m2.get("provenance_weak_keys") or [])
    assert "callable_code_sha256" not in (m2.get("provenance_unverified_keys") or [])


def test_j3_closure_with_object_is_stable_across_processes(tmp_path: Path):
    (tmp_path / "cpipe.py").write_text(textwrap.dedent(
        '''
        import threading

        def make():
            lock = threading.Lock()
            def qf(q, **k):
                with lock:
                    return {"answer": q, "retrieved_chunks": []}
            return qf
        '''
    ))
    code = "import cpipe; from rageval.runner import _callable_code_sha256 as h; print(h(cpipe.make()))"
    a = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    b = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert a.returncode == 0 and b.returncode == 0, a.stderr + b.stderr
    assert a.stdout.strip() == b.stdout.strip()
