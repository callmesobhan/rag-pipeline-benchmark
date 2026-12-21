from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

from rageval.runner import _callable_code_sha256

PIPELINE_MODULE = textwrap.dedent(
    '''
    def helper_a(q):
        return q.upper()

    def helper_b(q):
        return q.lower()

    def qf(q, **k):
        key = lambda w: len(w)
        words = sorted((w for w in q.split()), key=key)
        return {"answer": helper_a(" ".join(words)), "retrieved_chunks": []}

    def qf_swapped(q, **k):
        key = lambda w: len(w)
        words = sorted((w for w in q.split()), key=key)
        return {"answer": helper_b(" ".join(words)), "retrieved_chunks": []}

    def nested_a(q, **k):
        key = lambda w: len(w)
        return {"answer": " ".join(sorted(q.split(), key=key)), "retrieved_chunks": []}

    def nested_b(q, **k):
        key = lambda w: -len(w)
        return {"answer": " ".join(sorted(q.split(), key=key)), "retrieved_chunks": []}

    PAIR = (lambda q, **k: {"answer": "A", "retrieved_chunks": []}, lambda q, **k: {"answer": "B", "retrieved_chunks": []})

    def text_a(q, **k):
        return {"answer": """line one

    line two""", "retrieved_chunks": []}

    def text_b(q, **k):
        return {"answer": """line one
    line two""", "retrieved_chunks": []}

    def plain_a(q, **k):
        return {"answer": helper_a(q), "retrieved_chunks": []}

    def plain_b(q, **k):
        return {"answer": helper_b(q), "retrieved_chunks": []}
    '''
)


def _write_module(tmp_path: Path) -> Path:
    (tmp_path / "mypipe.py").write_text(PIPELINE_MODULE)
    return tmp_path


def _run(tmp_path: Path, code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)


# I1a: the fingerprint of an unchanged callable is identical in two separate processes
def test_i1_fingerprint_is_stable_across_processes(tmp_path: Path):
    _write_module(tmp_path)
    code = "import mypipe; from rageval.runner import _callable_code_sha256 as h; print(h(mypipe.qf))"
    first, second = _run(tmp_path, code), _run(tmp_path, code)
    assert first.returncode == 0 and second.returncode == 0, first.stderr + second.stderr
    assert first.stdout.strip() == second.stdout.strip()


# I1a: a normal resume of an unchanged pipeline in a new process succeeds
def test_i1_resume_in_new_process_succeeds(tmp_path: Path):
    _write_module(tmp_path)
    code = (
        "import mypipe; from pathlib import Path; from rageval.schemas import EvalCase; "
        "from rageval.adapters import GenericCallableAdapter; from rageval.runner import BenchmarkRunner; "
        "BenchmarkRunner(output_root=Path('runs')).run([GenericCallableAdapter('p', query_fn=mypipe.qf)], "
        "[EvalCase('q1', 'Q a b?')], run_id='r')"
    )
    first = _run(tmp_path, code)
    assert first.returncode == 0, first.stderr
    second = _run(tmp_path, code)
    assert second.returncode == 0, second.stderr


# I1b: swapping which helper the callable calls changes the fingerprint
# (plain functions without nested code, so the test cannot pass because of unstable lambda addresses)
def test_i1_helper_name_swap_changes_fingerprint(tmp_path: Path):
    _write_module(tmp_path)
    code = ("import mypipe; from rageval.runner import _callable_code_sha256 as h; "
            "print(h(mypipe.plain_a) != h(mypipe.plain_b))")
    out = _run(tmp_path, code)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "True"


# I1e: a change only inside nested code (same outer names) is detected, in one process and across two
def test_i1_change_inside_nested_code_is_detected_and_stable(tmp_path: Path):
    _write_module(tmp_path)
    code = "import mypipe; from rageval.runner import _callable_code_sha256 as h; print(h(mypipe.nested_a), h(mypipe.nested_b))"
    first, second = _run(tmp_path, code), _run(tmp_path, code)
    assert first.returncode == 0 and second.returncode == 0, first.stderr + second.stderr
    a1, b1 = first.stdout.split()
    a2, b2 = second.stdout.split()
    assert a1 != b1 and (a1, b1) == (a2, b2)


def test_i1_fallback_detects_change_inside_nested_code():
    ns_a: dict = {}
    ns_b: dict = {}
    exec("def f(q):\n    key = lambda w: len(w)\n    return sorted(q, key=key)\n", ns_a)
    exec("def f(q):\n    key = lambda w: -len(w)\n    return sorted(q, key=key)\n", ns_b)
    assert _callable_code_sha256(ns_a["f"]) != _callable_code_sha256(ns_b["f"])


# I1f: two lambdas on the same source line, and string literals differing only in a blank line, are distinguished
def test_i1_same_line_lambdas_are_distinguished(tmp_path: Path):
    _write_module(tmp_path)
    code = ("import mypipe; from rageval.runner import _callable_code_sha256 as h; "
            "print(h(mypipe.PAIR[0]) != h(mypipe.PAIR[1]))")
    out = _run(tmp_path, code)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "True"


def test_i1_blank_line_inside_string_literal_is_distinguished(tmp_path: Path):
    _write_module(tmp_path)
    code = ("import mypipe; from rageval.runner import _callable_code_sha256 as h; "
            "print(h(mypipe.text_a) != h(mypipe.text_b))")
    out = _run(tmp_path, code)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "True"


# I1c: the code-object fallback (no source available) also hashes referenced names
def test_i1_fallback_without_source_hashes_names():
    ns_a: dict = {}
    ns_b: dict = {}
    exec("def f(q):\n    return helper_a(q)\n", ns_a)
    exec("def f(q):\n    return helper_b(q)\n", ns_b)
    ns_a2: dict = {}
    exec("def f(q):\n    return helper_a(q)\n", ns_a2)
    assert _callable_code_sha256(ns_a["f"]) is not None
    assert _callable_code_sha256(ns_a["f"]) == _callable_code_sha256(ns_a2["f"])
    assert _callable_code_sha256(ns_a["f"]) != _callable_code_sha256(ns_b["f"])


# Guard: the same function in one process hashes the same
def test_i1_guard_same_function_same_hash():
    def f(q, **k):
        return {"answer": q, "retrieved_chunks": []}

    assert _callable_code_sha256(f) == _callable_code_sha256(f)


# I1d: a manifest written with the old (H6) fingerprint is legacy-unknown, not a mismatch
def test_i1_old_fingerprint_is_legacy_unknown(tmp_path: Path):
    from rageval.adapters import GenericCallableAdapter
    from rageval.runner import BenchmarkRunner
    from rageval.schemas import EvalCase

    def qf(q, **k):
        return {"answer": q, "retrieved_chunks": []}

    cases = [EvalCase("q1", "Q?")]
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=qf)], cases, run_id="r")
    mp = tmp_path / "r" / "run_manifest.json"
    m = json.loads(mp.read_text())
    for spec in m.get("adapter_specs") or []:  # simulate a manifest written by 43bdd92
        if isinstance(spec, dict):
            spec["callable_code_sha256"] = "0" * 64
            spec.pop("callable_fingerprint_version", None)
    mp.write_text(json.dumps(m))
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=qf)], cases, run_id="r")
    m2 = json.loads(mp.read_text())
    assert "callable_code_sha256" in (m2.get("legacy_fields_upgraded") or [])
    # the stored old value could not be confirmed, so the run is flagged, and the flag is sticky
    assert "callable_code_sha256" in (m2.get("provenance_unverified_keys") or [])
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=qf)], cases, run_id="r")
    m3 = json.loads(mp.read_text())
    assert "callable_code_sha256" in (m3.get("provenance_unverified_keys") or [])


# I1d: when the old (v1) hash can be recomputed and matches, the upgrade is verified, not flagged
def test_i1_old_fingerprint_verified_when_recomputable(tmp_path: Path):
    from rageval.adapters import GenericCallableAdapter
    from rageval.runner import BenchmarkRunner
    from rageval.schemas import EvalCase

    def qf(q, **k):
        return {"answer": q, "retrieved_chunks": []}

    import hashlib

    h = hashlib.sha256()  # the 43bdd92 (v1) algorithm: co_code + repr(co_consts); stable here (no nested code)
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
    BenchmarkRunner(output_root=tmp_path).run([GenericCallableAdapter("p", query_fn=qf)], cases, run_id="r")
    m2 = json.loads(mp.read_text())
    assert "callable_code_sha256" in (m2.get("legacy_fields_upgraded") or [])
    assert "callable_code_sha256" not in (m2.get("provenance_unverified_keys") or [])
